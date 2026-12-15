// Smart Recycling Bin (P02) - Arduino Uno firmware.
// Runs the bench-tested parts together and talks to the laptop over USB serial.
// Pin map and power rules: "Elektronik Yapim Plani" (2 Dec 2026) and firmware/README.md.
//
// Serial protocol, 9600 baud, one line per message (parsed by backend/arduino_link.py):
//   Arduino -> laptop   READY                 after reset
//                       SENSOR,METAL          inductive sensor saw metal; the metal gate
//                                             opens by itself, the laptop only logs it
//                       DOLULUK,<m>,<p>,<k>   fill level of metal/plastic/paper bin in
//                                             whole percent 0-100, every FILL_PERIOD_MS
//                       OK,<cmd>              a command was accepted
//   laptop -> Arduino   P   open the plastic gate (beep + gate)
//                       K   paper: beep only, the item slides to the end of the ramp
//                       M   open the metal gate (manual test; the backend never sends it)
//                       '\n', '\r' and spaces are ignored, lower case is accepted.
//
// The firmware works without the laptop: metal is still sorted by the sensor.

#include <Servo.h>

// ---------------- pins (D0/D1 stay free: USB serial) ----------------
const uint8_t METAL_PIN = 2;          // LJ12A3 black wire via diode, INPUT_PULLUP, LOW = metal (INT0)
const uint8_t BUZZER_PIN = 8;         // MH-FMD buzzer module (passive, low-level trigger)
const uint8_t SERVO_METAL_PIN = 9;    // servo 1, metal lid
const uint8_t SERVO_PLASTIC_PIN = 10; // servo 2, plastic lid
const uint8_t TRIG_PIN[3] = {4, 6, 11};  // HC-SR04: metal, plastic, paper bin
const uint8_t ECHO_PIN[3] = {5, 7, 12};

// ---------------- tuning: fill in from the bench tests ----------------
const int GATE_CLOSED_DEG = 0;        // 03_servo: angle where the lid is closed
const int GATE_OPEN_DEG = 90;         // 03_servo: angle where the item slides through
const unsigned long GATE_OPEN_MS = 1500;      // how long a gate stays open
const unsigned long BEEP_MS = 100;
const unsigned long FILL_PERIOD_MS = 2000;    // DOLULUK interval
const unsigned long FILL_GAP_MS = 60;         // between two sensors, lets the echo die out
const unsigned long METAL_COOLDOWN_MS = 1500; // one item = one SENSOR,METAL
// MH-FMD is a passive buzzer, so each bin gets its own tone (tells the demo audience which
// gate opened without looking): metal high, plastic middle, paper low.
const unsigned int BEEP_HZ_METAL = 2500;
const unsigned int BEEP_HZ_PLASTIC = 1800;
const unsigned int BEEP_HZ_PAPER = 1200;

// Fill calibration in cm from the sensor (02_ultrasonic): distance to the empty bin
// floor = 0 %, distance at which the bin counts as full = 100 %. One value per bin.
const float EMPTY_CM[3] = {30.0, 30.0, 30.0};
const float FULL_CM[3] = {5.0, 5.0, 5.0};

// ---------------- state ----------------
Servo metalServo, plasticServo;
Servo* openGate = nullptr;          // gate currently open, or nullptr
unsigned long gateCloseAt = 0;
unsigned long beepOffAt = 0;
unsigned long nextFillAt = 0;
uint8_t fillIndex = 0;              // next sensor to measure, 0..2; 3 = all done, line sent
int fillPct[3] = {0, 0, 0};
unsigned long metalIgnoreUntil = 0;
volatile bool metalSeen = false;    // set by the D2 interrupt, cleared by pollMetal()
char pendingCmd = 0;                // command received while a gate was busy

void buzzerOff() {
  noTone(BUZZER_PIN);
  digitalWrite(BUZZER_PIN, HIGH);  // transistor off, no DC through the coil
}

void beep(unsigned int hz) {
  tone(BUZZER_PIN, hz);  // Timer2; Servo uses Timer1, so no conflict
  beepOffAt = millis() + BEEP_MS;
}

bool gateBusy() {
  return openGate != nullptr;
}

void openGateNow(Servo& s) {
  s.write(GATE_OPEN_DEG);
  openGate = &s;
  gateCloseAt = millis() + GATE_OPEN_MS;
}

float measureCm(uint8_t i) {
  digitalWrite(TRIG_PIN[i], LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN[i], HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN[i], LOW);
  unsigned long us = pulseIn(ECHO_PIN[i], HIGH, 30000UL);
  return us * 0.0343f / 2.0f;
}

// 0 % at EMPTY_CM, 100 % at FULL_CM, clamped. No echo (0 cm) is reported as 0 %.
int fillPercent(uint8_t i) {
  float cm = measureCm(i);
  if (cm <= 0.0f) return 0;
  float pct = (EMPTY_CM[i] - cm) / (EMPTY_CM[i] - FULL_CM[i]) * 100.0f;
  if (pct < 0.0f) pct = 0.0f;
  if (pct > 100.0f) pct = 100.0f;
  return (int)(pct + 0.5f);
}

// One sensor per call (<= 30 ms in pulseIn), FILL_GAP_MS apart, then the line. Keeps
// loop() responsive: a gate command never waits for a whole 3-sensor sweep.
void pollFill(unsigned long now) {
  if ((long)(now - nextFillAt) < 0) return;
  if (fillIndex < 3) {
    fillPct[fillIndex] = fillPercent(fillIndex);
    fillIndex++;
    nextFillAt = now + FILL_GAP_MS;
    return;
  }
  Serial.print(F("DOLULUK"));
  for (uint8_t i = 0; i < 3; i++) {
    Serial.print(',');
    Serial.print(fillPct[i]);
  }
  Serial.println();
  fillIndex = 0;
  nextFillAt = now + FILL_PERIOD_MS - 3 * FILL_GAP_MS;
}

// Returns true when the command was executed, false when it must wait for the gate.
bool runCommand(char c) {
  if (c == 'M' || c == 'P') {
    if (gateBusy()) return false;
    beep(c == 'M' ? BEEP_HZ_METAL : BEEP_HZ_PLASTIC);
    openGateNow(c == 'M' ? metalServo : plasticServo);
  } else if (c == 'K') {
    beep(BEEP_HZ_PAPER);
  } else {
    return true;  // unknown: drop it
  }
  Serial.print(F("OK,"));
  Serial.println(c);
  return true;
}

void pollSerial() {
  while (Serial.available()) {
    char c = toupper(Serial.read());
    if (c == '\n' || c == '\r' || c == ' ') continue;
    if (!runCommand(c)) pendingCmd = c;
  }
}

// Falling edge on D2 = metal arrived. An interrupt so the edge is not lost while
// pulseIn() blocks (up to 30 ms per sensor).
void onMetalEdge() {
  metalSeen = true;
}

void pollMetal() {
  noInterrupts();
  bool rising = metalSeen;
  metalSeen = false;
  interrupts();
  if (!rising || millis() < metalIgnoreUntil) return;
  metalIgnoreUntil = millis() + METAL_COOLDOWN_MS;
  Serial.println(F("SENSOR,METAL"));
  if (gateBusy()) {
    pendingCmd = 'M';
  } else {
    beep(BEEP_HZ_METAL);
    openGateNow(metalServo);
  }
}

void setup() {
  Serial.begin(9600);
  pinMode(METAL_PIN, INPUT_PULLUP);
  pinMode(BUZZER_PIN, OUTPUT);
  buzzerOff();
  for (uint8_t i = 0; i < 3; i++) {
    pinMode(TRIG_PIN[i], OUTPUT);
    pinMode(ECHO_PIN[i], INPUT);
    digitalWrite(TRIG_PIN[i], LOW);
  }
  metalServo.attach(SERVO_METAL_PIN);
  plasticServo.attach(SERVO_PLASTIC_PIN);
  metalServo.write(GATE_CLOSED_DEG);
  plasticServo.write(GATE_CLOSED_DEG);
  attachInterrupt(digitalPinToInterrupt(METAL_PIN), onMetalEdge, FALLING);
  nextFillAt = millis() + FILL_PERIOD_MS;
  Serial.println(F("READY"));
}

void loop() {
  unsigned long now = millis();

  if (beepOffAt && (long)(now - beepOffAt) >= 0) {
    buzzerOff();
    beepOffAt = 0;
  }
  if (openGate && (long)(now - gateCloseAt) >= 0) {
    openGate->write(GATE_CLOSED_DEG);
    openGate = nullptr;
    if (pendingCmd) {
      char c = pendingCmd;
      pendingCmd = 0;
      runCommand(c);
    }
  }

  pollMetal();
  pollSerial();
  pollFill(now);
}
