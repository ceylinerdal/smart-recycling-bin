// Step 2 - HC-SR04 fill-level sensors (connect one first, then all three).
// Wiring (VCC -> Arduino 5V, GND -> GND):
//   #1 metal bin:   Trig D4,  Echo D5
//   #2 plastic bin: Trig D6,  Echo D7
//   #3 paper bin:   Trig D11, Echo D12
// Serial Monitor (9600 baud) prints the three distances in cm, 5 times a second.
// Move your hand in front of a sensor: its number must change. An unconnected or
// mis-wired sensor (Trig/Echo swapped) reads 0.0 all the time.
// The sensor cannot measure closer than ~2 cm. Write down the distance of the
// empty bin floor: it becomes EMPTY_CM in smartbin.ino.

const uint8_t TRIG_PIN[3] = {4, 6, 11};  // metal, plastic, paper
const uint8_t ECHO_PIN[3] = {5, 7, 12};

float measureCm(uint8_t i) {
  digitalWrite(TRIG_PIN[i], LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN[i], HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN[i], LOW);
  unsigned long us = pulseIn(ECHO_PIN[i], HIGH, 30000UL);  // 30 ms timeout ~ 5 m
  return us * 0.0343f / 2.0f;
}

void setup() {
  Serial.begin(9600);
  for (uint8_t i = 0; i < 3; i++) {
    pinMode(TRIG_PIN[i], OUTPUT);
    pinMode(ECHO_PIN[i], INPUT);
    digitalWrite(TRIG_PIN[i], LOW);
  }
  Serial.println(F("cm: metal | plastic | paper"));
}

void loop() {
  for (uint8_t i = 0; i < 3; i++) {
    Serial.print(measureCm(i), 1);
    Serial.print(i < 2 ? F(" | ") : F("\n"));
    delay(60);  // let the echo die out so the sensors do not hear each other
  }
  delay(200);
}
