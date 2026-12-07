// Step 1 - buzzer module MH-FMD on D8 (the simplest output).
// Wiring: VCC -> Arduino 5V, GND -> GND, I/O -> D8.
// This module turned out to be a PASSIVE buzzer: a plain HIGH/LOW only gives a click
// at each edge, so the pin is driven with a square wave via tone(). The module's
// transistor is "low level trigger", so the pin is parked HIGH (= off) between beeps.
// Expected: one short 2 kHz beep per second.

const uint8_t BUZZER_PIN = 8;
const unsigned int BEEP_HZ = 2000;

void buzzer(bool on) {
  if (on) {
    tone(BUZZER_PIN, BEEP_HZ);
  } else {
    noTone(BUZZER_PIN);
    digitalWrite(BUZZER_PIN, HIGH);  // transistor off, no DC through the coil
  }
}

void setup() {
  pinMode(BUZZER_PIN, OUTPUT);
  buzzer(false);
}

void loop() {
  buzzer(true);
  delay(200);
  buzzer(false);
  delay(1000);
}
