// Step 1 - active buzzer module (the simplest output).
// Wiring: VCC -> Arduino 5V, GND -> GND, I/O (S) -> D8.
// Expected: one short beep per second.
// If it beeps continuously and goes quiet on HIGH, your module is "active LOW":
// set BUZZER_ACTIVE_HIGH to false.

const uint8_t BUZZER_PIN = 8;
const bool BUZZER_ACTIVE_HIGH = true;

void buzzer(bool on) {
  digitalWrite(BUZZER_PIN, (on == BUZZER_ACTIVE_HIGH) ? HIGH : LOW);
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
