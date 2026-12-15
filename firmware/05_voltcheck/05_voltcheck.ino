// Step 3 - check the LM2596 5 V rail with the Arduino instead of a multimeter.
// Only for a rail that is expected to be 0-5 V (the fixed 5 V LM2596 module).
// NEVER put the 12 V side on A0: the pin dies above 5.5 V.
//
// Wiring: LM2596 OUT+ (or the breadboard + rail) -> A0
//         LM2596 OUT- (or the breadboard - rail) -> Arduino GND   (common ground)
// Plug the USB first, open the Serial Monitor at 9600, then plug the 12 V adapter.
// The reference is the Arduino's own USB 5 V, so expect 5.0 V +/- 0.2 V.

const uint8_t SENSE_PIN = A0;

void setup() {
  Serial.begin(9600);
  Serial.println(F("A0 voltmeter (0-5 V)"));
}

void loop() {
  long sum = 0;
  for (uint8_t i = 0; i < 50; i++) {
    sum += analogRead(SENSE_PIN);
    delay(2);
  }
  float volts = (sum / 50.0f) * 5.0f / 1023.0f;
  Serial.print(F("A0 = "));
  Serial.print(volts, 2);
  Serial.println(F(" V"));
  if (volts > 5.3f) Serial.println(F("  !! above 5.3 V, unplug the adapter"));
  delay(400);
}
