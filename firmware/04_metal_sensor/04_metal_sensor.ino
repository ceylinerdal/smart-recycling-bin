// Step 4 - LJ12A3-4-Z/BX inductive metal sensor (the most careful step).
// The sensor runs on 12 V; its black signal wire goes to D2 THROUGH A DIODE:
//   black wire -> diode striped end (cathode); diode other end (anode) -> D2.
// Brown -> 12 V rail, blue -> common GND. Test the sensor alone first (LED on the
// sensor lights up near a coin) and measure the black wire with a multimeter
// before connecting it to the Arduino. D2 must never see more than 5 V.
//
// With INPUT_PULLUP the pin reads LOW while metal is in front of the sensor.
// Serial Monitor prints "METAL" when metal arrives and "clear" when it leaves.
// If "METAL" shows with no metal: the diode is reversed or the pull-up is missing.

const uint8_t METAL_PIN = 2;

bool lastMetal = false;

void setup() {
  Serial.begin(9600);
  pinMode(METAL_PIN, INPUT_PULLUP);
  Serial.println(F("metal sensor test: bring a coin / can near the tip"));
}

void loop() {
  bool metal = (digitalRead(METAL_PIN) == LOW);
  if (metal != lastMetal) {
    Serial.println(metal ? F("METAL") : F("clear"));
    lastMetal = metal;
  }
  delay(20);
}
