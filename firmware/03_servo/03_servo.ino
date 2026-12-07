// Step 3 - MG996R gate servos, one at a time.
// Power: servo red -> LM2596 5 V rail, brown -> common GND. NEVER the Arduino 5V pin.
// Signal: orange -> D9 (metal gate, servo 1) or D10 (plastic gate, servo 2).
// Plug the USB first, then the 12 V adapter.
//
// Without input the servo sweeps 0 <-> 90 every 1.5 s.
// To find the real "closed" and "open" angles for the lid: open the Serial Monitor
// (9600 baud, line ending "Newline"), type an angle 0-180 and send it; the servo holds
// that angle. Write the two angles down: they become GATE_CLOSED_DEG / GATE_OPEN_DEG
// in smartbin.ino. Put the servo at the closed angle BEFORE fitting the horn.
// Keep fingers out of the lid's path.

#include <Servo.h>

const uint8_t SERVO_PIN = 9;  // 9 = metal gate, 10 = plastic gate

Servo gate;
int heldAngle = -1;  // -1 = sweeping

void setup() {
  Serial.begin(9600);
  gate.attach(SERVO_PIN);
  Serial.println(F("sweeping 0<->90; type an angle (0-180) to hold it"));
}

void loop() {
  if (Serial.available()) {
    int a = Serial.parseInt();
    while (Serial.available()) Serial.read();  // drop the newline
    if (a >= 0 && a <= 180) {
      heldAngle = a;
      gate.write(a);
      Serial.print(F("holding "));
      Serial.println(a);
    }
  }
  if (heldAngle < 0) {
    gate.write(0);
    delay(1500);
    gate.write(90);
    delay(1500);
  }
}
