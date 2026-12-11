// Tarayıcı, kullanıcı sesi açtıktan sonra laptop hoparlöründe kısa tonlar üretir.
(() => {
  "use strict";

  const button = document.getElementById("sound");
  const label = document.getElementById("sound-label");
  const icon = document.getElementById("sound-icon");
  let context;
  let enabled = false;

  button.addEventListener("click", async () => {
    button.disabled = true;
    try {
      if (!enabled) {
        const Audio = window.AudioContext || window.webkitAudioContext;
        context = context || new Audio();
        await context.resume();
      }
      enabled = !enabled;
      label.textContent = enabled ? "Sound on" : "Sound off";
      button.setAttribute("aria-pressed", String(enabled));
      icon.setAttribute("href", enabled ? "#i-volume" : "#i-mute");
    } catch {
      label.textContent = "Sound unavailable";
    } finally {
      button.disabled = false;
    }
  });

  const notes = { success: [660, 880], notice: [440, 350], error: [300, 210] };

  window.playBinFeedback = function (kind) {
    if (!enabled || !context || context.state !== "running") return;
    notes[kind].forEach((frequency, index) => {
      const start = context.currentTime + index * 0.17;
      const tone = context.createOscillator();
      const gain = context.createGain();
      tone.frequency.value = frequency;
      gain.gain.setValueAtTime(0, start);
      gain.gain.linearRampToValueAtTime(0.07, start + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.001, start + 0.14);
      tone.connect(gain);
      gain.connect(context.destination);
      tone.onended = () => { tone.disconnect(); gain.disconnect(); };
      tone.start(start);
      tone.stop(start + 0.15);
    });
  };
})();
