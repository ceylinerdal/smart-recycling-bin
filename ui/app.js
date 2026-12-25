(() => {
  "use strict";

  const byId = (id) => document.getElementById(id);
  const bins = { paper: "Paper", plastic: "Plastic", metal: "Metal" };
  const states = {
    connecting: { label: "Connecting", step: null },
    idle: { label: "Ready", step: 0 },
    analyzing: { label: "Analyzing", step: 1 },
    success: { label: "Result", step: 2 },
    notice: { label: "Check result", step: 2 },
    error: { label: "Warning", step: null },
    offline: { label: "Connection lost", step: null }
  };
  const steps = Array.from(document.querySelectorAll(".steps li"));
  const waitMs = 15000;
  const resultMs = 7000;
  const earlyMetalMs = 300; // BackendConfig.early_metal_window_seconds
  const openedAt = Date.now();
  let screenTimer;
  let currentState = "connecting";
  let lastDecision;
  let announcedSensorRow = null;
  let lastVisionKey = "";
  let pendingSince = 0;
  let timeoutNotified = false;
  let resultUntil = 0;

  function show(state, title, description, bin = "") {
    clearTimeout(screenTimer);
    currentState = state;
    if (!bin) delete document.body.dataset.motion;
    document.body.dataset.state = state;
    document.body.dataset.bin = bin;
    const view = states[state];
    byId("headline").textContent = title;
    byId("description").textContent = description;
    byId("state-label").textContent = view.label;
    byId("led").textContent = "Status LED · " + view.label;
    byId("accepted").hidden = state !== "idle";

    steps.forEach((element, index) => {
      if (index === view.step) element.setAttribute("aria-current", "step");
      else element.removeAttribute("aria-current");
      element.classList.toggle("done", view.step !== null && index < view.step);
    });
  }

  function ready() {
    resultUntil = 0;
    show("idle", "Insert an item", "Place one paper, plastic, or metal item in the opening.");
  }

  function playFeedback(kind) {
    try {
      window.playBinFeedback?.(kind);
    } catch (error) {
      console.warn("Sound notification unavailable", error);
    }
  }

  function issue(title, description, notify = true) {
    show("error", title, description);
    if (notify) playFeedback("error");
  }

  // Only a fresh decision starts a drop. Correcting a visible item just
  // redirects the highlight, even if its first animation is still running.
  function animateDecision(correction) {
    const body = document.body;
    if (body.dataset.motion) {
      delete body.dataset.motion;
      // Two consecutive items can have the same bin with no analysis in between.
      void body.offsetWidth;
    }
    body.dataset.motion = correction ? "correct" : "drop";
  }

  function showDecision(record, notify, correction = false) {
    if (!Object.hasOwn(bins, record.final_bin)) {
      resultUntil = Infinity;
      issue("Bin information unavailable", "Waiting for the next sorting record.", notify);
      return;
    }
    const bin = record.final_bin;
    let state = "success";
    let message = "The system selected the " + bin + " bin for this item.";
    if (record.reason === "vision_metal_without_sensor") {
      state = "notice";
      message = "The camera suggested metal. Without sensor confirmation, the system selected the paper bin.";
    } else if (record.reason === "plastic_command_not_sent") {
      state = "notice";
      message = "The plastic gate command could not be sent. The default path leads to the paper bin.";
    } else if (record.reason === "sensor_metal_late") {
      message = "The sensor detected metal after the initial decision.";
    } else if (typeof record.reason === "string" && record.reason.startsWith("default_")) {
      state = "notice";
      message = "The material was unclear, so the system selected the default bin.";
    } else if (record.reason === "sensor_metal" || record.reason === "sensor_metal_no_vision") {
      message = "The metal sensor detected this item.";
    }
    show(state, bins[bin] + " bin", message, bin);
    if (notify) {
      // Adding camera data to a sensor-only row should not play a second tone.
      const alreadyAnnounced = record.reason === "sensor_metal" && announcedSensorRow &&
        record.id === announcedSensorRow.id && record.timestamp === announcedSensorRow.timestamp;
      if (!alreadyAnnounced) {
        animateDecision(correction);
        playFeedback(state);
      }
      announcedSensorRow = record.reason === "sensor_metal_no_vision" ? record : null;
    }
    screenTimer = setTimeout(ready, resultUntil - Date.now());
  }

  function showAnalysis() {
    const remaining = pendingSince + waitMs - Date.now();
    if (remaining <= 0) {
      issue("Still waiting for a result",
        "Check the bin before adding another item. The result will appear here when it arrives.",
        !timeoutNotified);
      timeoutNotified = true;
      return;
    }
    show("analyzing", "Analyzing item", "The camera has checked the item. The system is checking the sensor before selecting a bin.");
    screenTimer = setTimeout(showAnalysis, remaining);
  }

  function updateLive({ latest, vision }) {
    const previous = lastDecision;
    lastDecision = latest;
    const initial = previous === undefined;
    const reconnect = currentState === "offline";
    const now = Date.now();
    const decisionTime = Date.parse(latest?.timestamp);
    const previousTime = Date.parse(previous?.timestamp);
    const reset = previous && (!latest || latest.id < previous.id ||
      (latest.id === previous.id && decisionTime < previousTime));
    if (reset) resultUntil = 0;

    // When the sensor fires first, attach_vision keeps the sensor timestamp.
    // Match the camera ID within the backend's window, since IDs can restart.
    const visionTime = Date.parse(vision?.timestamp);
    const earlyMetal = latest?.reason === "sensor_metal" && latest.final_bin === "metal" &&
      vision?.item_id != null && latest.item_id === vision.item_id &&
      visionTime > decisionTime && visionTime - decisionTime <= earlyMetalMs;
    const resolvedTime = earlyMetal ? visionTime : decisionTime;
    const answersPending = pendingSince > 0 && resolvedTime === pendingSince;
    if (reset || resolvedTime >= pendingSince) pendingSince = 0;
    const key = vision?.item_id != null ? vision.item_id + "/" + vision.timestamp : "";
    const newVision = key && key !== lastVisionKey && visionTime > pendingSince &&
      visionTime > now - waitMs && visionTime <= now + 1000 && (!latest || visionTime > resolvedTime);
    if (key) lastVisionKey = key;
    if (newVision) {
      pendingSince = visionTime;
      timeoutNotified = false;
      resultUntil = 0;
    }
    if (pendingSince) {
      if (newVision || reconnect) showAnalysis();
      return;
    }

    // A late metal signal edits the latest row in place. A restarted database
    // can also reuse the same row ID for a different item.
    const sameItem = latest && previous && latest.id === previous.id &&
      latest.item_id === previous.item_id && latest.timestamp === previous.timestamp;
    // After a reset, an older row can become the last one again.
    const newDecision = initial || reset
      ? resolvedTime > openedAt && (!previous || decisionTime > previousTime)
      : latest && (!sameItem || latest.final_bin !== previous.final_bin);
    if (newDecision) {
      // Ignore expired records missed during an outage. A delayed answer to
      // the current analysis or a correction to a visible result still counts.
      const activeCorrection = sameItem && resultUntil > now;
      if (reconnect && !answersPending && !activeCorrection && resolvedTime <= now - resultMs) {
        ready();
        return;
      }
      resultUntil = now + resultMs;
      showDecision(latest, true, activeCorrection);
    } else if (sameItem && resultUntil > now && (reconnect || latest.reason !== previous.reason)) {
      showDecision(latest, false);
    } else if (initial || reconnect || reset) {
      ready();
    }
  }

  async function poll() {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 2500);
    try {
      const response = await fetch("/api/status", { cache: "no-store", signal: controller.signal });
      if (!response.ok) throw new Error("status unavailable");
      updateLive(await response.json());
      byId("mode").textContent = "Live";
    } catch {
      if (currentState !== "offline") {
        const wasLive = currentState !== "connecting";
        show("offline", "Sorting records unavailable", "The display will try to reconnect automatically.");
        if (wasLive) playFeedback("error");
      }
      byId("mode").textContent = "Reconnecting";
    } finally {
      clearTimeout(timeout);
      setTimeout(poll, 400);
    }
  }

  const fullscreen = byId("fullscreen");
  fullscreen.hidden = !document.fullscreenEnabled;
  fullscreen.addEventListener("click", async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    } catch {
      fullscreen.title = "Press F11 for full screen.";
    }
  });
  document.addEventListener("fullscreenchange", () => {
    const label = document.fullscreenElement ? "Exit full screen" : "Enter full screen";
    fullscreen.title = label;
    fullscreen.setAttribute("aria-label", label);
  });

  show("connecting", "Connecting to the bin", "Waiting for live camera and sorting system data.");
  poll();
})();
