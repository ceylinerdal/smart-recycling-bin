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
  let screenTimer;
  let currentState = "connecting";
  let lastId = null;
  let lastVisionKey = "";
  let connected = false;
  const openedAt = Date.now();

  function show(state, title, description, bin = "") {
    clearTimeout(screenTimer);
    currentState = state;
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
    show("idle", "Insert an item", "Place one paper, plastic, or metal item in the opening.");
  }

  function issue(title, description) {
    show("error", title, description);
    window.playBinFeedback("error");
  }

  function showDecision(record) {
    if (!record || !Object.hasOwn(bins, record.final_bin)) {
      issue("Bin information unavailable", "Waiting for the next sorting record.");
      return;
    }
    const bin = record.final_bin;
    let state = "success";
    let message = "The system selected the " + bin + " bin for this item.";
    if (record.reason === "vision_metal_without_sensor") {
      state = "notice";
      message = "The camera suggested metal. Without sensor confirmation, the system selected the paper bin.";
    } else if (record.reason.startsWith("default_")) {
      state = "notice";
      message = "The material was unclear, so the system selected the default bin.";
    } else if (record.reason === "sensor_metal" || record.reason === "sensor_metal_no_vision") {
      message = "The metal sensor detected this item.";
    }
    show(state, bins[bin] + " bin", message, bin);
    window.playBinFeedback(state);
    screenTimer = setTimeout(ready, 7000);
  }

  function eventKey(record) {
    if (!record || record.item_id == null) return "";
    return String(record.item_id) + "/" + record.timestamp;
  }

  function updateLive({ latest, vision }) {
    const id = latest ? latest.id : 0;
    const key = eventKey(vision);
    const initial = lastId === null;
    const newDecision = initial ? latest && Date.parse(latest.timestamp) > openedAt : id > lastId;
    const reset = !initial && id < lastId;
    const age = vision ? Date.now() - Date.parse(vision.timestamp) : Infinity;
    const pending = key && key !== eventKey(latest) && age >= -1000 && age < 15000;
    const newerThanDecision = !latest || Date.parse(vision?.timestamp) > Date.parse(latest.timestamp);
    const newVision = pending && newerThanDecision && (key !== lastVisionKey || !connected);
    const reconnect = !connected;
    connected = true;
    lastId = id;
    if (!(newDecision && newVision)) lastVisionKey = key;

    if (newDecision) {
      showDecision(latest);
    } else if (newVision && !reset) {
      show("analyzing", "Analyzing item", "The camera has checked the item. The system is checking the sensor before selecting a bin.");
      screenTimer = setTimeout(() => {
        issue("Still waiting for a result", "Check the bin before adding another item. The result will appear here when it arrives.");
      }, 15000);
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
        show("offline", "Sorting records unavailable", "The display will try to reconnect automatically.");
        if (connected) window.playBinFeedback("error");
      }
      byId("mode").textContent = "Reconnecting";
      connected = false;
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
