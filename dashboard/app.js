(() => {
  "use strict";

  const byId = (id) => document.getElementById(id);
  const SVG_NS = "http://www.w3.org/2000/svg";

  const BIN_COLORS = {
    paper: "#4c826a",
    plastic: "#c99224",
    metal: "#5d7270",
  };

  const REASON_LABELS = {
    vision_paper: "Camera → Paper",
    vision_plastic: "Camera → Plastic",
    sensor_metal: "Metal sensor confirmed",
    sensor_metal_no_vision: "Metal sensor only",
    sensor_metal_late: "Late metal sensor override",
    vision_metal_without_sensor: "Camera metal, no sensor (mismatch)",
    default_uncertain: "Uncertain → Default (Paper)",
    default_no_vision: "No vision → Default (Paper)",
    default_other: "Other label → Default (Paper)",
  };

  let latestData = null;
  let activeFilter = "all";
  let activeTrend = "response";
  let searchQuery = "";
  let liveEnabled = true;
  let pollTimer = null;

  function fmtTime(iso) {
    if (!iso) return "—";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }

  function fmtPct(ratio) {
    if (ratio === null || ratio === undefined) return "—";
    return (ratio * 100).toFixed(1) + "%";
  }

  function setStatus(state, text) {
    document.body.dataset.status = state;
    byId("connection-text").textContent = text;
  }

  function renderKPIs(data) {
    const c = data.counts;
    const m = data.metrics;

    byId("kpi-total").textContent = String(c.total);
    byId("kpi-breakdown").textContent =
      `Paper ${c.paper} · Plastic ${c.plastic} · Metal ${c.metal}`;

    const accBadge = byId("badge-accuracy");
    if (m.labeled_sorts > 0 && m.accuracy !== null) {
      const pct = m.accuracy * 100;
      byId("kpi-accuracy").textContent = pct.toFixed(1) + "%";
      byId("kpi-accuracy-meta").textContent =
        `${m.labeled_sorts} labeled · Wrong-gate: ${fmtPct(m.wrong_gate_rate)}`;
      accBadge.textContent = pct >= 90 ? "Meets ≥ 90%" : "Below 90%";
      accBadge.className = "badge " + (pct >= 90 ? "ok" : "warn");
    } else if (m.avg_confidence !== null) {
      byId("kpi-accuracy").textContent = fmtPct(m.avg_confidence);
      byId("kpi-accuracy-meta").textContent =
        "Avg vision confidence (run --test-mode for true accuracy)";
      accBadge.textContent = "Confidence";
      accBadge.className = "badge";
    } else {
      byId("kpi-accuracy").textContent = "—";
      byId("kpi-accuracy-meta").textContent = "Waiting for labeled test runs";
      accBadge.textContent = "Target ≥ 90%";
      accBadge.className = "badge";
    }

    const spdBadge = byId("badge-speed");
    if (m.response_ms_median !== null) {
      byId("kpi-response").textContent = `${Math.round(m.response_ms_median)} ms`;
      byId("kpi-response-meta").textContent =
        `Within 2s: ${fmtPct(m.within_2s_rate)} · Max: ${Math.round(m.response_ms_max)} ms`;
      const ok = m.response_ms_median <= 2000;
      spdBadge.textContent = ok ? "Meets ≤ 2.0 s" : "Over 2.0 s";
      spdBadge.className = "badge " + (ok ? "ok" : "danger");
    } else if (m.avg_latency_ms !== null) {
      byId("kpi-response").textContent = `${Math.round(m.avg_latency_ms)} ms`;
      byId("kpi-response-meta").textContent = "Vision latency only (no response_ms yet)";
      spdBadge.textContent = "Vision only";
      spdBadge.className = "badge";
    } else {
      byId("kpi-response").textContent = "—";
      byId("kpi-response-meta").textContent = "Within 2s: — · Max: —";
      spdBadge.textContent = "Target ≤ 2.0 s";
      spdBadge.className = "badge";
    }

    const totalMetal = m.sensor_and_vision_metal_agree + m.sensor_metal_override;
    byId("kpi-fusion").textContent = `${totalMetal} metal`;
    byId("kpi-fusion-meta").textContent =
      `Agreed: ${m.sensor_and_vision_metal_agree} · Overrides: ${m.sensor_metal_override} · Mismatches: ${m.vision_metal_without_sensor}`;
  }

  function renderFillLevels(data) {
    const latest = data.fill_levels.latest;
    const c = data.counts;
    const alerts = [];

    const map = [
      { key: "paper", pct: latest ? latest.paper_pct : null, count: c.paper, label: "Paper" },
      { key: "plastic", pct: latest ? latest.plastic_pct : null, count: c.plastic, label: "Plastic" },
      { key: "metal", pct: latest ? latest.metal_pct : null, count: c.metal, label: "Metal" },
    ];

    byId("fill-updated").textContent = latest
      ? `Last ultrasonic reading at ${fmtTime(latest.timestamp)}`
      : "No ultrasonic fill-level readings recorded yet";

    for (const bin of map) {
      byId(`count-${bin.key}`).textContent = `${bin.count} items`;
      const pctEl = byId(`fill-pct-${bin.key}`);
      const barEl = byId(`fill-bar-${bin.key}`);
      const statusEl = byId(`fill-status-${bin.key}`);

      if (bin.pct === null || bin.pct === undefined) {
        pctEl.textContent = "—%";
        barEl.style.width = "0%";
        barEl.className = "meter-bar";
        statusEl.textContent = "No data";
        statusEl.className = "fill-badge";
        continue;
      }

      const clamped = Math.max(0, Math.min(100, Number(bin.pct)));
      pctEl.textContent = `${clamped}%`;
      barEl.style.width = `${clamped}%`;

      if (clamped >= 85) {
        barEl.className = "meter-bar danger";
        statusEl.textContent = "Full";
        statusEl.className = "fill-badge danger";
        alerts.push(`${bin.label} bin is at ${clamped}%`);
      } else if (clamped >= 70) {
        barEl.className = "meter-bar warn";
        statusEl.textContent = "Getting full";
        statusEl.className = "fill-badge warn";
      } else {
        barEl.className = "meter-bar";
        statusEl.textContent = "Normal";
        statusEl.className = "fill-badge";
      }
    }

    const banner = byId("alert-banner");
    if (alerts.length > 0) {
      byId("alert-text").textContent = `Maintenance needed: ${alerts.join(" · ")} — please empty soon.`;
      banner.hidden = false;
    } else {
      banner.hidden = true;
    }
  }

  function svgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    return el;
  }

  function renderDonut(data) {
    const svg = byId("donut-chart");
    svg.replaceChildren();
    const total = data.counts.total;
    byId("donut-total").textContent = String(total);

    const cx = 90, cy = 90, r = 68, stroke = 22;
    const circ = 2 * Math.PI * r;

    svg.appendChild(svgEl("circle", {
      cx, cy, r, fill: "none", stroke: "#eaefe7", "stroke-width": stroke,
    }));

    if (total === 0) return;

    const slices = [
      { key: "paper", count: data.counts.paper },
      { key: "plastic", count: data.counts.plastic },
      { key: "metal", count: data.counts.metal },
    ];

    let offset = 0;
    for (const s of slices) {
      if (s.count <= 0) continue;
      const seg = (s.count / total) * circ;
      svg.appendChild(svgEl("circle", {
        cx, cy, r,
        fill: "none",
        stroke: BIN_COLORS[s.key],
        "stroke-width": stroke,
        "stroke-dasharray": `${seg} ${circ - seg}`,
        "stroke-dashoffset": -offset,
        transform: `rotate(-90 ${cx} ${cy})`,
      }));
      offset += seg;
    }
  }

  function renderReasons(data) {
    const container = byId("reason-list");
    container.replaceChildren();
    if (!data.reasons || data.reasons.length === 0) {
      const p = document.createElement("p");
      p.className = "empty";
      p.textContent = "No sorting records yet.";
      container.appendChild(p);
      return;
    }

    const maxCount = Math.max(...data.reasons.map((r) => r.count), 1);
    for (const item of data.reasons.slice(0, 6)) {
      const row = document.createElement("div");
      row.className = "reason-row";

      const meta = document.createElement("div");
      meta.className = "reason-meta";
      const name = document.createElement("span");
      name.className = "reason-name";
      name.textContent = REASON_LABELS[item.reason] || item.reason;
      const cnt = document.createElement("span");
      cnt.className = "muted";
      cnt.textContent = String(item.count);
      meta.append(name, cnt);

      const bg = document.createElement("div");
      bg.className = "reason-bar-bg";
      const bar = document.createElement("div");
      bar.className = "reason-bar";
      bar.style.width = `${Math.round((item.count / maxCount) * 100)}%`;
      if (item.reason === "vision_metal_without_sensor") {
        bar.style.background = "#a46c18";
      }
      bg.appendChild(bar);

      row.append(meta, bg);
      container.appendChild(row);
    }
  }

  function renderTrend(data) {
    const svg = byId("trend-chart");
    const emptyEl = byId("trend-empty");
    svg.replaceChildren();

    const isResp = activeTrend === "response";
    byId("trend-title").textContent = isResp ? "Response Time Trend" : "Accuracy Over Time";
    byId("trend-subtitle").textContent = isResp
      ? "Last 30 sorts vs. 2000 ms project target"
      : "Cumulative accuracy on labeled sorts vs. 90% target";

    const series = isResp ? data.response_series : data.accuracy_series;
    if (!series || series.length === 0) {
      emptyEl.hidden = false;
      emptyEl.textContent = isResp
        ? "No response_ms measurements recorded yet."
        : "No labeled sorts yet (run backend with --test-mode to record true labels).";
      return;
    }
    emptyEl.hidden = true;

    const W = 560, H = 220;
    const padL = 48, padR = 16, padT = 18, padB = 28;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const values = series.map((d) => (isResp ? d.response_ms : d.accuracy));
    const maxY = isResp ? Math.max(2400, ...values) : 100;
    const minY = 0;

    const xOf = (i) =>
      series.length === 1 ? padL + plotW / 2 : padL + (i / (series.length - 1)) * plotW;
    const yOf = (v) => padT + plotH - ((v - minY) / (maxY - minY)) * plotH;

    // Horizontal grid lines
    const ticks = isResp ? [0, 1000, 2000, Math.round(maxY)] : [0, 50, 90, 100];
    for (const t of ticks) {
      const y = yOf(t);
      svg.appendChild(svgEl("line", {
        x1: padL, y1: y, x2: W - padR, y2: y, stroke: "#e6ece3", "stroke-width": 1,
      }));
      const lbl = svgEl("text", {
        x: padL - 8, y: y + 4, "text-anchor": "end", fill: "#506459", "font-size": "11",
      });
      lbl.textContent = isResp ? `${t}` : `${t}%`;
      svg.appendChild(lbl);
    }

    // Target line
    const targetVal = isResp ? 2000 : 90;
    const targetY = yOf(targetVal);
    svg.appendChild(svgEl("line", {
      x1: padL, y1: targetY, x2: W - padR, y2: targetY,
      stroke: isResp ? "#ac4d3b" : "#367b3a",
      "stroke-width": 1.5,
      "stroke-dasharray": "5 5",
    }));

    // Line & area
    const pts = series.map((d, i) => `${xOf(i).toFixed(1)},${yOf(isResp ? d.response_ms : d.accuracy).toFixed(1)}`);
    const lineColor = isResp ? "#244d3d" : "#367b3a";

    if (series.length > 1) {
      const areaPts = `${padL},${padT + plotH} ${pts.join(" ")} ${xOf(series.length - 1).toFixed(1)},${padT + plotH}`;
      svg.appendChild(svgEl("polygon", {
        points: areaPts,
        fill: isResp ? "rgba(36, 77, 61, 0.10)" : "rgba(54, 123, 58, 0.12)",
      }));
      svg.appendChild(svgEl("polyline", {
        points: pts.join(" "),
        fill: "none",
        stroke: lineColor,
        "stroke-width": 2.4,
        "stroke-linejoin": "round",
        "stroke-linecap": "round",
      }));
    }

    // Data points
    series.forEach((d, i) => {
      const v = isResp ? d.response_ms : d.accuracy;
      const bad = isResp ? v > 2000 : v < 90;
      const circle = svgEl("circle", {
        cx: xOf(i), cy: yOf(v), r: 3.6,
        fill: bad ? "#ac4d3b" : lineColor,
        stroke: "#fff",
        "stroke-width": 1.4,
      });
      const title = svgEl("title");
      title.textContent = isResp
        ? `#${d.id} · ${d.response_ms} ms (${d.final_bin})`
        : `#${d.id} · ${d.accuracy}% (${d.labeled_count} labeled)`;
      circle.appendChild(title);
      svg.appendChild(circle);
    });
  }

  function renderTable(data) {
    const tbody = byId("sorts-tbody");
    tbody.replaceChildren();

    const q = searchQuery.trim().toLowerCase();
    const filtered = data.recent_sorts.filter((row) => {
      if (activeFilter === "mismatch" && !row.mismatch) return false;
      if (activeFilter !== "all" && activeFilter !== "mismatch" && row.final_bin !== activeFilter) {
        return false;
      }
      if (q) {
        const hay = `${row.id} ${row.final_bin} ${row.vision_label || ""} ${row.reason || ""} ${row.true_label || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    byId("table-summary").textContent =
      `Showing ${filtered.length} of ${data.recent_sorts.length} recent sorts`;

    if (filtered.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 9;
      td.className = "empty";
      td.textContent = "No matching sorting records.";
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    for (const row of filtered) {
      const tr = document.createElement("tr");

      const addCell = (text, cls = "") => {
        const td = document.createElement("td");
        td.textContent = text;
        if (cls) td.className = cls;
        tr.appendChild(td);
      };

      addCell(`#${row.id}`);
      addCell(fmtTime(row.timestamp));

      const binTd = document.createElement("td");
      const binPill = document.createElement("span");
      binPill.className = `pill pill-${row.final_bin}`;
      binPill.textContent = row.final_bin || "—";
      binTd.appendChild(binPill);
      tr.appendChild(binTd);

      addCell(row.vision_label || "none");
      addCell(row.confidence !== null && row.confidence !== undefined ? fmtPct(row.confidence) : "—");
      addCell(row.metal_detected ? "Detected" : "No", row.metal_detected ? "tag-yes" : "tag-no");

      const reasonTd = document.createElement("td");
      if (row.mismatch) {
        const p = document.createElement("span");
        p.className = "pill pill-warn";
        p.textContent = REASON_LABELS[row.reason] || row.reason;
        reasonTd.appendChild(p);
      } else {
        reasonTd.textContent = REASON_LABELS[row.reason] || row.reason;
      }
      tr.appendChild(reasonTd);

      const respText =
        row.response_ms !== null && row.response_ms !== undefined
          ? `${Math.round(row.response_ms)} ms`
          : row.latency_ms !== null && row.latency_ms !== undefined
            ? `${Math.round(row.latency_ms)} ms*`
            : "—";
      addCell(respText, row.response_ms > 2000 ? "tag-err" : "");

      if (row.true_label) {
        const match = row.true_label === row.final_bin;
        addCell(`${row.true_label} ${match ? "✓" : "✗"}`, match ? "tag-yes" : "tag-err");
      } else {
        addCell("—", "tag-no");
      }

      tbody.appendChild(tr);
    }
  }

  function renderAll(data) {
    latestData = data;
    renderKPIs(data);
    renderFillLevels(data);
    renderDonut(data);
    renderReasons(data);
    renderTrend(data);
    renderTable(data);
    byId("last-sync").textContent = `Last sync: ${fmtTime(data.updated_at)}`;
  }

  async function poll() {
    if (!liveEnabled) return;
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 3000);
    try {
      const res = await fetch("/api/overview", { cache: "no-store", signal: controller.signal });
      if (!res.ok) throw new Error("unavailable");
      const data = await res.json();
      setStatus("live", "Live");
      renderAll(data);
    } catch {
      setStatus("offline", "Reconnecting…");
    } finally {
      clearTimeout(timeout);
      if (liveEnabled) pollTimer = setTimeout(poll, 1500);
    }
  }

  // Event listeners
  document.querySelectorAll(".chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeFilter = btn.dataset.filter;
      if (latestData) renderTable(latestData);
    });
  });

  document.querySelectorAll(".seg").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".seg").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      activeTrend = btn.dataset.trend;
      if (latestData) renderTrend(latestData);
    });
  });

  byId("search-input").addEventListener("input", (e) => {
    searchQuery = e.target.value;
    if (latestData) renderTable(latestData);
  });

  byId("toggle-live").addEventListener("click", () => {
    liveEnabled = !liveEnabled;
    byId("toggle-live-label").textContent = liveEnabled ? "Pause" : "Resume";
    byId("toggle-live-icon").setAttribute("href", liveEnabled ? "#i-pause" : "#i-play");
    if (liveEnabled) {
      setStatus("connecting", "Connecting…");
      poll();
    } else {
      clearTimeout(pollTimer);
      setStatus("paused", "Paused");
    }
  });

  poll();
})();
