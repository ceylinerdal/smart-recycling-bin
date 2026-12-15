(() => {
  "use strict";

  const byId = (id) => document.getElementById(id);
  const SVG_NS = "http://www.w3.org/2000/svg";
  const THEME_KEY = "p02-dashboard-theme";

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

  const REASON_EXPLANATIONS = {
    vision_paper: "Inductive metal sensor did not trigger and camera classified the item as paper.",
    vision_plastic: "Inductive metal sensor did not trigger and camera classified the item as plastic.",
    sensor_metal: "Inductive metal sensor detected metal, taking priority and routing to the Metal bin.",
    sensor_metal_no_vision: "Inductive metal sensor detected metal without a camera prediction.",
    sensor_metal_late: "Metal sensor triggered after initial classification, overriding the gate to Metal.",
    vision_metal_without_sensor: "Camera predicted metal but the inductive sensor did not confirm metal. Safely routed to Paper and flagged as a mismatch.",
    default_uncertain: "Camera confidence was below threshold; safely routed to default Paper bin.",
    default_no_vision: "No camera result received before timeout; safely routed to default Paper bin.",
    default_other: "Unrecognized camera class; safely routed to default Paper bin.",
  };

  let latestData = null;
  let activeFilter = "all";
  let activeTrend = "response";
  let searchQuery = "";
  let liveEnabled = true;
  let pollTimer = null;
  let selectedSortId = null;
  let toastTimer = null;

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function binColor(key) {
    return cssVar(`--${key}`) || "#4c826a";
  }

  function fmtTime(iso) {
    if (!iso) return "—";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }

  function fmtDateTime(iso) {
    if (!iso) return "—";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    return d.toLocaleString([], {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }

  function fmtPct(ratio) {
    if (ratio === null || ratio === undefined) return "—";
    return (ratio * 100).toFixed(1) + "%";
  }

  function showToast(message) {
    const el = byId("toast");
    el.textContent = message;
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      el.hidden = true;
    }, 2400);
  }

  function setStatus(state, text) {
    document.body.dataset.status = state;
    byId("connection-text").textContent = text;
  }

  function syncThemeButton() {
    const isDark = document.documentElement.dataset.theme === "dark";
    byId("toggle-theme-label").textContent = isDark ? "Light" : "Dark";
    byId("toggle-theme-icon").setAttribute("href", isDark ? "#i-sun" : "#i-moon");
  }

  function setTheme(theme) {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch {
      // ignore storage errors in private browsing
    }
    syncThemeButton();
    if (latestData) {
      renderDonut(latestData);
      renderTrend(latestData);
    }
  }

  function setFilter(filterVal, notify = false) {
    activeFilter = filterVal;
    document.querySelectorAll(".chip").forEach((b) => {
      b.classList.toggle("active", b.dataset.filter === filterVal);
    });
    document.querySelectorAll(".fill-card").forEach((card) => {
      card.classList.toggle("is-filtered", card.dataset.bin === filterVal);
    });
    if (latestData) renderTable(latestData);
    if (notify) {
      const label = filterVal === "all" ? "All bins" : filterVal.charAt(0).toUpperCase() + filterVal.slice(1);
      showToast(`Filtered log: ${label}`);
    }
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

    byId("meta-avg-conf").textContent = fmtPct(m.avg_confidence);
    byId("meta-avg-lat").textContent =
      m.avg_latency_ms !== null && m.avg_latency_ms !== undefined
        ? `${Math.round(m.avg_latency_ms)} ms`
        : "—";
    byId("meta-wrong-gate").textContent = fmtPct(m.wrong_gate_rate);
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
      ? `Last ultrasonic reading at ${fmtTime(latest.timestamp)} · Click a bin to filter log`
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
      cx, cy, r, fill: "none", stroke: cssVar("--bar-bg") || "#eaefe7", "stroke-width": stroke,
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
        stroke: binColor(s.key),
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
      const row = document.createElement("button");
      row.type = "button";
      row.className = "reason-row";
      row.title = `Click to search "${item.reason}" in Live Sort Log`;
      row.addEventListener("click", () => {
        searchQuery = item.reason;
        byId("search-input").value = item.reason;
        setFilter("all");
        byId("log-section").scrollIntoView({ behavior: "smooth", block: "start" });
        showToast(`Filtered by reason: ${REASON_LABELS[item.reason] || item.reason}`);
      });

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
        bar.style.background = cssVar("--warn") || "#a46c18";
      }
      bg.appendChild(bar);

      row.append(meta, bg);
      container.appendChild(row);
    }
  }

  function renderFillHistoryChart(svg, emptyEl, history) {
    byId("trend-title").textContent = "Bin Fill-Level History";
    byId("trend-subtitle").textContent = "Last 30 ultrasonic readings per compartment (%)";
    byId("fill-chart-legend").hidden = false;

    if (!history || history.length === 0) {
      emptyEl.hidden = false;
      emptyEl.textContent = "No ultrasonic fill-level history recorded yet.";
      return;
    }
    emptyEl.hidden = true;

    const W = 560, H = 220;
    const padL = 44, padR = 16, padT = 16, padB = 26;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const gridColor = cssVar("--grid-line") || "#e6ece3";
    const labelColor = cssVar("--chart-label") || "#506459";
    const dangerColor = cssVar("--danger") || "#ac4d3b";
    const ptStroke = cssVar("--point-stroke") || "#ffffff";

    const xOf = (i) =>
      history.length === 1 ? padL + plotW / 2 : padL + (i / (history.length - 1)) * plotW;
    const yOf = (v) => padT + plotH - (Math.max(0, Math.min(100, v)) / 100) * plotH;

    for (const t of [0, 25, 50, 75, 100]) {
      const y = yOf(t);
      svg.appendChild(svgEl("line", {
        x1: padL, y1: y, x2: W - padR, y2: y, stroke: gridColor, "stroke-width": 1,
      }));
      const lbl = svgEl("text", {
        x: padL - 8, y: y + 4, "text-anchor": "end", fill: labelColor, "font-size": "11",
      });
      lbl.textContent = `${t}%`;
      svg.appendChild(lbl);
    }

    // 85% Full alert line
    const alertY = yOf(85);
    svg.appendChild(svgEl("line", {
      x1: padL, y1: alertY, x2: W - padR, y2: alertY,
      stroke: dangerColor,
      "stroke-width": 1.4,
      "stroke-dasharray": "5 5",
    }));

    const seriesDefs = [
      { key: "paper", field: "paper_pct", label: "Paper" },
      { key: "plastic", field: "plastic_pct", label: "Plastic" },
      { key: "metal", field: "metal_pct", label: "Metal" },
    ];

    for (const def of seriesDefs) {
      const color = binColor(def.key);
      const pts = history.map((d, i) => `${xOf(i).toFixed(1)},${yOf(Number(d[def.field] || 0)).toFixed(1)}`);
      if (history.length > 1) {
        svg.appendChild(svgEl("polyline", {
          points: pts.join(" "),
          fill: "none",
          stroke: color,
          "stroke-width": 2.3,
          "stroke-linejoin": "round",
          "stroke-linecap": "round",
        }));
      }
      history.forEach((d, i) => {
        const v = Number(d[def.field] || 0);
        const circle = svgEl("circle", {
          cx: xOf(i), cy: yOf(v), r: 3.1,
          fill: color,
          stroke: ptStroke,
          "stroke-width": 1.2,
        });
        const title = svgEl("title");
        title.textContent = `${def.label}: ${v}% (${fmtTime(d.timestamp)})`;
        circle.appendChild(title);
        svg.appendChild(circle);
      });
    }
  }

  function renderTrend(data) {
    const svg = byId("trend-chart");
    const emptyEl = byId("trend-empty");
    svg.replaceChildren();

    if (activeTrend === "fill") {
      renderFillHistoryChart(svg, emptyEl, data.fill_levels.history);
      return;
    }
    byId("fill-chart-legend").hidden = true;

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

    const gridColor = cssVar("--grid-line") || "#e6ece3";
    const labelColor = cssVar("--chart-label") || "#506459";
    const lineColor = isResp ? (cssVar("--chart-line") || "#244d3d") : (cssVar("--ok") || "#367b3a");
    const areaColor = isResp ? (cssVar("--chart-area") || "rgba(36, 77, 61, 0.10)") : (cssVar("--acc-area") || "rgba(54, 123, 58, 0.12)");
    const badColor = cssVar("--danger") || "#ac4d3b";
    const okColor = cssVar("--ok") || "#367b3a";
    const ptStroke = cssVar("--point-stroke") || "#ffffff";

    const values = series.map((d) => (isResp ? d.response_ms : d.accuracy));
    const maxY = isResp ? Math.max(2400, ...values) : 100;
    const minY = 0;

    const xOf = (i) =>
      series.length === 1 ? padL + plotW / 2 : padL + (i / (series.length - 1)) * plotW;
    const yOf = (v) => padT + plotH - ((v - minY) / (maxY - minY)) * plotH;

    const ticks = isResp ? [0, 1000, 2000, Math.round(maxY)] : [0, 50, 90, 100];
    for (const t of ticks) {
      const y = yOf(t);
      svg.appendChild(svgEl("line", {
        x1: padL, y1: y, x2: W - padR, y2: y, stroke: gridColor, "stroke-width": 1,
      }));
      const lbl = svgEl("text", {
        x: padL - 8, y: y + 4, "text-anchor": "end", fill: labelColor, "font-size": "11",
      });
      lbl.textContent = isResp ? `${t}` : `${t}%`;
      svg.appendChild(lbl);
    }

    const targetVal = isResp ? 2000 : 90;
    const targetY = yOf(targetVal);
    svg.appendChild(svgEl("line", {
      x1: padL, y1: targetY, x2: W - padR, y2: targetY,
      stroke: isResp ? badColor : okColor,
      "stroke-width": 1.5,
      "stroke-dasharray": "5 5",
    }));

    const pts = series.map((d, i) => `${xOf(i).toFixed(1)},${yOf(isResp ? d.response_ms : d.accuracy).toFixed(1)}`);

    if (series.length > 1) {
      const areaPts = `${padL},${padT + plotH} ${pts.join(" ")} ${xOf(series.length - 1).toFixed(1)},${padT + plotH}`;
      svg.appendChild(svgEl("polygon", { points: areaPts, fill: areaColor }));
      svg.appendChild(svgEl("polyline", {
        points: pts.join(" "),
        fill: "none",
        stroke: lineColor,
        "stroke-width": 2.4,
        "stroke-linejoin": "round",
        "stroke-linecap": "round",
      }));
    }

    series.forEach((d, i) => {
      const v = isResp ? d.response_ms : d.accuracy;
      const bad = isResp ? v > 2000 : v < 90;
      const circle = svgEl("circle", {
        cx: xOf(i), cy: yOf(v), r: 3.6,
        fill: bad ? badColor : lineColor,
        stroke: ptStroke,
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

  function getFilteredRows(data) {
    const q = searchQuery.trim().toLowerCase();
    return data.recent_sorts.filter((row) => {
      if (activeFilter === "mismatch" && !row.mismatch) return false;
      if (activeFilter !== "all" && activeFilter !== "mismatch" && row.final_bin !== activeFilter) {
        return false;
      }
      if (q) {
        const hay = `${row.id} ${row.item_id || ""} ${row.final_bin} ${row.vision_label || ""} ${row.reason || ""} ${row.true_label || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }

  function renderTable(data) {
    const tbody = byId("sorts-tbody");
    tbody.replaceChildren();

    const filtered = getFilteredRows(data);

    byId("table-summary").textContent =
      `Showing ${filtered.length} of ${data.recent_sorts.length} recent sorts · Click any row to inspect details`;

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
      tr.className = "clickable-row" + (row.id === selectedSortId ? " selected-row" : "");
      tr.tabIndex = 0;
      tr.setAttribute("aria-label", `Inspect sort event #${row.id}`);
      tr.addEventListener("click", () => openDrawer(row.id));
      tr.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          openDrawer(row.id);
        }
      });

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

  function parseProbs(probsJson) {
    if (!probsJson) return null;
    try {
      const parsed = typeof probsJson === "string" ? JSON.parse(probsJson) : probsJson;
      if (!parsed || typeof parsed !== "object") return null;
      return parsed;
    } catch {
      return null;
    }
  }

  function renderDrawer() {
    if (selectedSortId === null || !latestData) return;
    const list = getFilteredRows(latestData);
    const idx = list.findIndex((r) => r.id === selectedSortId);
    const row = idx >= 0 ? list[idx] : latestData.recent_sorts.find((r) => r.id === selectedSortId);
    if (!row) {
      closeDrawer();
      return;
    }

    byId("drawer-kicker").textContent = fmtDateTime(row.timestamp);
    byId("drawer-title").textContent = `Sort Event #${row.id}`;
    byId("drawer-prev").disabled = idx <= 0;
    byId("drawer-next").disabled = idx < 0 || idx >= list.length - 1;

    const body = byId("drawer-body");
    body.replaceChildren();

    // Hero summary
    const hero = document.createElement("div");
    hero.className = "drawer-hero";
    const heroLeft = document.createElement("div");
    const binLabel = document.createElement("div");
    binLabel.className = "kpi-label";
    binLabel.textContent = "Final Routed Bin";
    const binPill = document.createElement("span");
    binPill.className = `pill pill-${row.final_bin}`;
    binPill.style.marginTop = ".3rem";
    binPill.textContent = row.final_bin || "—";
    heroLeft.append(binLabel, binPill);

    const statusBadge = document.createElement("span");
    if (row.mismatch) {
      statusBadge.className = "badge warn";
      statusBadge.textContent = "Sensor Mismatch";
    } else if (row.true_label) {
      const ok = row.true_label === row.final_bin;
      statusBadge.className = "badge " + (ok ? "ok" : "danger");
      statusBadge.textContent = ok ? "Verified Correct ✓" : `Wrong Gate (True: ${row.true_label})`;
    } else {
      statusBadge.className = "badge";
      statusBadge.textContent = "Unlabeled Live Sort";
    }
    hero.append(heroLeft, statusBadge);
    body.appendChild(hero);

    // Decision Explanation
    const decSec = document.createElement("section");
    decSec.className = "drawer-section";
    const decH = document.createElement("h3");
    decH.textContent = "Sensor-Fusion Decision";
    const decBox = document.createElement("div");
    decBox.className = "decision-box";
    const decTitle = document.createElement("strong");
    decTitle.textContent = REASON_LABELS[row.reason] || row.reason || "Unknown";
    const decDesc = document.createElement("span");
    decDesc.className = "muted";
    decDesc.style.margin = "0";
    decDesc.textContent =
      REASON_EXPLANATIONS[row.reason] ||
      "Decision recorded by backend/decision.py from camera and inductive sensor inputs.";
    decBox.append(decTitle, decDesc);
    decSec.append(decH, decBox);
    body.appendChild(decSec);

    // Model Class Probabilities
    const probs = parseProbs(row.probs_json);
    const probSec = document.createElement("section");
    probSec.className = "drawer-section";
    const probH = document.createElement("h3");
    probH.textContent = "Vision Model Class Probabilities";
    probSec.appendChild(probH);

    if (probs && Object.keys(probs).length > 0) {
      const probList = document.createElement("div");
      probList.className = "prob-list";
      const entries = Object.entries(probs).sort((a, b) => Number(b[1]) - Number(a[1]));
      for (const [cls, val] of entries) {
        const pct = Math.max(0, Math.min(100, Number(val) * 100));
        const pRow = document.createElement("div");
        pRow.className = "prob-row";

        const meta = document.createElement("div");
        meta.className = "prob-meta";
        const nameEl = document.createElement("span");
        nameEl.style.textTransform = "capitalize";
        nameEl.style.fontWeight = "600";
        nameEl.textContent = cls;
        const valEl = document.createElement("span");
        valEl.className = "muted";
        valEl.textContent = `${pct.toFixed(1)}%`;
        meta.append(nameEl, valEl);

        const bg = document.createElement("div");
        bg.className = "prob-bg";
        const fill = document.createElement("div");
        fill.className = "prob-fill";
        fill.style.width = `${pct.toFixed(1)}%`;
        fill.style.background =
          cls === "paper" || cls === "plastic" || cls === "metal"
            ? binColor(cls)
            : cssVar("--forest");
        bg.appendChild(fill);

        pRow.append(meta, bg);
        probList.appendChild(pRow);
      }
      probSec.appendChild(probList);
    } else {
      const noProbs = document.createElement("p");
      noProbs.className = "muted";
      noProbs.style.margin = "0";
      noProbs.textContent = "No class probability breakdown recorded for this event.";
      probSec.appendChild(noProbs);
    }
    body.appendChild(probSec);

    // Telemetry Grid
    const telSec = document.createElement("section");
    telSec.className = "drawer-section";
    const telH = document.createElement("h3");
    telH.textContent = "Event Telemetry";
    const kv = document.createElement("div");
    kv.className = "kv-grid";

    const fields = [
      ["Vision Prediction", row.vision_label || "none"],
      ["Top Confidence", row.confidence !== null && row.confidence !== undefined ? fmtPct(row.confidence) : "—"],
      ["Metal Sensor", row.metal_detected ? "Detected (1)" : "Not detected (0)"],
      ["True Label", row.true_label || "Unlabeled"],
      ["Response Time", row.response_ms !== null && row.response_ms !== undefined ? `${Math.round(row.response_ms)} ms` : "—"],
      ["Vision Latency", row.latency_ms !== null && row.latency_ms !== undefined ? `${Math.round(row.latency_ms)} ms` : "—"],
      ["Camera Retakes", row.retakes !== null && row.retakes !== undefined ? String(row.retakes) : "0"],
      ["Item ID", row.item_id !== null && row.item_id !== undefined ? `#${row.item_id}` : "—"],
      ["Model Version", row.model_version || "—"],
      ["Raw Reason Code", row.reason || "—"],
    ];

    for (const [k, v] of fields) {
      const box = document.createElement("div");
      box.className = "kv-box";
      const sp = document.createElement("span");
      sp.textContent = k;
      const st = document.createElement("strong");
      st.textContent = v;
      box.append(sp, st);
      kv.appendChild(box);
    }

    telSec.append(telH, kv);
    body.appendChild(telSec);
  }

  function openDrawer(sortId) {
    selectedSortId = sortId;
    byId("drawer-backdrop").hidden = false;
    byId("detail-drawer").hidden = false;
    renderDrawer();
    if (latestData) renderTable(latestData);
  }

  function closeDrawer() {
    selectedSortId = null;
    byId("drawer-backdrop").hidden = true;
    byId("detail-drawer").hidden = true;
    if (latestData) renderTable(latestData);
  }

  function stepDrawer(delta) {
    if (selectedSortId === null || !latestData) return;
    const list = getFilteredRows(latestData);
    const idx = list.findIndex((r) => r.id === selectedSortId);
    const next = list[idx + delta];
    if (next) openDrawer(next.id);
  }

  function renderAll(data) {
    latestData = data;
    renderKPIs(data);
    renderFillLevels(data);
    renderDonut(data);
    renderReasons(data);
    renderTrend(data);
    renderTable(data);
    if (selectedSortId !== null) renderDrawer();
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
  syncThemeButton();

  byId("toggle-theme").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    setTheme(next);
    showToast(next === "dark" ? "Dark mode enabled" : "Light mode enabled");
  });

  byId("print-report").addEventListener("click", () => {
    closeDrawer();
    window.print();
  });

  byId("export-sorts-btn").addEventListener("click", () => {
    showToast("Downloading smartbin_sorts.csv…");
  });
  byId("export-fill-btn").addEventListener("click", () => {
    showToast("Downloading smartbin_fill_levels.csv…");
  });

  document.querySelectorAll(".chip").forEach((btn) => {
    btn.addEventListener("click", () => setFilter(btn.dataset.filter));
  });

  document.querySelectorAll(".fill-card").forEach((card) => {
    card.addEventListener("click", () => {
      const bin = card.dataset.bin;
      const next = activeFilter === bin ? "all" : bin;
      setFilter(next, true);
      byId("log-section").scrollIntoView({ behavior: "smooth", block: "start" });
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
      showToast("Live updates resumed");
      poll();
    } else {
      clearTimeout(pollTimer);
      setStatus("paused", "Paused");
      showToast("Live updates paused");
    }
  });

  byId("drawer-close").addEventListener("click", closeDrawer);
  byId("drawer-backdrop").addEventListener("click", closeDrawer);
  byId("drawer-prev").addEventListener("click", () => stepDrawer(-1));
  byId("drawer-next").addEventListener("click", () => stepDrawer(1));

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && selectedSortId !== null) {
      closeDrawer();
    } else if (e.key === "/" && document.activeElement !== byId("search-input") && selectedSortId === null) {
      e.preventDefault();
      byId("search-input").focus();
    } else if (e.key === "ArrowLeft" && selectedSortId !== null) {
      stepDrawer(-1);
    } else if (e.key === "ArrowRight" && selectedSortId !== null) {
      stepDrawer(1);
    }
  });

  poll();
})();
