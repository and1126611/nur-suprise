
"use strict";
// ───────────────────────── 기본 도구 ─────────────────────────
const EMBED = window.__EMBED__ || null;
const SVGNS = "http://www.w3.org/2000/svg";
function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null) continue;
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c != null && c !== false) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
}
function s(tag, attrs, ...kids) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null) continue;
    if (k === "style") e.setAttribute("style", v);
    else if (k === "class") e.setAttribute("class", v);
    else e.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c != null) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
}
const isNum = v => typeof v === "number" && isFinite(v);
const F = {
  int: v => isNum(v) ? Math.round(v).toLocaleString("en-US") : "—",
  f2: v => isNum(v) ? v.toFixed(2) : "—",
  f3: v => isNum(v) ? v.toFixed(3) : "—",
  s3: v => isNum(v) ? (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(3) : "—",
  s2: v => isNum(v) ? (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2) : "—",
  pct: v => isNum(v) ? (v * 100).toFixed(1) + "%" : "—",
  pct0: v => isNum(v) ? Math.round(v * 100) + "%" : "—",
};
const _cv = document.createElement("canvas").getContext("2d");
function textW(t, px = 12) { _cv.font = `${px}px system-ui, -apple-system, "Apple SD Gothic Neo", sans-serif`; return _cv.measureText(String(t)).width; }
function niceStep(range, n) {
  const raw = range / Math.max(n, 1), p = Math.pow(10, Math.floor(Math.log10(raw))), m = raw / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p;
}
function niceDomain(lo, hi, n = 5) {
  if (lo === hi) { hi = lo + 1; }
  const st = niceStep(hi - lo, n);
  const a = Math.floor(lo / st) * st, b = Math.ceil(hi / st) * st;
  const ticks = []; for (let v = a; v <= b + st * 1e-6; v += st) ticks.push(+v.toFixed(10));
  return { lo: a, hi: b, ticks };
}
function scale(d0, d1, r0, r1) { return v => r0 + (v - d0) / (d1 - d0 || 1) * (r1 - r0); }
function tickFmt(v, ticks) {
  const st = ticks.length > 1 ? Math.abs(ticks[1] - ticks[0]) : 1;
  if (st >= 1) return Math.abs(v) >= 1000 ? Math.round(v).toLocaleString("en-US") : v.toFixed(0);
  return v.toFixed(Math.min(4, Math.ceil(-Math.log10(st) - 1e-9)));
}
// 기준선 라벨: 다른 기준선을 가로지르면 선의 왼쪽에 붙인다
function refAnchor(xv, label, others, W) {
  const w = textW(label, 11) + 8;
  const rightFree = xv + w < W && !others.some(o => o > xv + 1 && o < xv + w);
  return rightFree ? "start" : "end";
}

// 툴팁: 값이 먼저(강조), 이름이 뒤
const tip = document.getElementById("tip");
function showTip(ev, title, rows) {
  tip.replaceChildren();
  if (title) tip.append(h("div", { class: "t" }, title));
  for (const r of rows) {
    const line = h("div", { class: "r" });
    if (r.color) { const k = h("i", { class: "k" }); k.style.background = r.color; line.append(k); }
    line.append(h("b", {}, r.value), h("span", { class: "muted" }, r.label || ""));
    tip.append(line);
  }
  tip.style.display = "block";
  const x = Math.min(ev.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
  const y = Math.min(ev.clientY + 14, window.innerHeight - tip.offsetHeight - 8);
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
function hideTip() { tip.style.display = "none"; }
function bindTip(el, title, rows) {
  el.addEventListener("pointermove", e => showTip(e, title, rows));
  el.addEventListener("pointerleave", hideTip);
  el.setAttribute("tabindex", "0");
  el.addEventListener("focus", () => { const b = el.getBoundingClientRect(); showTip({ clientX: b.right, clientY: b.top }, title, rows); });
  el.addEventListener("blur", hideTip);
}

// 막대 경로: 데이터 끝만 4px 둥글게, 기준선 쪽은 직각
function barPath(xBase, xEnd, y, hgt, r = 4) {
  const dir = xEnd >= xBase ? 1 : -1, len = Math.abs(xEnd - xBase), rr = Math.min(r, len, hgt / 2);
  if (len < 0.5) return "";
  const xe = xEnd, xb = xBase;
  return dir > 0
    ? `M${xb},${y}H${xe - rr}Q${xe},${y} ${xe},${y + rr}V${y + hgt - rr}Q${xe},${y + hgt} ${xe - rr},${y + hgt}H${xb}Z`
    : `M${xb},${y}H${xe + rr}Q${xe},${y} ${xe},${y + rr}V${y + hgt - rr}Q${xe},${y + hgt} ${xe + rr},${y + hgt}H${xb}Z`;
}
function colPath(x, yBase, yEnd, w, r = 4) {
  const len = yBase - yEnd, rr = Math.min(r, len, w / 2);
  if (len < 0.5) return "";
  return `M${x},${yBase}V${yEnd + rr}Q${x},${yEnd} ${x + rr},${yEnd}H${x + w - rr}Q${x + w},${yEnd} ${x + w},${yEnd + rr}V${yBase}Z`;
}

// 반응형 차트 상자
function chartBox(draw) {
  const box = h("div", {});
  let last = 0;
  const ro = new ResizeObserver(ents => {
    const w = Math.floor(ents[0].contentRect.width);
    if (w > 0 && Math.abs(w - last) > 2) { last = w; box.replaceChildren(draw(w)); }
  });
  ro.observe(box);
  return box;
}

function legend(items) {
  return h("div", { class: "legend" }, items.map(it => {
    const i = h("i", { class: it.dot ? "dot" : "" }); i.style.background = it.color;
    return h("span", {}, i, it.name);
  }));
}

// ── 가로 막대 (기대 범위 띠, 기준선 지원). 음수 허용 ──
function barH(o) {
  const rows = o.rows.filter(r => isNum(r.value));
  return chartBox(W => {
    const labW = Math.min(Math.max(...rows.map(r => textW(r.label)), 40) + 12, W * 0.42);
    const valW = Math.max(...rows.map(r => textW((o.fmt || F.f3)(r.value), 11)), 30) + 10;
    const top = o.refs && o.refs.length ? 20 : 4, rowH = 26, bh = 14, bottom = 22;
    const Hh = top + rows.length * rowH + bottom;
    const vals = rows.flatMap(r => [r.value, ...(r.band || [])]).concat((o.refs || []).map(r => r.v), [0]);
    const dom = o.domain ? niceDomain(o.domain[0], o.domain[1]) : niceDomain(Math.min(...vals), Math.max(...vals));
    const negs = rows.filter(r => r.value < 0);
    const negW = negs.length ? Math.max(...negs.map(r => textW((o.fmt || F.f3)(r.value), 11))) + 10 : 0;
    const x = scale(dom.lo, dom.hi, labW + negW, W - valW);
    const svg = s("svg", { width: W, height: Hh, role: "img", "aria-label": o.title || "막대 그래프" });
    for (const t of dom.ticks) {
      svg.append(s("line", { x1: x(t), x2: x(t), y1: top, y2: Hh - bottom, style: "stroke:var(--grid);stroke-width:1" }));
      svg.append(s("text", { x: x(t), y: Hh - 6, "text-anchor": "middle" }, tickFmt(t, dom.ticks)));
    }
    svg.append(s("line", { x1: x(0), x2: x(0), y1: top, y2: Hh - bottom, style: "stroke:var(--axis);stroke-width:1" }));
    rows.forEach((r, i) => {
      const y = top + i * rowH + (rowH - bh) / 2;
      const g = s("g", { class: "row" });
      svg.append(s("text", { x: labW - 8, y: y + bh / 2 + 4, "text-anchor": "end", class: "lab" }, r.label));
      if (r.band) svg.append(s("rect", { x: x(r.band[0]), y: y - 3, width: Math.max(1, x(r.band[1]) - x(r.band[0])), height: bh + 6, rx: 2,
        style: "fill:var(--band);stroke:var(--band-edge);stroke-width:1" }));
      g.append(s("path", { class: "mark", d: barPath(x(0), x(r.value), y, bh), style: `fill:${r.color || o.color || "var(--series-1)"}` }));
      const tx = r.value >= 0 ? x(r.value) + 6 : x(r.value) - 6;
      g.append(s("text", { x: tx, y: y + bh / 2 + 4, "text-anchor": r.value >= 0 ? "start" : "end", class: "val" }, (o.fmt || F.f3)(r.value)));
      const hit = s("rect", { class: "hit", x: 0, y: top + i * rowH, width: W, height: rowH });
      g.prepend(hit);
      bindTip(hit, r.label, r.tip || [{ value: (o.fmt || F.f3)(r.value), label: o.valueName || "" }]);
      svg.append(g);
    });
    for (const rf of o.refs || []) {
      svg.append(s("line", { x1: x(rf.v), x2: x(rf.v), y1: top - 4, y2: Hh - bottom, style: "stroke:var(--text-secondary);stroke-width:1.5;stroke-dasharray:6 4" }));
      const anchor = refAnchor(x(rf.v), rf.label, [], W);
      svg.append(s("text", { x: x(rf.v) + (anchor === "start" ? 4 : -4), y: top - 8, "text-anchor": anchor }, rf.label));
    }
    return svg;
  });
}

// ── 묶음 가로 막대 ──
function groupedBarH(o) {
  const wrap = h("div", {});
  wrap.append(legend(o.series.map(sr => ({ name: sr.name, color: sr.color }))));
  wrap.append(chartBox(W => {
    const n = o.series.length, bh = 12, gap = 2, gpad = 14;
    const gh = n * bh + (n - 1) * gap + gpad;
    const labW = Math.min(Math.max(...o.cats.map(c => textW(c)), 40) + 12, W * 0.4);
    const all = o.series.flatMap(sr => sr.values.filter(isNum)).concat([0], (o.refs || []).map(r => r.v));
    const valW = Math.max(...all.map(v => textW((o.fmt || F.f3)(v), 11)), 30) + 10;
    const top = o.refs && o.refs.length ? 20 : 4, bottom = 22, Hh = top + o.cats.length * gh + bottom;
    const dom = niceDomain(Math.min(...all), Math.max(...all));
    const negv = o.series.flatMap(sr => sr.values.filter(v => isNum(v) && v < 0));
    const negW = negv.length ? Math.max(...negv.map(v => textW((o.fmt || F.f3)(v), 11))) + 10 : 0;
    const x = scale(dom.lo, dom.hi, labW + negW, W - valW);
    const svg = s("svg", { width: W, height: Hh, role: "img", "aria-label": o.title || "묶음 막대 그래프" });
    for (const t of dom.ticks) {
      svg.append(s("line", { x1: x(t), x2: x(t), y1: top, y2: Hh - bottom, style: "stroke:var(--grid);stroke-width:1" }));
      svg.append(s("text", { x: x(t), y: Hh - 6, "text-anchor": "middle" }, tickFmt(t, dom.ticks)));
    }
    svg.append(s("line", { x1: x(0), x2: x(0), y1: top, y2: Hh - bottom, style: "stroke:var(--axis);stroke-width:1" }));
    o.cats.forEach((c, ci) => {
      const y0 = top + ci * gh + gpad / 2;
      svg.append(s("text", { x: labW - 8, y: y0 + (gh - gpad) / 2 + 4, "text-anchor": "end", class: "lab" }, c));
      o.series.forEach((sr, si) => {
        const v = sr.values[ci]; if (!isNum(v)) return;
        const y = y0 + si * (bh + gap), g = s("g", { class: "row" });
        g.append(s("rect", { class: "hit", x: labW, y: y - 1, width: W - labW, height: bh + 2 }));
        g.append(s("path", { class: "mark", d: barPath(x(0), x(v), y, bh), style: `fill:${sr.color}` }));
        g.append(s("text", { x: v >= 0 ? x(v) + 6 : x(v) - 6, y: y + bh - 2, "text-anchor": v >= 0 ? "start" : "end", class: "val" }, (o.fmt || F.f3)(v)));
        bindTip(g.firstChild, c, o.series.map((q) => ({ value: (o.fmt || F.f3)(q.values[ci]), label: q.name, color: q.color })));
        svg.append(g);
      });
    });
    for (const rf of o.refs || []) {
      svg.append(s("line", { x1: x(rf.v), x2: x(rf.v), y1: top - 4, y2: Hh - bottom, style: "stroke:var(--text-secondary);stroke-width:1.5;stroke-dasharray:6 4" }));
      svg.append(s("text", { x: x(rf.v) + 4, y: top - 8 }, rf.label));
    }
    return svg;
  }));
  return wrap;
}

// ── 점 + 신뢰구간 ──
function dotWhisker(o) {
  const rows = o.rows.filter(r => isNum(r.value));
  return chartBox(W => {
    const labW = Math.min(Math.max(...rows.map(r => textW(r.label)), 40) + 12, W * 0.4);
    const refsN = (o.refs || []).length, top = 6 + refsN * 14, rowH = 28, bottom = 22;
    const Hh = top + rows.length * rowH + bottom;
    const vals = rows.flatMap(r => [r.value, r.lo, r.hi].filter(isNum)).concat((o.refs || []).map(r => r.v));
    if (o.zero !== false) vals.push(0);
    const dom = o.domain ? niceDomain(o.domain[0], o.domain[1]) : niceDomain(Math.min(...vals), Math.max(...vals));
    const valW = Math.max(...rows.map(r => textW((o.fmt || F.f3)(r.value), 11)), 30) + 18, x = scale(dom.lo, dom.hi, labW, W - valW);
    const svg = s("svg", { width: W, height: Hh, role: "img", "aria-label": o.title || "점과 구간" });
    for (const t of dom.ticks) {
      svg.append(s("line", { x1: x(t), x2: x(t), y1: top, y2: Hh - bottom, style: "stroke:var(--grid);stroke-width:1" }));
      svg.append(s("text", { x: x(t), y: Hh - 6, "text-anchor": "middle" }, tickFmt(t, dom.ticks)));
    }
    const refX = (o.refs || []).map(rf => x(rf.v));
    (o.refs || []).forEach((rf, i) => {
      svg.append(s("line", { x1: x(rf.v), x2: x(rf.v), y1: 6 + i * 14 + 4, y2: Hh - bottom, style: "stroke:var(--text-secondary);stroke-width:1.5;stroke-dasharray:6 4" }));
      const anchor = refAnchor(x(rf.v), rf.label, refX.filter((_, j) => j !== i), W);
      svg.append(s("text", { x: x(rf.v) + (anchor === "start" ? 4 : -4), y: 6 + i * 14 + 8, "text-anchor": anchor }, rf.label));
    });
    rows.forEach((r, i) => {
      const cy = top + i * rowH + rowH / 2, g = s("g", { class: "row" });
      svg.append(s("text", { x: labW - 8, y: cy + 4, "text-anchor": "end", class: "lab" }, r.label));
      g.append(s("rect", { class: "hit", x: 0, y: cy - rowH / 2, width: W, height: rowH }));
      if (isNum(r.lo) && isNum(r.hi)) {
        g.append(s("line", { x1: x(r.lo), x2: x(r.hi), y1: cy, y2: cy, style: `stroke:${r.color || "var(--series-1)"};stroke-width:2;stroke-linecap:round` }));
        for (const e of [r.lo, r.hi]) g.append(s("line", { x1: x(e), x2: x(e), y1: cy - 5, y2: cy + 5, style: `stroke:${r.color || "var(--series-1)"};stroke-width:2;stroke-linecap:round` }));
      }
      g.append(s("circle", { class: "mark", cx: x(r.value), cy, r: 5, style: `fill:${r.color || "var(--series-1)"};stroke:var(--surface-1);stroke-width:2` }));
      g.append(s("text", { x: W - 4, y: cy + 4, "text-anchor": "end", class: "val" }, (o.fmt || F.f3)(r.value)));
      bindTip(g.firstChild, r.label, r.tip || [
        { value: (o.fmt || F.f3)(r.value), label: o.valueName || "값" },
        ...(isNum(r.lo) ? [{ value: `${(o.fmt || F.f3)(r.lo)} ~ ${(o.fmt || F.f3)(r.hi)}`, label: o.ciName || "구간" }] : [])]);
      svg.append(g);
    });
    return svg;
  });
}

// ── 전체 대비 비율 (tall segmented bar) ──
const INK_DARK = new Set(["var(--series-4)", "var(--warning)", "var(--ord-1)"]);
function segBars(o) {
  const wrap = h("div", {});
  wrap.append(legend(o.names.map((n, i) => ({ name: o.labels ? o.labels[i] : n, color: o.colors[i] }))));
  wrap.append(chartBox(W => {
    const labW = o.rows.length > 1 || o.rows[0].label ? Math.min(Math.max(...o.rows.map(r => textW(r.label || "")), 10) + 12, W * 0.3) : 0;
    const bh = 28, rowH = 40, Hh = o.rows.length * rowH;
    const svg = s("svg", { width: W, height: Hh, role: "img", "aria-label": o.title || "비율 막대" });
    o.rows.forEach((r, i) => {
      const y = i * rowH + (rowH - bh) / 2;
      if (labW) svg.append(s("text", { x: labW - 8, y: y + bh / 2 + 4, "text-anchor": "end", class: "lab" }, r.label));
      const tot = o.names.reduce((a, n) => a + (isNum(r.parts[n]) ? r.parts[n] : 0), 0) || 1;
      const avail = W - labW - 2 * (o.names.length - 1);
      let cx = labW;
      o.names.forEach((n, j) => {
        const v = isNum(r.parts[n]) ? r.parts[n] : 0; if (v <= 0) return;
        const w = Math.max(avail * v / tot, 1), g = s("g", { class: "row" });
        g.append(s("rect", { class: "mark", x: cx, y, width: w, height: bh, rx: Math.min(4, w / 2), style: `fill:${o.colors[j]}` }));
        const share = v / tot, lab = o.fmtPart ? o.fmtPart(v, share) : F.pct0(share);
        if (textW(lab, 11) + 12 < w) g.append(s("text", { x: cx + 6, y: y + bh / 2 + 4, style: `fill:${INK_DARK.has(o.colors[j]) ? "#0b0b0b" : "#ffffff"};font-size:11px` }, lab));
        bindTip(g, r.label || "", [{ value: F.pct(share), label: o.labels ? o.labels[j] : n, color: o.colors[j] }, ...(o.showRaw ? [{ value: F.int(v), label: "개수" }] : [])]);
        svg.append(g);
        cx += w + 2;
      });
    });
    return svg;
  }));
  return wrap;
}

// ── 히스토그램 ──
function histogram(o) {
  return chartBox(W => {
    const left = 44, right = 12, top = 22, bottom = 24, Hh = 220;
    const n = o.counts.length, maxC = Math.max(...o.counts, 1);
    const yd = niceDomain(0, maxC, 4), y = scale(0, yd.hi, Hh - bottom, top);
    const x = scale(o.edges[0], o.edges[n], left, W - right);
    const svg = s("svg", { width: W, height: Hh, role: "img", "aria-label": o.title || "히스토그램" });
    for (const t of yd.ticks) {
      svg.append(s("line", { x1: left, x2: W - right, y1: y(t), y2: y(t), style: "stroke:var(--grid);stroke-width:1" }));
      svg.append(s("text", { x: left - 6, y: y(t) + 4, "text-anchor": "end" }, F.int(t)));
    }
    const xd = niceDomain(o.edges[0], o.edges[n], 6);
    for (const t of xd.ticks) if (t >= o.edges[0] - 1e-9 && t <= o.edges[n] + 1e-9)
      svg.append(s("text", { x: x(t), y: Hh - 6, "text-anchor": "middle" }, tickFmt(t, xd.ticks)));
    o.counts.forEach((c, i) => {
      const x0 = x(o.edges[i]) + 1, w = Math.min(Math.max(x(o.edges[i + 1]) - x(o.edges[i]) - 2, 1), 24);
      const g = s("g", { class: "row" });
      g.append(s("rect", { class: "hit", x: x(o.edges[i]), y: top, width: x(o.edges[i + 1]) - x(o.edges[i]), height: Hh - bottom - top }));
      if (c > 0) g.append(s("path", { class: "mark", d: colPath(x0, y(0), y(c), w), style: "fill:var(--series-1)" }));
      bindTip(g.firstChild, `${F.f3(o.edges[i])} ~ ${F.f3(o.edges[i + 1])}`, [{ value: F.int(c), label: "클립" }]);
      svg.append(g);
    });
    svg.append(s("line", { x1: left, x2: W - right, y1: y(0), y2: y(0), style: "stroke:var(--axis);stroke-width:1" }));
    if (o.ref) {
      svg.append(s("line", { x1: x(o.ref.v), x2: x(o.ref.v), y1: top - 6, y2: Hh - bottom, style: "stroke:var(--text-secondary);stroke-width:1.5;stroke-dasharray:6 4" }));
      svg.append(s("text", { x: x(o.ref.v) - 4, y: top - 10, "text-anchor": "end" }, o.ref.label));
    }
    return svg;
  });
}

// ── 공용 조각 ──
function tableEl(cols, rows) {
  const t = h("table", {});
  t.append(h("thead", {}, h("tr", {}, cols.map(c => h("th", { class: c.num ? "num" : "" }, c.label)))));
  const tb = h("tbody", {});
  for (const r of rows) tb.append(h("tr", {}, cols.map(c => {
    const v = c.get ? c.get(r) : r[c.key];
    const td = h("td", { class: c.num ? "num" : "" });
    if (v instanceof Node) td.append(v); else td.textContent = c.fmt ? c.fmt(v, r) : (v == null ? "—" : String(v));
    return td;
  })));
  t.append(tb);
  return h("div", { class: "tablewrap" }, t);
}
function card(title, sub, body, table, opts = {}) {
  const c = h("section", { class: "card" + (opts.wide ? " wide" : "") }, h("h3", {}, title));
  if (sub) c.append(h("p", { class: "sub" }, sub)); else c.append(h("div", { style: "height:8px" }));
  if (body) c.append(body);
  if (table) {
    const holder = h("div", { hidden: "" }, tableEl(table.cols, table.rows));
    const btn = h("button", { type: "button", "aria-expanded": "false" }, "표 보기");
    btn.addEventListener("click", () => { const open = holder.hasAttribute("hidden"); holder.toggleAttribute("hidden"); btn.textContent = open ? "표 닫기" : "표 보기"; btn.setAttribute("aria-expanded", String(open)); });
    c.append(holder, h("footer", {}, btn));
  }
  return c;
}
function emptyCard(title, cmd, wide = false) {
  return h("section", { class: "card" + (wide ? " wide" : "") }, h("h3", {}, title),
    h("div", { class: "empty" }, "아직 결과가 없습니다. ", cmd ? h("code", {}, cmd) : null, cmd ? " 실행 후 표시됩니다." : ""));
}
function tile(label, value, sub, chip) {
  return h("div", { class: "card tile" }, h("div", { class: "lab" }, label), h("div", { class: "val" }, value),
    sub ? h("div", { class: "sub" }, sub) : null, chip || null);
}
const STATUS = {
  pass: ["good", "✓", "통과"], fail: ["critical", "✕", "불통과"], running: ["warning", "◐", "진행 중"],
  pending: ["pending", "○", "대기"], skipped: ["skipped", "–", "건너뜀"], partial: ["warning", "◐", "부분 통과"],
};
function statusChip(st) {
  const [cls, ico, lab] = STATUS[st] || STATUS.pending;
  const i = h("span", { class: "ico" }, ico);
  if (cls === "good") i.style.background = "var(--good)";
  if (cls === "critical") i.style.background = "var(--critical)";
  if (cls === "warning") i.style.background = "var(--warning)";
  return h("span", { class: "chip " + cls }, i, lab);
}
function meter(done, total, label) {
  const fill = h("div", {}); fill.style.width = (total ? Math.min(100, done / total * 100) : 0) + "%";
  return h("div", {}, h("div", { class: "row" }, h("b", {}, `${F.int(done)} / ${F.int(total)}`), h("span", { class: "muted" }, label)),
    h("div", { class: "meter", role: "progressbar", "aria-valuenow": String(done), "aria-valuemax": String(total) }, fill));
}
const TYPES = { vehicle: "차량", pedestrian: "보행자" };
const tname = t => TYPES[t] || t;
const METHOD = { js: "JS (제안)", random_0: "무작위", cue_nll: "단서 NLL", speed_var: "속도 분산", prior_nll: "사전확률 NLL" };
const QUAD = ["agree", "context_violation", "deceptive_cue", "longtail"];
const QUAD_KO = ["일치", "맥락 위반", "기만 단서 후보", "진짜 롱테일"];
const CAT4 = ["var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-4)"];
const ORD = ["var(--ord-1)", "var(--ord-2)", "var(--ord-3)", "var(--ord-4)", "var(--ord-5)", "var(--ord-6)"];

// ───────────────────────── 상태·데이터 ─────────────────────────
const state = { runs: [], run: null, data: null, raw: "", tab: "overview", timer: null, compare: new Set(), cache: {} };
async function getJSON(url) { const r = await fetch(url, { cache: "no-store" }); if (!r.ok) throw new Error(r.status); return r.json(); }
async function fetchRun(name) {
  if (EMBED) return EMBED.run[name];
  return getJSON(`/api/run/${encodeURIComponent(name)}`);
}
function imgSrc(name) { return EMBED ? (state.data.image_data || {})[name] : `/files/${encodeURIComponent(state.run)}/${encodeURIComponent(name)}`; }

async function loadRuns() {
  state.runs = EMBED ? EMBED.runs : await getJSON("/api/runs");
  const sel = document.getElementById("runSel");
  const prev = state.run;
  sel.replaceChildren(...state.runs.map(r => h("option", { value: r.name }, r.name)));
  state.run = prev && state.runs.some(r => r.name === prev) ? prev : (state.runs[0] || {}).name || null;
  if (state.run) sel.value = state.run;
}
async function refresh(force = false) {
  if (!state.run) { renderNoRuns(); return; }
  const main = document.getElementById("main");
  main.classList.add("loading");
  try {
    if (!EMBED) await loadRuns();
    const d = await fetchRun(state.run);
    const raw = JSON.stringify(d);
    if (force || raw !== state.raw) { state.raw = raw; state.data = d; render(); }
    document.getElementById("stamp").textContent = (EMBED ? "스냅샷 · " : "확인 ") + new Date().toLocaleTimeString("ko-KR") +
      (d.updated ? ` · 최근 산출물 ${new Date(d.updated * 1000).toLocaleString("ko-KR")}` : "");
  } catch (e) {
    document.getElementById("stamp").textContent = "불러오기 실패: " + e.message;
  } finally { main.classList.remove("loading"); }
}
function setTimer() {
  clearInterval(state.timer);
  const sec = +document.getElementById("refreshSel").value;
  if (sec > 0 && !EMBED) state.timer = setInterval(() => refresh(false), sec * 1000);
}

// ───────────────────────── 탭 ─────────────────────────
const TABS = [
  ["overview", "개요"], ["data", "데이터 · Day 0–1"], ["models", "모델 · Day 2–3"], ["score", "점수 · Day 4"],
  ["eval", "검토·평가 · Day 5"], ["odd", "ODD · Day 6"],
  ["loco", "LOCO · H5"], ["planner", "플래너 · NPS"], ["eval2", "eval2 확인"], ["compare", "실행 비교"], ["reports", "보고서"],
];
function renderTabs() {
  const nav = document.getElementById("tabs");
  nav.replaceChildren(...TABS.map(([k, lab]) => {
    const b = h("button", { type: "button", role: "tab", "aria-selected": String(state.tab === k) }, lab);
    b.addEventListener("click", () => { state.tab = k; history.replaceState(null, "", "#" + k); renderTabs(); render(); });
    return b;
  }));
}
function renderNoRuns() {
  document.getElementById("main").replaceChildren(h("div", { class: "card" }, h("h3", {}, "실행 결과가 없습니다"),
    h("div", { class: "empty" }, h("code", {}, "data/runs/"), " 아래에 결과가 생기면 자동으로 나타납니다. 합성 데이터 리허설: ", h("code", {}, "make demo"))));
}
function render() {
  const main = document.getElementById("main");
  const d = state.data; if (!d) return;
  const fn = { overview: vOverview, data: vData, models: vModels, score: vScore, eval: vEval, odd: vOdd, loco: vLoco, planner: vPlanner, eval2: vEval2, compare: vCompare, reports: vReports }[state.tab];
  main.replaceChildren(...[].concat(fn(d)));
}

// ── 개요 ──
function vOverview(d) {
  const out = [];
  const next = d.gates.find(g => g.status === "pending") || d.gates.find(g => g.status === "fail");
  if (next) out.push(h("p", { class: "hintline" }, h("b", {}, `다음 단계 · ${typeof next.day === "number" ? "Day " + next.day + " " : next.day === "다음" ? "" : next.day + " "}${next.title}: `),
    next.hint ? h("code", {}, next.hint) : (next.detail || "결과 확인")));
  out.push(h("div", { class: "grid gates" }, d.gates.map(g => h("div", { class: "card gate" },
    h("div", { class: "day" }, typeof g.day === "number" ? `Day ${g.day}` : g.day), h("div", { class: "ttl" }, g.title), statusChip(g.status),
    g.metric ? h("div", { class: "met" }, g.metric) : null,
    g.status === "fail" && g.detail ? h("div", { class: "det" }, g.detail) : (g.detail && g.status !== "fail" ? h("div", { class: "met muted" }, g.detail) : null),
    (g.status === "pending" || g.status === "running") && g.hint ? h("div", { class: "hint" }, g.hint) : null))));
  const s = d.samples_summary || {}, a = d.h1a_prior || [], b = d.h1b_cue || [], p = d.precision_at_k || [];
  const js = p.find(r => r.method === "js");
  const tiles = [
    tile("클립", F.int(s.n_clips), s.clips_by_location ? Object.keys(s.clips_by_location).length + "개 도시" : null),
    tile("샘플", F.int(s.n_samples), s.n_by_type ? Object.entries(s.n_by_type).map(([k, v]) => `${tname(k)} ${F.int(v)}`).join(" · ") : null),
    ...a.map(r => tile(`사전확률 ΔNLL · ${tname(r.agent_type)}`, F.s3(r.diff), `95% CI ${F.s3(r.ci_lo)} ~ ${F.s3(r.ci_hi)}`)),
    ...b.map(r => tile(`단서 ΔNLL · ${tname(r.agent_type)}`, F.s3(r.diff), `ECE ${F.f3(r.ece)}`)),
    ...(((d.h5_confirm || {}).verdict || {}).types
      ? Object.entries(d.h5_confirm.verdict.types).map(([t, v]) => tile(`H5 확인 (eval2) · ${tname(t)}`, F.pct0(v.rates.h5_pass), `사전 등록 · seed 통과 비율 · 비대칭 ${F.pct0(v.rates.asym_pass)}`, statusChip(v.h5_confirmed ? "pass" : "fail")))
      : (d.loco_summary || []).map(r => tile(`H5 통과 비율 · ${tname(r.agent_type)}`, F.pct0(r.h5_pass_rate), `seed ${r.n_seeds}회 · 기준 ≥ 80% (탐색)`, statusChip(r.h5_pass_rate >= 0.8 ? "pass" : "fail")))),
    ...(d.review ? [tile("블라인드 검토", `${F.int(d.review.n_done)}/${F.int(d.review.n_total)}`, d.review.complete ? "완료" : `보류 중 · 잠김 ${F.int(d.review.n_locked)}`, statusChip(d.review.complete ? "pass" : "partial"))] : []),
    ...(d.eval2 && d.eval2.verdict ? [tile("eval2 · P1 / P2 / P3", ["P1_pass", "P2_pass", "P3_noninferior"].map(k => d.eval2.verdict[k] ? "✓" : "✕").join(" "), "사전 등록 확인 평가 (한 번 실행)")] : []),
  ];
  out.push(h("div", { class: "grid tiles" }, tiles));
  const files = Object.entries(d.files || {}).sort((x, y) => y[1] - x[1]);
  const fails = Object.entries(d.failures || {}).filter(([, n]) => n > 0);
  out.push(h("div", { class: "grid" },
    card("산출물 갱신 시각", `data/runs/${d.name}/`, tableEl([{ label: "파일", key: 0 }, { label: "갱신", key: 1, fmt: v => new Date(v * 1000).toLocaleString("ko-KR") }], files)),
    fails.length ? card("실패 기록", "failures_*.jsonl 행 수 (클립 단위 실패)", tableEl([{ label: "파일", key: 0 }, { label: "건수", key: 1, num: true, fmt: F.int }], fails))
      : card("실패 기록", "클립 단위 실패 없음", null)));
  return out;
}

// ── 데이터 ──
function vData(d) {
  const out = [], s = d.samples_summary;
  if (d.fetch) {
    const f = d.fetch, el = f.started ? (Date.now() / 1000 - f.started) : null;
    const eta = el && f.n_done ? (f.n_target - f.n_done) * el / f.n_done : null;
    out.push(h("div", { class: "grid" }, card("다운로드 진행", `모드 ${f.mode} · 오류 ${f.n_error}건`, h("div", {},
      meter(f.n_done, f.n_target, "클립"),
      h("div", { class: "muted" }, el ? `경과 ${(el / 60).toFixed(0)}분` + (eta ? ` · 남은 시간 약 ${(eta / 60).toFixed(0)}분` : "") : "")), null, { wide: true })));
  }
  if (!s) { out.push(h("div", { class: "grid" }, emptyCard("샘플·라벨", "python scripts/02_build_samples.py", true))); return out; }
  out.push(h("div", { class: "grid tiles" },
    tile("클립", F.int(s.n_clips), `최소 ${F.int(s.n_clips_min)}`),
    tile("샘플", F.int(s.n_samples)),
    tile("track 연속률 (중앙값)", F.f3(s.track_continuity_median), "게이트 ≥ 0.80"),
    tile("모호 라벨 비율", F.pct(s.ambiguous_rate), "게이트 ≤ 15%"),
    tile("제외 샘플", F.int((s.skip_valid || 0) + (s.skip_jump || 0) + (s.skip_parked || 0) + (s.skip_static || 0)),
      `관측 부족 ${F.int(s.skip_valid)} · 점프 ${F.int(s.skip_jump)} · 주차 ${F.int(s.skip_parked)} · 정지 ${F.int(s.skip_static)}`),
    tile("holdout 샘플", F.int(s.holdout_samples), "validation 과 같은 주행 · 학습 제외")));
  const grid = h("div", { class: "grid" });
  const ld = d.label_dist || [];
  for (const at of ["vehicle", "pedestrian"]) {
    const rows = ld.filter(r => r.agent_type === at).map(r => {
      const [lo, hi] = String(r.expected).split("-").map(Number);
      return { label: r.label, value: r.frac, band: [lo, hi],
        tip: [{ value: F.pct(r.frac), label: "비율" }, { value: F.int(r.n), label: "샘플" }, { value: `${F.pct0(lo)} ~ ${F.pct0(hi)}`, label: "기대 범위" },
          { value: r.in_range ? "범위 안" : "범위 밖", label: r.too_rare ? "희소 (병합 검토)" : "" }] };
    });
    if (rows.length) grid.append(card(`라벨 분포 · ${tname(at)}`, "막대 = 실제 비율, 띠 = 설계서 5.4 기대 범위", barH({ rows, fmt: F.pct, valueName: "비율" }),
      { cols: [{ label: "클래스", key: "label" }, { label: "샘플", key: "n", num: true, fmt: F.int }, { label: "비율", key: "frac", num: true, fmt: F.pct },
        { label: "기대", key: "expected" }, { label: "범위 안", key: "in_range", fmt: v => v ? "예" : "아니오" }, { label: "희소", key: "too_rare", fmt: v => v ? "예" : "" }], rows: ld.filter(r => r.agent_type === at) }));
  }
  const loc = Object.entries(s.clips_by_location || {}).sort((a, b) => b[1] - a[1]);
  grid.append(card("도시별 클립", "ODD 실험은 상위 2개 도시가 각각 충분해야 함", barH({ rows: loc.map(([k, v]) => ({ label: cname(k), value: v })), fmt: F.int, valueName: "클립" }),
    { cols: [{ label: "location", key: 0 }, { label: "클립", key: 1, num: true, fmt: F.int }], rows: loc }));
  grid.append(card("fold 크기", "로그 단위 GroupKFold — 크기가 비슷해야 함", barH({ rows: (s.fold_sizes || []).map((v, i) => ({ label: `fold ${i}`, value: v })), fmt: F.int, valueName: "샘플" }),
    { cols: [{ label: "fold", key: 0 }, { label: "샘플", key: 1, num: true, fmt: F.int }], rows: (s.fold_sizes || []).map((v, i) => [i, v]) }));
  if (d.spot) {
    const done = d.spot.reduce((a, r) => a + r.done, 0), tot = d.spot.reduce((a, r) => a + r.n, 0);
    const hum = d.spot.reduce((a, r) => a + (r.human || 0), 0);
    grid.append(card("라벨 스팟 체크", `spotcheck.csv 의 correct (y/n). 클래스별 17/20(85%) 이상 · 사람 검토 ${hum}장, 나머지는 초안 판정`, h("div", {}, meter(done, tot, "판정 완료"),
      tableEl([{ label: "유형", key: "agent_type", fmt: tname }, { label: "클래스", key: "label" }, { label: "판정", get: r => `${r.done}/${r.n}`, num: true },
        { label: "정답", key: "correct", num: true, fmt: F.int }, { label: "정답률", key: "rate", num: true, fmt: F.pct0 },
        { label: "판정", get: r => r.done < r.n ? statusChip("pending") : statusChip((r.rate || 0) >= 0.85 ? "pass" : "fail") }], d.spot))));
  } else grid.append(emptyCard("라벨 스팟 체크", "python scripts/03_spotcheck_labels.py"));
  out.push(grid);
  return out;
}

// ── 모델 ──
function vModels(d) {
  const a = d.h1a_prior || [], b = d.h1b_cue || [];
  if (!a.length && !b.length) return [h("div", { class: "grid" }, emptyCard("사전확률·단서 모델", "python scripts/04_prior.py → 05_cue.py", true))];
  const grid = h("div", { class: "grid" });
  const types = [...new Set([...a, ...b].map(r => r.agent_type))];
  const byT = (arr, t, k) => (arr.find(r => r.agent_type === t) || {})[k];
  const series = [{ name: "marginal (기준)", color: "var(--series-1)", values: types.map(t => byT(a, t, "nll_marginal") ?? byT(b, t, "nll_marginal")) }];
  if (a.length) series.push({ name: "사전확률 (맥락)", color: "var(--series-2)", values: types.map(t => byT(a, t, "nll_prior")) });
  if (b.length) series.push({ name: "단서 (동작)", color: "var(--series-3)", values: types.map(t => byT(b, t, "nll_cue")) });
  grid.append(card("out-of-fold NLL", "nats/샘플, 낮을수록 좋음 — 두 모델 모두 marginal 보다 낮아야 H1 통과",
    groupedBarH({ cats: types.map(tname), series, fmt: F.f3 }),
    { cols: [{ label: "유형", key: "t", fmt: tname }, ...series.map((sr, i) => ({ label: sr.name, key: "v" + i, num: true, fmt: F.f3 }))],
      rows: types.map((t, ti) => Object.fromEntries([["t", t], ...series.map((sr, i) => ["v" + i, sr.values[ti]])])) }));
  const dw = [...a.map(r => ({ ...r, m: "사전확률" })), ...b.map(r => ({ ...r, m: "단서" }))];
  grid.append(card("ΔNLL = 모델 − marginal (로그 부트스트랩 95% CI)", "구간 전체가 0 왼쪽에 있어야 통과",
    dotWhisker({ rows: dw.map(r => ({ label: `${tname(r.agent_type)} · ${r.m}`, value: r.diff, lo: r.ci_lo, hi: r.ci_hi, color: r.m === "사전확률" ? "var(--series-2)" : "var(--series-3)" })),
      refs: [{ v: 0, label: "marginal 과 같음 0" }], fmt: F.s3, valueName: "ΔNLL", ciName: "95% CI" }),
    { cols: [{ label: "유형", key: "agent_type", fmt: tname }, { label: "모델", key: "m" }, { label: "ΔNLL", key: "diff", num: true, fmt: F.s3 },
      { label: "CI 하한", key: "ci_lo", num: true, fmt: F.s3 }, { label: "CI 상한", key: "ci_hi", num: true, fmt: F.s3 }, { label: "통과", key: "pass", fmt: v => v ? "예" : "아니오" },
      { label: "validation NLL", get: r => F.f3(r.nll_prior_holdout ?? r.nll_cue_holdout), num: true }, { label: "validation marginal", key: "nll_marginal_holdout", num: true, fmt: F.f3 }, { label: "validation ECE", key: "ece_holdout", num: true, fmt: F.f3 }], rows: dw }));
  grid.append(card("보정 오차 ECE (top-label, 15구간)", "단서 모델은 0.05 이하여야 함",
    barH({ rows: dw.map(r => ({ label: `${tname(r.agent_type)} · ${r.m}`, value: r.ece, color: r.m === "사전확률" ? "var(--series-2)" : "var(--series-3)" })),
      refs: [{ v: 0.05, label: "기준 0.05" }], fmt: F.f3, valueName: "ECE" }),
    { cols: [{ label: "유형", key: "agent_type", fmt: tname }, { label: "모델", key: "m" }, { label: "ECE", key: "ece", num: true, fmt: F.f3 }], rows: dw }));
  const ps = d.prior_summary || {};
  const bo = Object.entries(ps).map(([t, v]) => ({ label: tname(t), parts: Object.fromEntries(Object.entries(v.backoff || {}).map(([k, x]) => ["L" + k, x])) }));
  if (bo.length) {
    const names = [...new Set(bo.flatMap(r => Object.keys(r.parts)))].sort();
    grid.append(card("사전확률 백오프 수준", "L0 = 가장 구체적 맥락 키, 숫자가 클수록 상위(덜 구체적) 수준으로 내려감",
      segBars({ rows: bo, names, colors: names.map((_, i) => ORD[Math.min(i, ORD.length - 1)]) }),
      { cols: [{ label: "유형", key: "label" }, ...names.map(n => ({ label: n, get: r => F.pct(r.parts[n]), num: true }))], rows: bo }));
  }
  const folds = [];
  for (const [t, v] of Object.entries(ps)) for (const f of v.folds || []) folds.push({ t, ...f });
  for (const [t, v] of Object.entries(d.cue_summary || {})) for (const f of v.folds || []) {
    const row = folds.find(x => x.t === t && x.fold === f.fold); if (row) Object.assign(row, { C: f.C, T_cue: f.T_cue }); else folds.push({ t, ...f });
  }
  if (folds.length) grid.append(card("fold별 선택값", "β·n_min (사전확률), C (단서), 온도 T — |log T| > 0.3 이면 재점검", tableEl([
    { label: "유형", key: "t", fmt: tname }, { label: "fold", key: "fold", num: true }, { label: "적합", key: "n_fit", num: true, fmt: F.int },
    { label: "보정", key: "n_cal", num: true, fmt: F.int }, { label: "β", key: "beta", num: true }, { label: "n_min", key: "n_min", num: true },
    { label: "T prior", key: "T_prior", num: true, fmt: F.f3 }, { label: "C", key: "C", num: true }, { label: "T cue", key: "T_cue", num: true, fmt: F.f3 }], folds)));
  const ab = d.prior_ablation || [];
  for (const t of [...new Set(ab.map(r => r.agent_type))]) {
    const rows = ab.filter(r => r.agent_type === t).sort((x, y) => y.delta_vs_full - x.delta_vs_full);
    grid.append(card(`맥락 특징 제거 실험 · ${tname(t)}`, "특징을 뺐을 때 NLL 증가량 — 클수록 중요한 특징, 음수면 빼는 편이 나음",
      barH({ rows: rows.map(r => ({ label: r.dropped, value: r.delta_vs_full })), fmt: F.s3, valueName: "ΔNLL" }),
      { cols: [{ label: "제거한 특징", key: "dropped" }, { label: "NLL", key: "nll", num: true, fmt: F.f3 }, { label: "Δ", key: "delta_vs_full", num: true, fmt: F.s3 }], rows }));
  }
  if ((d.images || []).length) grid.append(card("신뢰도 그림 (reliability diagram)", "대각선에 가까울수록 보정이 잘 됨",
    h("div", { class: "imgs" }, d.images.map(n => h("figure", {}, h("img", { src: imgSrc(n), alt: n, loading: "lazy" }), h("figcaption", {}, n)))), null, { wide: true }));
  return [grid];
}

// ── 점수 ──
function vScore(d) {
  const sc = d.score_summary, q = d.quadrants;
  if (!sc) return [h("div", { class: "grid" }, emptyCard("점수·랭킹", "python scripts/06_score.py", true))];
  const out = [h("div", { class: "grid tiles" },
    tile("랭킹 클립", F.int(sc.n_clips), `상위 ${F.pct0(sc.top_frac)} = ${sc.k_top}개`),
    tile("상위 클립 최소 JS", F.f3(sc.threshold), "원값, nats (최대 ln 2 ≈ 0.693)"),
    tile("Spearman (JS, 단서 NLL)", F.f2(sc.spearman_js_cue_nll), "높으면 JS 가 새 정보를 주지 않음"),
    ...Object.entries(sc.jaccard || {}).map(([m, v]) => tile(`상위 집합 중복 · ${METHOD[m] || m}`, F.f2(v), "Jaccard")))];
  const grid = h("div", { class: "grid" });
  if (q) {
    const rows = q.map(r => ({ label: tname(r.agent_type), parts: Object.fromEntries(QUAD.map(k => [k, r[k]])) }));
    grid.append(card("사분면 구성 (샘플)", "실제 행동 기준: prior·cue 가 각각 맞았는지", segBars({ rows, names: QUAD, labels: QUAD_KO, colors: CAT4 }),
      { cols: [{ label: "유형", key: "label" }, ...QUAD.map((k, i) => ({ label: QUAD_KO[i], get: r => F.pct(r.parts[k]), num: true }))], rows }));
  }
  if (sc.top_quadrants) {
    const parts = sc.top_quadrants;
    grid.append(card(`상위 ${sc.k_top}개 클립의 최대 점수 샘플 사분면`, "어떤 종류의 충돌이 랭킹 상위를 채우는가",
      segBars({ rows: [{ label: "", parts }], names: QUAD, labels: QUAD_KO, colors: CAT4, showRaw: true, fmtPart: v => F.int(v) }),
      { cols: [{ label: "사분면", key: 0 }, { label: "클립", key: 1, num: true, fmt: F.int }], rows: QUAD.map((k, i) => [QUAD_KO[i], parts[k] || 0]) }));
  }
  const hs = sc.js_hist;
  if (hs) grid.append(card("클립 최대 JS 분포 (원값)", "클립 안 샘플 JS 의 최댓값 (nats, 최대 ln 2)", histogram({ edges: hs.edges, counts: hs.counts, ref: { v: sc.threshold, label: `상위 ${F.pct0(sc.top_frac)} 경계 ${F.f3(sc.threshold)}` } }),
    { cols: [{ label: "구간", get: r => `${F.f3(r[0])} ~ ${F.f3(r[1])}` }, { label: "클립", key: 2, num: true, fmt: F.int }],
      rows: hs.counts.map((c, i) => [hs.edges[i], hs.edges[i + 1], c]) }));
  if (sc.top_types) {
    const rows = [["유형", sc.top_types, tname], ["도시", sc.top_cities || {}, cname]];
    grid.append(card(`상위 ${sc.k_top}개 클립 구성`, "클립 순위 = 유형 안 JS 백분위의 클립별 최댓값 (score.rank_by: js_pct)",
      tableEl([{ label: "구분", key: 0 }, { label: "값", get: r => Object.entries(r[1]).map(([k, v]) => `${r[2](k)} ${F.int(v)}`).join(" · ") }], rows)));
  }
  const tb = d.top_bev;
  if (tb) {
    const vc = tb.verdict_counts, VK = { ok: "ok · 진짜 행동", annot_error: "주석 오류", track_error: "추적 오류", unsure: "모르겠음" };
    grid.append(card("Day 4 게이트 · 상위 20개 BEV 사람 판정", `top_bev.csv · 판정 ${tb.n_done}/${tb.n}`,
      h("div", {}, segBars({ rows: [{ label: "", parts: vc }], names: Object.keys(VK), labels: Object.values(VK), colors: [ORD[0], ORD[5], ORD[4], ORD[2]], showRaw: true, fmtPart: v => F.int(v) }),
        tb.notes.length ? tableEl([{ label: "#", key: "rank", num: true }, { label: "유형", key: "agent_type", fmt: tname }, { label: "사분면", key: "quadrant", fmt: v => QUAD_KO[QUAD.indexOf(v)] || v },
          { label: "판정", key: "verdict" }, { label: "메모", key: "note" }], tb.notes) : null),
      { cols: [{ label: "유형", key: 0, fmt: tname }, ...Object.keys(VK).map(k => ({ label: VK[k], get: r => F.int(r[1][k]), num: true }))], rows: Object.entries(tb.by_type || {}) }));
  }
  if (d.top_clips_hidden) grid.append(card("상위 클립 목록 (숨김)", "블라인드 검토가 끝나지 않아 클립별 순위를 보여 주지 않습니다",
    h("div", { class: "empty" }, `검토 ${d.review ? d.review.n_done : 0}/${d.review ? d.review.n_total : 0} · 검토를 마치면 자동으로 나타납니다 (검토자 편향 방지).`)));
  const tc = d.top_clips || [];
  if (tc.length) grid.append(card("상위 클립", "06_score.py --top 결과. 주석·추적 오류로만 채워지지 않았는지 BEV 로 확인", tableEl([
    { label: "#", get: r => tc.indexOf(r) + 1, num: true }, { label: "clip", key: "clip_token" }, { label: "location", key: "location" },
    { label: "S_clip", key: "s_js", num: true, fmt: F.f3 }, { label: "사분면", key: "arg_quadrant", fmt: v => QUAD_KO[QUAD.indexOf(v)] || v },
    { label: "유형", key: "arg_agent_type", fmt: tname }, { label: "단서 NLL", key: "s_cue_nll", num: true, fmt: F.f2 }, { label: "샘플", key: "arg_sample_id" }], tc), null, { wide: true }));
  out.push(grid);
  return out;
}

// ── 검토·평가 ──
function vEval(d) {
  const out = [], grid = h("div", { class: "grid" }), rv = d.review, p = d.precision_at_k, ev = d.eval_summary;
  if (rv) {
    const vc = rv.verdict_counts || {};
    grid.append(card("블라인드 검토 진행", "review.csv — verdict 0 평범 / 1 다소 특이 / 2 명백한 엣지 케이스", h("div", {},
      meter(rv.n_done, rv.n_total, "검토 완료"),
      rv.n_done ? segBars({ rows: [{ label: "", parts: { "0": vc["0"] || 0, "1": vc["1"] || 0, "2": vc["2"] || 0 } }], names: ["0", "1", "2"], labels: ["0 평범", "1 다소 특이", "2 엣지 케이스"],
        colors: [ORD[0], ORD[2], ORD[5]], showRaw: true, fmtPart: v => F.int(v) }) : null),
      { cols: [{ label: "범주", key: 0 }, { label: "건수", key: 1, num: true, fmt: F.int }], rows: Object.entries(rv.category_counts || {}) }));
  } else grid.append(emptyCard("블라인드 검토 진행", "python scripts/07_render_review.py"));
  if (rv && !rv.complete) out.push(h("p", { class: "hintline" }, h("b", {}, "검토 보류 중: "),
    `판정 ${rv.n_done}/${rv.n_total}, 그중 ${rv.n_locked}개는 중간 분석 스냅샷으로 잠김. 아래 수치는 중간 결과이며 H2·H3 확정 판정이 아닙니다. 재개: `,
    h("code", {}, "python scripts/07b_review_ui.py"), " → ", h("code", {}, "python scripts/08_eval.py --run main")));
  for (const sn of (rv && rv.interim) || []) {
    const t = sn.table || [], sm = sn.summary || {}, strata = [...new Set(t.map(r => r.stratum))];
    for (const st of strata) {
      const rows = t.filter(r => r.stratum === st);
      grid.append(card(`중간 분석 ${sn.tag} · ${tname(st)} (verdict 2 비율)`, `방법별 상위 ${sm.k}개 중 판정된 클립만 · 점 = 비율, 선 = Wilson 90% · 확정 아님`,
        dotWhisker({ rows: rows.map(r => ({ label: `${METHOD[r.method] || r.method} (n=${r.n_reviewed})`, value: r.p_strict, lo: r.wilson_lo, hi: r.wilson_hi,
          color: r.method === "js" ? "var(--series-2)" : "var(--series-1)",
          tip: [{ value: F.pct(r.p_strict), label: "verdict 2" }, { value: F.pct(r.p_lenient), label: "verdict ≥1" }, { value: F.int(r.n_reviewed), label: "판정 수" },
            ...(r.method !== "js" ? [{ value: F.s2(r.js_minus_m_strict), label: "JS − 방법" }, { value: `${F.s2(r.js_minus_m_strict_lo)} ~ ${F.s2(r.js_minus_m_strict_hi)}`, label: "차이 90%" }] : [])] })),
          domain: [0, 1], fmt: F.pct0, zero: false }),
        { cols: [{ label: "방법", key: "method", fmt: v => METHOD[v] || v }, { label: "판정", key: "n_reviewed", num: true }, { label: "verdict 2", key: "p_strict", num: true, fmt: F.pct },
          { label: "≥1", key: "p_lenient", num: true, fmt: F.pct }, { label: "오류", key: "annot_error_rate", num: true, fmt: F.pct },
          { label: "JS−방법", key: "js_minus_m_strict", num: true, fmt: F.s2 }, { label: "90% 하한", key: "js_minus_m_strict_lo", num: true, fmt: F.s2 }, { label: "상한", key: "js_minus_m_strict_hi", num: true, fmt: F.s2 }], rows }));
    }
    const pe = sm.pooled_equal_weight;
    if (pe) out.push(h("div", { class: "grid tiles" },
      tile(`중간 ${sn.tag} · JS − 무작위`, F.s2(pe.js_minus_random_strict), "두 유형 평균 · 기준 ≥ +0.20", statusChip("partial")),
      tile(`중간 ${sn.tag} · JS − 단서 NLL`, F.s2(pe.js_minus_cue_nll_strict), "두 유형 평균 · 기준 ≥ +0.10", statusChip("partial")),
      ...Object.entries(sm.strata || {}).map(([st, v]) => tile(`중간 H3 · ${tname(st)}`, `${F.int(Math.round((v.H3_reviewed_only.agreement || 0) * v.H3_reviewed_only.n))}/${F.int(v.H3_reviewed_only.n)}`, "사분면 태그 ↔ 범주 일치"))));
  }
  if (p && p.length) {
    const rnd = (p.find(r => r.method === "random_0") || {}).p_at_k_strict, cue = (p.find(r => r.method === "cue_nll") || {}).p_at_k_strict;
    const refs = [];
    if (isNum(rnd)) refs.push({ v: Math.min(1, rnd + 0.2), label: `H2 기준 무작위+0.20 = ${F.pct0(Math.min(1, rnd + 0.2))}` });
    if (isNum(cue)) refs.push({ v: Math.min(1, cue + 0.1), label: `H2 기준 단서 NLL+0.10 = ${F.pct0(Math.min(1, cue + 0.1))}` });
    grid.append(card(`precision@${p[0].k} (엄격: verdict = 2)`, "점 = 정밀도, 선 = Wilson 90% CI. JS 점이 두 기준선 오른쪽이면 H2 통과",
      dotWhisker({ rows: p.map(r => ({ label: METHOD[r.method] || r.method, value: r.p_at_k_strict, lo: r.wilson_lo, hi: r.wilson_hi,
        color: r.method === "js" ? "var(--series-2)" : "var(--series-1)",
        tip: [{ value: F.pct(r.p_at_k_strict), label: "엄격" }, { value: F.pct(r.p_at_k_lenient), label: "관대 (≥1)" }, { value: `${F.pct0(r.wilson_lo)} ~ ${F.pct0(r.wilson_hi)}`, label: "Wilson 90%" },
          ...(r.method !== "js" ? [{ value: F.s2(r.js_minus_m), label: `JS − ${METHOD[r.method] || r.method}` }, { value: `${F.s2(r.js_minus_m_lo)} ~ ${F.s2(r.js_minus_m_hi)}`, label: "차이 부트스트랩 90%" }] : [])] })),
        refs, domain: [0, 1], fmt: F.pct0, zero: false }),
      { cols: [{ label: "방법", key: "method", fmt: v => METHOD[v] || v }, { label: "k", key: "k", num: true }, { label: "엄격", key: "p_at_k_strict", num: true, fmt: F.pct },
        { label: "Wilson 하한", key: "wilson_lo", num: true, fmt: F.pct }, { label: "상한", key: "wilson_hi", num: true, fmt: F.pct }, { label: "관대", key: "p_at_k_lenient", num: true, fmt: F.pct },
        { label: "JS − 방법", key: "js_minus_m", num: true, fmt: F.s2 }, { label: "90% 하한", key: "js_minus_m_lo", num: true, fmt: F.s2 }, { label: "상한", key: "js_minus_m_hi", num: true, fmt: F.s2 }], rows: p }));
  } else grid.append(emptyCard("precision@k", "review.csv 작성 후 python scripts/08_eval.py"));
  if (ev) {
    const h2 = ev.H2 || {}, h3 = ev.H3 || {};
    out.push(h("div", { class: "grid tiles" },
      tile("H2 · JS − 무작위", F.s2(h2.js_minus_random), "기준 ≥ +0.20", statusChip(h2.js_minus_random >= 0.2 ? "pass" : "fail")),
      tile("H2 · JS − 단서 NLL", F.s2(h2.js_minus_cue_nll), "기준 ≥ +0.10", statusChip(h2.js_minus_cue_nll >= 0.1 ? "pass" : "fail")),
      tile("H3 · 사분면 태그 일치율", F.pct0(h3.agreement), `n = ${F.int(h3.n)} · 기준 ≥ 50%`, statusChip(!isNum(h3.agreement) ? "pending" : h3.agreement >= 0.5 ? "pass" : "fail"))));
    const er = Object.entries(ev.annotation_error_rate || {});
    if (er.length) grid.append(card("상위 k 중 주석·추적 오류 비율", "거짓 양성의 원인. JS 가 오류를 끌어올리면 필터가 필요",
      barH({ rows: er.map(([m, v]) => ({ label: METHOD[m] || m, value: v, color: m === "js" ? "var(--series-2)" : "var(--series-1)" })), fmt: F.pct0, domain: [0, 1], valueName: "오류 비율" }),
      { cols: [{ label: "방법", key: 0, fmt: v => METHOD[v] || v }, { label: "비율", key: 1, num: true, fmt: F.pct }], rows: er }));
  }
  const kw = (d.keyword_lift || []).filter(r => r.ref === "bottom50" && !String(r.group).includes("|"));
  if (kw.length) grid.append(card("reasoning 키워드 적중률 (약한 신호)", "상위 5% vs 하위 50% — 데이터 자체가 롱테일로 큐레이션되어 기저율이 높을 수 있음",
    groupedBarH({ cats: kw.map(r => r.group), series: [{ name: "상위 5%", color: "var(--series-2)", values: kw.map(r => r.rate_top) }, { name: "하위 50%", color: "var(--series-1)", values: kw.map(r => r.rate_ref) }], fmt: F.pct0 }),
    { cols: [{ label: "키워드 군", key: "group" }, { label: "기준", key: "ref" }, { label: "상위", key: "rate_top", num: true, fmt: F.pct }, { label: "기준", key: "rate_ref", num: true, fmt: F.pct },
      { label: "lift", key: "lift", num: true, fmt: F.f2 }, { label: "Fisher p", key: "fisher_p", num: true, fmt: F.f3 }], rows: d.keyword_lift }));
  else grid.append(emptyCard("reasoning 키워드", "python scripts/08_eval.py --keywords-only"));
  const st = d.scenario_type_js || [];
  if (st.length) grid.append(card("시나리오 유형별 S_clip", "metadata 의 scenario_type 기준", tableEl([{ label: "유형", key: "scenario_type" }, { label: "클립", key: "count", num: true, fmt: F.int },
    { label: "평균", key: "mean", num: true, fmt: F.f3 }, { label: "중앙값", key: "median", num: true, fmt: F.f3 }], st)));
  out.push(grid);
  return out;
}

// ── ODD ──
function vOdd(d) {
  const o = d.odd;
  if (!o || !o.length) return [h("div", { class: "grid" }, emptyCard("ODD 미니 실험", "python scripts/09_odd.py", true))];
  const locs = [...new Set(o.flatMap(r => [String(r.src), String(r.dst)]))];
  let pre = locs.length > 1 ? locs.reduce((a, b) => { let i = 0; while (i < a.length && a[i] === b[i]) i++; return a.slice(0, i); }) : "";
  const short = x => String(x).slice(pre.length) || String(x);
  const cats = o.map(r => `${tname(r.agent_type)} ${CITY[r.src] ? cname(r.src) : short(r.src)}→${CITY[r.dst] ? cname(r.dst) : short(r.dst)}`);
  const grid = h("div", { class: "grid" });
  grid.append(card("도시 이동 시 NLL 증가 (Δ = 적용 도시 − 적합 도시)", "H4: 사전확률 Δ 는 크고 단서 Δ 는 0 근처",
    groupedBarH({ cats, series: [{ name: "Δ 사전확률", color: "var(--series-2)", values: o.map(r => r.d_prior) }, { name: "Δ 단서", color: "var(--series-3)", values: o.map(r => r.d_cue) }], fmt: F.s3 }),
    { cols: [{ label: "방향", get: r => cats[o.indexOf(r)] }, { label: "Δ prior", key: "d_prior", num: true, fmt: F.s3 }, { label: "Δ cue", key: "d_cue", num: true, fmt: F.s3 },
      { label: "cue (분포 보정)", key: "nll_cue_B_shiftcorr", num: true, fmt: F.f3 }, { label: "prior oracle", key: "nll_prior_B_oracle", num: true, fmt: F.f3 }], rows: o }));
  grid.append(card("Δprior − Δcue (로그 부트스트랩 95% CI)", "구간이 0 오른쪽이고 |Δcue| ≤ 0.02 이면 H4 통과",
    dotWhisker({ rows: o.map((r, i) => ({ label: cats[i], value: r.d_prior_minus_d_cue, lo: r.ci_lo, hi: r.ci_hi,
      tip: [{ value: F.s3(r.d_prior_minus_d_cue), label: "Δp − Δc" }, { value: `${F.s3(r.ci_lo)} ~ ${F.s3(r.ci_hi)}`, label: "95% CI" }, { value: F.s3(r.d_cue), label: "Δ cue" }, { value: r.h4_pass ? "통과" : "불통과", label: "H4" }] })),
      refs: [{ v: 0, label: "차이 없음 0" }], fmt: F.s3 }),
    { cols: [{ label: "방향", get: r => cats[o.indexOf(r)] }, { label: "Δp−Δc", key: "d_prior_minus_d_cue", num: true, fmt: F.s3 }, { label: "하한", key: "ci_lo", num: true, fmt: F.s3 },
      { label: "상한", key: "ci_hi", num: true, fmt: F.s3 }, { label: "H4", get: r => statusChip(r.h4_pass ? "pass" : "fail") }], rows: o }));
  const cs = d.odd_cell_shift || [];
  if (cs.length) {
    const keyCols = Object.keys(cs[0]).filter(k => !["agent_type", "n_A", "n_B", "js"].includes(k) && !/^p[AB]_/.test(k));
    grid.append(card("도시 간 행동 분포 차이가 큰 맥락 셀 (L3)", "어느 맥락에서 관습이 다른가 — 양쪽 n ≥ min_cell_n", tableEl([
      { label: "유형", key: "agent_type", fmt: tname }, { label: "맥락", get: r => keyCols.map(k => r[k]).filter(v => v != null && v !== "").join(" · ") },
      { label: "n A", key: "n_A", num: true, fmt: F.int }, { label: "n B", key: "n_B", num: true, fmt: F.int }, { label: "JS", key: "js", num: true, fmt: F.f3 }], cs), null, { wide: true }));
  }
  return [grid];
}

// ── 실행 비교 ──
function metricsOf(d) {
  const m = [];
  const add = (key, label, v, better, fmt) => { if (isNum(v)) m.push({ key, label, v, better, fmt }); };
  const s = d.samples_summary || {};
  add("n_clips", "클립 수", s.n_clips, null, F.int);
  add("n_samples", "샘플 수", s.n_samples, null, F.int);
  add("tc", "track 연속률", s.track_continuity_median, "high", F.f3);
  add("amb", "모호 라벨 비율", s.ambiguous_rate, "low", F.pct);
  for (const r of d.h1a_prior || []) { add(`nllm_${r.agent_type}`, `NLL marginal · ${tname(r.agent_type)}`, r.nll_marginal, null, F.f3); add(`nllp_${r.agent_type}`, `NLL 사전확률 · ${tname(r.agent_type)}`, r.nll_prior, "low", F.f3); add(`dp_${r.agent_type}`, `ΔNLL 사전확률 · ${tname(r.agent_type)}`, r.diff, "low", F.s3); }
  for (const r of d.h1b_cue || []) { add(`nllc_${r.agent_type}`, `NLL 단서 · ${tname(r.agent_type)}`, r.nll_cue, "low", F.f3); add(`dc_${r.agent_type}`, `ΔNLL 단서 · ${tname(r.agent_type)}`, r.diff, "low", F.s3); add(`ece_${r.agent_type}`, `ECE 단서 · ${tname(r.agent_type)}`, r.ece, "low", F.f3); }
  const sc = d.score_summary || {};
  add("sp", "Spearman (JS, 단서 NLL)", sc.spearman_js_cue_nll, null, F.f2);
  add("thr", "상위 경계 S_clip", sc.threshold, null, F.f3);
  for (const r of d.precision_at_k || []) add(`p_${r.method}`, `P@k 엄격 · ${METHOD[r.method] || r.method}`, r.p_at_k_strict, r.method === "js" ? "high" : null, F.pct);
  const ev = d.eval_summary || {};
  add("h2r", "H2 · JS − 무작위", (ev.H2 || {}).js_minus_random, "high", F.s2);
  add("h2c", "H2 · JS − 단서 NLL", (ev.H2 || {}).js_minus_cue_nll, "high", F.s2);
  add("h3", "H3 · 태그 일치율", (ev.H3 || {}).agreement, "high", F.pct);
  for (const r of d.loco_summary || []) { add(`h5_${r.agent_type}`, `H5 통과 비율 · ${tname(r.agent_type)}`, r.h5_pass_rate, "high", F.pct); add(`gpb_${r.agent_type}`, `도시 간 G_prior · ${tname(r.agent_type)}`, r.G_prior_between, null, F.f3); add(`gcb_${r.agent_type}`, `도시 간 G_cue · ${tname(r.agent_type)}`, r.G_cue_between, null, F.f3); }
  for (const r of d.odd || []) add(`odd_${r.agent_type}_${r.src}_${r.dst}`, `Δp−Δc · ${tname(r.agent_type)} ${r.src}→${r.dst}`, r.d_prior_minus_d_cue, "high", F.s3);
  return m;
}
function vCompare() {
  const wrap = h("div", {});
  if (!state.compare.size) { state.runs.slice(0, 2).forEach(r => state.compare.add(r.name)); }
  const checks = h("div", { class: "checks" }, h("span", { class: "muted" }, "비교할 실행 (첫 번째가 기준):"), state.runs.map(r => {
    const cb = h("input", { type: "checkbox" }); cb.checked = state.compare.has(r.name);
    cb.addEventListener("change", () => { cb.checked ? state.compare.add(r.name) : state.compare.delete(r.name); render(); });
    return h("label", {}, cb, r.name);
  }));
  wrap.append(checks);
  const body = h("div", {}, h("div", { class: "empty" }, "불러오는 중…"));
  wrap.append(body);
  const names = state.runs.map(r => r.name).filter(n => state.compare.has(n));
  Promise.all(names.map(n => fetchRun(n))).then(ds => {
    if (!ds.length) { body.replaceChildren(h("div", { class: "empty" }, "실행을 하나 이상 고르세요.")); return; }
    const ms = ds.map(metricsOf), keys = [], meta = {};
    ms.forEach(list => list.forEach(x => { if (!meta[x.key]) { keys.push(x.key); meta[x.key] = x; } }));
    const val = (i, k) => (ms[i].find(x => x.key === k) || {}).v;
    const cols = [{ label: "지표", get: r => meta[r].label }];
    names.forEach((n, i) => {
      cols.push({ label: n, num: true, get: r => meta[r].fmt(val(i, r)) });
      if (i > 0) cols.push({ label: `Δ vs ${names[0]}`, num: true, get: r => {
        const a = val(0, r), b = val(i, r); if (!isNum(a) || !isNum(b)) return "—";
        const dlt = b - a, bt = meta[r].better;
        const mag = meta[r].fmt === F.int ? F.int(Math.abs(dlt)) : meta[r].fmt === F.pct ? (Math.abs(dlt) * 100).toFixed(1) + "%p" : Math.abs(dlt).toFixed(3);
        if (!/[1-9]/.test(mag)) return "≈ 0";
        const good = bt ? ((bt === "high") === (dlt > 0)) : null;
        const txt = (dlt > 0 ? "▲ +" : "▼ −") + mag;
        return h("span", { class: good == null ? "" : good ? "delta-good" : "delta-bad" }, txt);
      } });
    });
    const tbl = card("핵심 지표 비교", "▲▼ 색: 좋아짐(초록) / 나빠짐(빨강), 방향 정의가 없는 지표는 무채색", tableEl(cols, keys), null, { wide: true });
    const sel = h("select", { "aria-label": "그래프로 볼 지표" }, keys.map(k => h("option", { value: k }, meta[k].label)));
    const chartHolder = h("div", {});
    const draw = () => { const k = sel.value, f = meta[k].fmt; chartHolder.replaceChildren(barH({ rows: names.map((n, i) => ({ label: n, value: val(i, k) })), fmt: f === F.int ? F.int : f === F.pct ? F.pct : F.f3, valueName: meta[k].label })); };
    sel.addEventListener("change", draw);
    const pref = keys.find(k => k === "p_js") || keys.find(k => k.startsWith("dc_")) || keys[0];
    if (pref) sel.value = pref;
    const chartCard = card("지표 하나를 실행별로", null, h("div", {}, h("label", { class: "ctl" }, "지표 ", sel), chartHolder), null, { wide: true });
    body.replaceChildren(h("div", { class: "grid" }, chartCard, tbl));
    if (keys.length) draw();
  }).catch(e => body.replaceChildren(h("div", { class: "empty" }, "불러오기 실패: " + e.message)));
  return [wrap];
}


// ───────────────────────── 보고서 ─────────────────────────
function esc(t) { return String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;"); }
function mdInline(t) {
  let x = esc(t);
  x = x.replace(/`([^`]+)`/g, (_, c) => `<code>${c}</code>`);
  x = x.replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
  x = x.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, lab, href) => {
    const raw = href.replace(/&amp;/g, "&");
    if (/^[\w.\-]+\.md(#.*)?$/.test(raw)) return `<a href="#" data-report="${esc(raw.split("#")[0])}">${lab}</a>`;
    if (/^https?:\/\//.test(raw)) return `<a href="${esc(raw)}" target="_blank" rel="noopener">${lab}</a>`;
    return `${lab} <span class="muted">(${esc(raw)})</span>`;
  });
  return x;
}
function mdRender(text) {
  const lines = String(text).split("\n"), out = [];
  let i = 0;
  while (i < lines.length) {
    const ln = lines[i];
    if (/^```/.test(ln)) { const buf = []; i++; while (i < lines.length && !/^```/.test(lines[i])) buf.push(lines[i++]); i++; out.push(`<pre>${esc(buf.join("\n"))}</pre>`); continue; }
    const hm = ln.match(/^(#{1,4})\s+(.*)/);
    if (hm) { const lv = Math.min(hm[1].length + 1, 5); out.push(`<h${lv}>${mdInline(hm[2])}</h${lv}>`); i++; continue; }
    if (/^\|/.test(ln)) {
      const rows = []; while (i < lines.length && /^\|/.test(lines[i])) rows.push(lines[i++]);
      const cells = r => r.replace(/^\||\|$/g, "").split("|").map(c => c.trim());
      const body = rows.filter(r => !/^\|\s*:?-{2,}/.test(r));
      out.push("<table class='md'>" + body.map((r, k) => "<tr>" + cells(r).map(c => k === 0 ? `<th>${mdInline(c)}</th>` : `<td>${mdInline(c)}</td>`).join("") + "</tr>").join("") + "</table>");
      continue;
    }
    if (/^\s*([-*]|\d+\.)\s+/.test(ln)) {
      const items = [];
      while (i < lines.length && /^\s*([-*]|\d+\.)\s+/.test(lines[i])) {
        const m = lines[i].match(/^(\s*)([-*]|\d+\.)\s+(.*)/); items.push(`<li style="margin-left:${m[1].length * 9}px">${mdInline(m[3])}</li>`); i++;
      }
      out.push(`<ul class="md">${items.join("")}</ul>`); continue;
    }
    if (/^>\s?/.test(ln)) { out.push(`<blockquote>${mdInline(ln.replace(/^>\s?/, ""))}</blockquote>`); i++; continue; }
    if (!ln.trim()) { i++; continue; }
    const para = []; while (i < lines.length && lines[i].trim() && !/^(#|\||```|>|\s*([-*]|\d+\.)\s)/.test(lines[i])) para.push(lines[i++]);
    if (para.length) out.push(`<p>${mdInline(para.join(" "))}</p>`); else i++;
  }
  return out.join("\n");
}
state.reportSel = state.reportSel || "SUMMARY.md";
async function loadReports() {
  if (EMBED) return EMBED.reports || [];
  if (!state.reports) state.reports = await getJSON("/api/reports");
  return state.reports;
}
function vReports() {
  const wrap = h("div", { class: "reports" }, h("div", { class: "empty" }, "불러오는 중…"));
  loadReports().then(list => {
    if (!list.length) { wrap.replaceChildren(h("div", { class: "empty" }, "reports/ 에 보고서가 없습니다.")); return; }
    if (!list.find(r => r.file === state.reportSel)) state.reportSel = list[0].file;
    const cur = list.find(r => r.file === state.reportSel);
    const nav = h("div", { class: "card rnav" }, h("h3", {}, "보고서"), h("div", { class: "sub" }, "reports/*.md · 새로고침 버튼으로 다시 읽기"),
      ...list.map(r => { const b = h("button", { type: "button", class: r.file === state.reportSel ? "sel" : "" }, h("div", {}, r.title), h("div", { class: "muted" }, `${r.file} · ${new Date(r.updated * 1000).toLocaleString("ko-KR")}`));
        b.addEventListener("click", () => { state.reportSel = r.file; render(); window.scrollTo(0, 0); }); return b; }));
    const body = h("div", { class: "card mdbody" });
    body.innerHTML = mdRender(cur.text);
    body.querySelectorAll("a[data-report]").forEach(a => a.addEventListener("click", e => { e.preventDefault(); state.reportSel = a.dataset.report; render(); window.scrollTo(0, 0); }));
    wrap.replaceChildren(nav, body);
  }).catch(e => wrap.replaceChildren(h("div", { class: "empty" }, "불러오기 실패: " + e.message)));
  return [wrap];
}

// ───────────────────────── 후속 연구 ─────────────────────────
const CITY = { "las vegas": "라스베이거스", "us pa pittsburgh hazelwood": "피츠버그", pooled: "두 도시 합", both: "두 도시 합", LV: "라스베이거스", PIT: "피츠버그" };
const cname = c => CITY[c] || c;
const VAR = {
  base: "기준 플래너 v1", constant_velocity: "등속", random_ctrl: "무작위 대조", sur_cue: "Surprise · 단서", sur_prior: "Surprise · 사전확률",
  sur_js: "Surprise · JS", sur_cue_veh: "Surprise · 단서(차량)", sur_cue_ped: "Surprise · 단서(보행자)",
  v1_base: "v1 기준", v2_base: "v2 기준", v2_wpass_cue: "v2 + Surprise 단서", v2_wpass_prior: "v2 + Surprise 사전확률",
  v2_rand_wpass_cue: "v2 + 무작위 (단서 수)", v2_rand_wpass_prior: "v2 + 무작위 (사전확률 수)", v2_oracle_wpass: "v2 + 오라클 표시", v1_wpass_cue: "v1 + Surprise 단서",
};
const vname = v => VAR[v] || (String(v).startsWith("rand_") ? "무작위 · " + (VAR[String(v).slice(5)] || String(v).slice(5)) : v);
const METRIC = { planning_score: "NPS", min_gap: "최소 간격 (m)", min_ttc: "최소 TTC (초)", tet: "TET (초)", rear_gap: "뒤 간격 (m)", progress: "진행 (m)",
  static_fault: "정적 책임 충돌", agent_fault: "객체 책임 충돌", s_collision: "충돌 점수", s_progress: "진행 점수", s_human: "사람 유사도" };
const mname = m => METRIC[m] || m;
const ci = r => `${F.s3(r.ci_lo)} ~ ${F.s3(r.ci_hi)}`;
const SUBSET = { all: "전체", near_target: "대상 근처 클립", flagged: "표시 있는 클립" };
const sname = v => SUBSET[v] || v;
const sig = r => isNum(r.ci_lo) && isNum(r.ci_hi) && (r.ci_lo > 0 || r.ci_hi < 0);

// ── LOCO · H5 ──
function vLoco(d) {
  const ls = d.loco_summary;
  if (!ls || !ls.length) return [h("div", { class: "grid" }, emptyCard("도시 LOCO (H5)", "python scripts/10c_loco_seeds.py --run main --n-seeds 20", true))];
  const out = [];
  out.push(h("p", { class: "hintline" }, h("b", {}, "H5: "), "다른 도시 모델을 쓸 때 사전확률 항(G_prior)은 흔들리고 단서 항(G_cue)은 거의 유지되는가. ",
    "값은 nats/샘플, seed 20회 평균 [seed 2.5%, 97.5%]. ", h("b", {}, "탐색 결과"), " — 확인 실험은 보류 중."));
  out.push(h("div", { class: "grid tiles" }, ls.flatMap(r => [
    tile(`H5 통과 비율 · ${tname(r.agent_type)}`, F.pct0(r.h5_pass_rate), `seed ${r.n_seeds}회 · 기준 ≥ 80%`, statusChip(r.h5_pass_rate >= 0.8 ? "pass" : "fail")),
    tile(`도시 간 G_prior − 도시 안 · ${tname(r.agent_type)}`, F.f3(r.G_prior_excess), `seed 범위 ${F.f3(r.G_prior_excess_lo)} ~ ${F.f3(r.G_prior_excess_hi)}`),
    tile(`도시 간 G_cue · ${tname(r.agent_type)}`, F.f3(r.G_cue_between), `허용치 0.02 · 범위 ${F.f3(r.G_cue_between_lo)} ~ ${F.f3(r.G_cue_between_hi)}`)])));
  const grid = h("div", { class: "grid" });
  const rows = [];
  for (const r of ls) for (const [k, lab, col] of [["G_prior_between", "G_prior 도시 간", "var(--series-2)"], ["G_prior_within", "G_prior 도시 안", "var(--ord-1)"],
    ["G_cue_between", "G_cue 도시 간", "var(--series-3)"], ["G_cue_within", "G_cue 도시 안", "var(--ord-2)"]])
    rows.push({ label: `${tname(r.agent_type)} · ${lab}`, value: r[k], lo: r[k + "_lo"], hi: r[k + "_hi"], color: col });
  grid.append(card("교체 비용: 도시 간 vs 도시 안 대조", "점 = seed 평균, 선 = seed 2.5~97.5%. 차량은 G_prior 도시 간이 도시 안보다 뚜렷이 크고, 보행자는 G_cue 도 비슷하게 크다",
    dotWhisker({ rows, refs: [{ v: 0, label: "0" }], fmt: F.f3, valueName: "nats/샘플", ciName: "seed 범위" }),
    { cols: [{ label: "항목", key: "label" }, { label: "평균", key: "value", num: true, fmt: F.f3 }, { label: "2.5%", key: "lo", num: true, fmt: F.f3 }, { label: "97.5%", key: "hi", num: true, fmt: F.f3 }], rows }));
  const dir = [];
  for (const r of ls) for (const [to, lab] of [["PIT", "라스베이거스 → 피츠버그"], ["LV", "피츠버그 → 라스베이거스"]])
    dir.push({ t: r.agent_type, lab, gp: r["G_prior_to_" + to], gc: r["G_cue_to_" + to], sl: r["slope_cue_to_" + to] });
  grid.append(card("방향별 교체 비용", "보행자는 피츠버그 → 라스베이거스에서 G_cue 가 G_prior 보다 크고, 반대 방향은 비슷하다",
    groupedBarH({ cats: dir.map(r => `${tname(r.t)} ${r.lab}`), series: [{ name: "G_prior", color: "var(--series-2)", values: dir.map(r => r.gp) }, { name: "G_cue", color: "var(--series-3)", values: dir.map(r => r.gc) }], fmt: F.f3 }),
    { cols: [{ label: "유형", key: "t", fmt: tname }, { label: "방향", key: "lab" }, { label: "G_prior", key: "gp", num: true, fmt: F.f3 }, { label: "G_cue", key: "gc", num: true, fmt: F.f3 }, { label: "λ 배율", key: "sl", num: true, fmt: F.f2 }], rows: dir }));
  const cs = (d.cue_split || []);
  if (cs.length) grid.append(card("탐색: 단서 항 이동을 상수 몫과 단서 의존 몫으로 나누기", "보행자 G_cue 의 대부분은 라벨 비율 성격(상수 몫). 차량은 두 몫이 서로 보정해 나눌 수 없다",
    groupedBarH({ cats: cs.map(r => `${tname(r.agent_type)} ${r.dir}`), series: [
      { name: "G_cue 전체", color: "var(--series-3)", values: cs.map(r => r.G_cue) }, { name: "상수 몫만 교체", color: "var(--series-4)", values: cs.map(r => r.G_cue_const) },
      { name: "단서 의존 몫만 교체", color: "var(--series-1)", values: cs.map(r => r.G_cue_vary) }, { name: "G_prior", color: "var(--series-2)", values: cs.map(r => r.G_prior) }], fmt: F.f3 }),
    { cols: [{ label: "유형", key: "agent_type", fmt: tname }, { label: "방향", key: "dir" }, { label: "G_cue", key: "G_cue", num: true, fmt: F.f3 }, { label: "상수 몫", key: "G_cue_const", num: true, fmt: F.f3 },
      { label: "단서 의존 몫", key: "G_cue_vary", num: true, fmt: F.f3 }, { label: "도시 안 단서 의존", key: "G_cue_vary_within", num: true, fmt: F.f3 }, { label: "G_prior", key: "G_prior", num: true, fmt: F.f3 }], rows: cs }));
  const sh = (d.context_shift || []).filter(r => r.condition === "between");
  if (sh.length) grid.append(card("도시 간 맥락 분포와 라벨 비율 차이", "맥락 분포(JS)는 크게 다르지만, 라벨 차이는 맥락 구성으로 거의 설명되지 않는다 (같은 맥락에서 행동이 다름)",
    tableEl([{ label: "유형", key: "agent_type", fmt: tname }, { label: "방향", get: r => `${cname(r.src)} → ${cname(r.dst)}` }, { label: "맥락 칸 JS", key: "js_x_cell", num: true, fmt: F.f3 },
      { label: "시간대 JS", key: "js_x_tod", num: true, fmt: F.f3 }, { label: "라벨 JS", key: "js_label", num: true, fmt: v => isNum(v) ? v.toFixed(4) : "—" },
      { label: "라벨 차이 비용", key: "nll_label_cost", num: true, fmt: F.f3 }, { label: "맥락으로 설명", key: "explained", num: true, fmt: F.s2 }], sh)));
  const tod = d.loco_summary_tod;
  if (tod && tod.length) grid.append(card("보충: 시간대를 맥락에 넣은 LOCO", "도시 간 이동은 시간대로 거의 설명되지 않는다",
    tableEl([{ label: "유형", key: "agent_type", fmt: tname }, { label: "H5 통과 비율", key: "h5_pass_rate", num: true, fmt: F.pct0 }, { label: "도시 간 G_prior", key: "G_prior_between", num: true, fmt: F.f3 },
      { label: "도시 간 G_cue", key: "G_cue_between", num: true, fmt: F.f3 }, { label: "G_prior 초과", key: "G_prior_excess", num: true, fmt: F.f3 }], tod)));
  out.push(grid);
  return out;
}

// ── 플래너 · NPS ──
function vPlanner(d) {
  const ns = d.nps_summary, kf = d.keyframe_summary;
  if (!ns && !kf) return [h("div", { class: "grid" }, emptyCard("플래너 NPS", "python scripts/11_keyframe_surprise.py → 12_nps_eval.py", true))];
  const out = [h("p", { class: "hintline" }, h("b", {}, "validation 탐색: "), "규칙 기반 플래너(정답 객체, 카메라 없음)를 devkit NPS 로 평가. Surprise 변형은 같은 수를 무작위로 고른 대조와 비교해야 공정하다.")];
  const grid = h("div", { class: "grid" });
  if (kf) grid.append(card("key frame Surprise (4단계)", "retro = 7초 시점 예측을 7~10초 행동으로 채점 · now = 10초 시점의 사전확률·단서 충돌(JS)",
    tableEl([{ label: "유형", key: "agent_type", fmt: tname }, { label: "종류", key: "kind" }, { label: "도시", key: "city", fmt: cname }, { label: "클립", key: "clips", num: true, fmt: F.int },
      { label: "샘플", key: "n", num: true, fmt: F.int }, { label: "JS 평균", key: "js_mean", num: true, fmt: F.f3 }, { label: "JS p90", key: "js_p90", num: true, fmt: F.f3 },
      { label: "NLL 사전확률", key: "nll_prior", num: true, fmt: F.f3 }, { label: "NLL 단서", key: "nll_cue", num: true, fmt: F.f3 }], kf)));
  if (ns) {
    const cities = [...new Set(ns.map(r => r.city))], vars = [...new Set(ns.map(r => r.variant))];
    grid.append(card("도시별 NPS", "높을수록 좋음. 라스베이거스가 낮은 주원인은 플래너가 보지 못한 트래픽 콘",
      groupedBarH({ cats: vars.map(vname), series: cities.map((c, i) => ({ name: cname(c), color: CAT4[i], values: vars.map(v => (ns.find(r => r.city === c && r.variant === v) || {}).planning_score) })), fmt: F.f3 }),
      { cols: [{ label: "도시", key: "city", fmt: cname }, { label: "변형", key: "variant", fmt: vname }, { label: "n", key: "n", num: true, fmt: F.int }, { label: "NPS", key: "planning_score", num: true, fmt: F.f3 },
        { label: "충돌", key: "s_collision", num: true, fmt: F.f3 }, { label: "주행 영역", key: "s_driveable", num: true, fmt: F.f3 }, { label: "진행", key: "s_progress", num: true, fmt: F.f3 },
        { label: "사람 유사도", key: "s_human", num: true, fmt: F.f3 }, { label: "책임 충돌률", key: "at_fault_rate", num: true, fmt: F.pct }], rows: ns }));
  }
  const ip = (d.interaction_paired || []).filter(r => String(r.ref).startsWith("rand_") && r.city === "both");
  for (const m of ["min_gap", "tet"]) {
    const rows = ip.filter(r => r.metric === m);
    if (rows.length) grid.append(card(`상호작용: ${mname(m)} — Surprise − 같은 수 무작위`, "대상 = 실제로 예상 밖으로 움직이고 경로 10 m 안에 온 객체. v1 플래너에서는 차이가 없다",
      dotWhisker({ rows: rows.map(r => ({ label: vname(r.variant), value: r.delta, lo: r.ci_lo, hi: r.ci_hi, color: sig(r) ? "var(--series-2)" : "var(--series-1)" })), refs: [{ v: 0, label: "차이 없음" }], fmt: F.s3, valueName: "차이", ciName: "95% CI" }),
      { cols: [{ label: "변형", key: "variant", fmt: vname }, { label: "클립", key: "n_clips", num: true, fmt: F.int }, { label: "차이", key: "delta", num: true, fmt: F.s3 }, { label: "95% CI", get: ci }], rows }));
  }
  const hits = (d.interaction_hits || []).filter(r => r.city === "both");
  if (hits.length) grid.append(card("표시 적중률: 위험해질 객체를 골랐나", "경로 근처 대상 중 표시된 비율. Surprise 는 무작위보다 2~3배 잘 고른다",
    barH({ rows: hits.map(r => ({ label: vname(r.variant), value: r.hit_rate, color: String(r.variant).startsWith("rand_") || r.variant === "random_ctrl" ? "var(--series-1)" : "var(--series-2)" })), fmt: F.pct0, valueName: "적중률" }),
    { cols: [{ label: "변형", key: "variant", fmt: vname }, { label: "대상", key: "near_targets", num: true, fmt: F.int }, { label: "적중", key: "flag_hits", num: true, fmt: F.int },
      { label: "적중률", key: "hit_rate", num: true, fmt: F.pct }, { label: "표시 수", key: "flagged", num: true, fmt: F.int }], rows: hits }));
  const sen = d.nps_sensitivity;
  if (sen) grid.append(card("사후 민감도: 정적 충돌을 뺀 NPS", "nps_agent = 차량·보행자 충돌만 반영. 콘이 Surprise 효과를 가린 것은 아니었다",
    tableEl([{ label: "도시", key: "city", fmt: cname }, { label: "변형", key: "variant", fmt: vname }, { label: "NPS", key: "nps", num: true, fmt: F.f3 }, { label: "정적 제외 NPS", key: "nps_agent", num: true, fmt: F.f3 },
      { label: "객체 책임", key: "agent_fault", num: true, fmt: F.pct }, { label: "정적 책임", key: "static_fault", num: true, fmt: F.pct }], sen)));
  const dvKey = r => (String(r.ref).startsWith("v2_rand") ? 0 : r.variant === "v2_base" ? 1 : 2);
  const dv = (d.v2_dev || []).filter(r => (r.variant === "v2_base" && r.ref === "v1_base" && r.subset === "all" && ["planning_score", "static_fault", "s_progress"].includes(r.metric))
    || (r.subset === "near_target" && ["min_gap", "tet", "planning_score"].includes(r.metric) && String(r.variant).startsWith("v2_") && r.variant !== "v2_base")).sort((a, b) => dvKey(a) - dvKey(b));
  if (dv.length) grid.append(card("설계: 플래너 v2 (train 개발 세트 641개)", "정적 장애물 회피 + 횡 방향 경로 선택. 여러 설정 중 고른 값이라 낙관적일 수 있음 → eval2 로 확인",
    tableEl([{ label: "구간", key: "subset", fmt: sname }, { label: "비교", get: r => `${vname(r.variant)} − ${vname(r.ref)}` }, { label: "지표", key: "metric", fmt: mname }, { label: "n", key: "n", num: true, fmt: F.int },
      { label: "차이", key: "delta", num: true, fmt: F.s3 }, { label: "95% CI", get: ci }, { label: "유의", get: r => sig(r) ? "예" : "" }], dv), null, { wide: true }));
  out.push(grid);
  return out;
}

// ── eval2 확인 평가 ──
function vEval2(d) {
  const e = d.eval2;
  if (!e || !e.tests) return [h("div", { class: "grid" }, emptyCard("eval2 확인 평가", "python scripts/16_eval2.py --run eval2 --set paths.raw_root=data/raw/eval2", true))];
  const v = e.verdict || {}, t = e.tests;
  const out = [h("p", { class: "hintline" }, h("b", {}, "사전 등록 확인 평가: "), "reports/prereg_eval2.md 기준, 새 클립 1,200개로 한 번만 실행. ",
    e.locked ? "잠금 파일(eval2.done)이 있어 다시 실행되지 않는다. " : "", "출처 ", h("code", {}, e.path))];
  out.push(h("div", { class: "grid tiles" },
    tile("P1 · v2 > v1 (도시마다)", v.P1_pass ? "통과" : "불통과", Object.entries(v.P1_v2_beats_v1_each_city || {}).map(([c, ok]) => `${cname(c)} ${ok ? "✓" : "✕"}`).join(" · "), statusChip(v.P1_pass ? "pass" : "fail")),
    tile("P2 · Surprise 반응 > 무작위", v.P2_pass ? "통과" : "불통과", `최소 간격 ${v.P2a_min_gap_up ? "✓" : "✕"} · TET ${v.P2b_tet_down ? "✓" : "✕"}`, statusChip(v.P2_pass ? "pass" : "fail")),
    tile("P3 · NPS 비열등 (−0.01)", v.P3_noninferior ? "통과" : "불통과", "CI 하한 > −0.01", statusChip(v.P3_noninferior ? "pass" : "fail")),
    tile("평가 클립", F.int(v.n_clips), `대상이 경로 근처인 클립 ${F.int(v.n_near_target_clips)}`)));
  const grid = h("div", { class: "grid" });
  const pr = t.filter(r => r.kind === "primary");
  const lab = r => `${r.test} · ${cname(r.city)} · ${mname(r.metric)}`;
  grid.append(card("주 검정 (사전 등록)", "P1: CI 하한 > 0 · P2a: 최소 간격 CI 하한 > 0 · P2b: TET CI 상한 < 0 · P3: CI 하한 > −0.01",
    dotWhisker({ rows: pr.map(r => ({ label: lab(r), value: r.delta, lo: r.ci_lo, hi: r.ci_hi, color: r.test === "P1" ? "var(--series-1)" : r.test === "P3" ? "var(--series-4)" : "var(--series-2)",
      tip: [{ value: F.s3(r.delta), label: `${vname(r.variant)} − ${vname(r.ref)}` }, { value: ci(r), label: "95% CI" }, { value: F.int(r.n_clips), label: "클립" }] })),
      refs: [{ v: 0, label: "0" }, { v: -0.01, label: "P3 한계 −0.01" }], fmt: F.s3 }),
    { cols: [{ label: "검정", key: "test" }, { label: "도시", key: "city", fmt: cname }, { label: "비교", get: r => `${vname(r.variant)} − ${vname(r.ref)}` }, { label: "지표", key: "metric", fmt: mname },
      { label: "클립", key: "n_clips", num: true, fmt: F.int }, { label: "차이", key: "delta", num: true, fmt: F.s3 }, { label: "95% CI", get: ci }], rows: pr }));
  const nb = e.nps_by_variant || [];
  if (nb.length) {
    const cities = [...new Set(nb.map(r => r.city))], vars = [...new Set(nb.map(r => r.variant))];
    grid.append(card("변형별 NPS", "v2 는 두 도시 모두 v1 보다 높다. Surprise 반응은 v2 기준과 거의 같다",
      groupedBarH({ cats: vars.map(vname), series: cities.map((c, i) => ({ name: cname(c), color: CAT4[i], values: vars.map(x => (nb.find(r => r.city === c && r.variant === x) || {}).mean) })), fmt: F.f3 }),
      { cols: [{ label: "도시", key: "city", fmt: cname }, { label: "변형", key: "variant", fmt: vname }, { label: "클립", key: "count", num: true, fmt: F.int }, { label: "NPS", key: "mean", num: true, fmt: F.f3 }], rows: nb }));
  }
  const sec = t.filter(r => r.kind !== "primary");
  grid.append(card("보조 분석 (다중 비교 보정 없음, 지지 근거로 쓰지 않음)", "S1 v2−v1 세부 점수 · S2/S3 Surprise−무작위 (단서/사전확률) · S4 v2−등속",
    tableEl([{ label: "검정", key: "test" }, { label: "도시", key: "city", fmt: cname }, { label: "구간", key: "subset", fmt: sname }, { label: "비교", get: r => `${vname(r.variant)} − ${vname(r.ref)}` },
      { label: "지표", key: "metric", fmt: mname }, { label: "클립", key: "n_clips", num: true, fmt: F.int }, { label: "차이", key: "delta", num: true, fmt: F.s3 }, { label: "95% CI", get: ci },
      { label: "0 제외", get: r => sig(r) ? "예" : "" }], sec), null, { wide: true }));
  out.push(grid);
  return out;
}

// ───────────────────────── 시작 ─────────────────────────
document.getElementById("runSel").addEventListener("change", e => { state.run = e.target.value; state.raw = ""; refresh(true); });
document.getElementById("refreshSel").addEventListener("change", setTimer);
document.getElementById("reloadBtn").addEventListener("click", () => { state.reports = null; refresh(true); });
document.getElementById("themeBtn").addEventListener("click", () => {
  const r = document.documentElement, dark = r.dataset.theme ? r.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  r.dataset.theme = dark ? "light" : "dark"; render();
});
if (EMBED) { document.getElementById("refreshSel").disabled = true; document.getElementById("reloadBtn").disabled = true; }
if (TABS.some(([k]) => k === location.hash.slice(1))) state.tab = location.hash.slice(1);
renderTabs();
loadRuns().then(() => { refresh(true); setTimer(); }).catch(e => { document.getElementById("stamp").textContent = "불러오기 실패: " + e.message; });
