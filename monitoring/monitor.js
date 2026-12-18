/* nur-suprise 모니터: 데이터는 /api/monitor (서버) 또는 window.__EMBED__ (스냅샷). */
(() => {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const f = (x, d = 3) => (x == null || Number.isNaN(x) ? "—" : Number(x).toFixed(d));
  const sg = (x, d = 3) => (x == null ? "—" : (x >= 0 ? "+" : "") + Number(x).toFixed(d));
  const pct = (x, d = 1) => (x == null ? "—" : (100 * x).toFixed(d) + "%");
  const ago = (t) => { if (!t) return "—"; const s = Date.now() / 1000 - t; return s < 90 ? "방금" : s < 5400 ? Math.round(s / 60) + "분 전" : s < 129600 ? Math.round(s / 3600) + "시간 전" : Math.round(s / 86400) + "일 전"; };
  const dt = (t) => (t ? new Date(t * 1000).toLocaleString("ko-KR", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "—");
  const CITY = { "las vegas": "LV", "us pa pittsburgh hazelwood": "PIT", las_vegas: "LV", pittsburgh: "PIT", pooled: "합산" };
  const TYPE = { vehicle: "차량", pedestrian: "보행자" };
  const VAR = { V0: "V0 기준 플래너", V1: "V1 Surprise(단서) 반응", V2: "V2 무작위 반응", V3: "V3 JS 반응", V4: "V4 사전확률 반응" };
  const MODE = { reactive: "반응형", reactive_veh: "차량만 반응", replay: "순수 재생" };
  const ST = { pass: ["✓", "통과"], partial: ["◐", "부분"], fail: ["✕", "불통과"], pending: ["○", "대기"] };
  const pill = (s, label) => `<span class="pill ${s}"><span class="st ${s}" aria-hidden="true">${ST[s][0]}</span>${esc(label ?? ST[s][1])}</span>`;
  const bool = (b, yes = "통과", no = "불통과") => pill(b ? "pass" : "fail", b ? yes : no);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

  /* ── tooltip ── */
  const tip = $("#tip");
  const showTip = (e, html) => { tip.innerHTML = html; tip.style.display = "block"; const x = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8); tip.style.left = x + "px"; tip.style.top = e.clientY + 14 + "px"; };
  const hideTip = () => (tip.style.display = "none");
  const bindTips = (root) => root.querySelectorAll("[data-tip]").forEach((el) => {
    el.addEventListener("mousemove", (e) => showTip(e, el.dataset.tip));
    el.addEventListener("mouseleave", hideTip);
  });

  /* ── card with chart + table toggle ── */
  const card = (title, note, chart, table) => {
    const id = "c" + Math.random().toString(36).slice(2, 8);
    return `<div class="card"><div class="head"><h3>${esc(title)}</h3>${table ? `<button class="tv" type="button" data-t="${id}">표 보기</button>` : ""}</div>
      ${note ? `<p class="note">${note}</p>` : ""}<div id="${id}-c">${chart}</div>${table ? `<div class="tbl" id="${id}-t" hidden>${table}</div>` : ""}</div>`;
  };
  const bindToggles = (root) => root.querySelectorAll(".tv").forEach((b) => b.addEventListener("click", () => {
    const t = $("#" + b.dataset.t + "-t"), c = $("#" + b.dataset.t + "-c");
    const show = t.hidden; t.hidden = !show; c.hidden = show; b.textContent = show ? "차트 보기" : "표 보기";
  }));
  const table = (cols, rows) => `<table><thead><tr>${cols.map((c) => `<th class="${c.n ? "n" : ""}">${esc(c.h)}</th>`).join("")}</tr></thead>
    <tbody>${rows.map((r) => `<tr>${cols.map((c) => `<td class="${c.n ? "n" : ""}">${c.f(r)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  const empty = (msg = "아직 결과 없음") => `<div class="empty">${esc(msg)}</div>`;

  /* ── scale helpers ── */
  const lin = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
  const nice = (max) => { const p = 10 ** Math.floor(Math.log10(max || 1)); const m = max / p; return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p; };
  const ticks = (lo, hi, n = 4) => { const s = nice((hi - lo) / n); const out = []; for (let v = Math.ceil(lo / s) * s; v <= hi + 1e-12; v += s) out.push(+v.toFixed(10)); return out; };
  // bar path: 4px rounded data-end, square at baseline
  const vbar = (x, y, w, h, r = 4) => { r = Math.min(r, w / 2, h); return h <= 0 ? "" : `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`; };
  const hbar = (x, y, w, h, r = 4) => { r = Math.min(r, h / 2, w); return w <= 0 ? "" : `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h - r}Q${x + w},${y + h} ${x + w - r},${y + h}H${x}Z`; };

  /* ── charts ── */
  function histogram(h, thr) {
    if (!h) return empty();
    const W = 340, H = 220, L = 34, R = 8, T = 24, B = 36;
    const e = h.edges, c = h.counts, ymax = nice(Math.max(...c));
    const x = lin(e[0], e[e.length - 1], L, W - R), y = lin(0, ymax, H - B, T);
    let s = `<svg viewBox="0 0 ${W} ${H}" style="max-width:${Math.round(W * 1.5)}px" role="img" aria-label="클립 최대 JS 분포">`;
    ticks(0, ymax).forEach((t) => (s += `<line class="gl" x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}"/><text x="${L - 6}" y="${y(t) + 4}" text-anchor="end">${t}</text>`));
    c.forEach((n, i) => {
      const x0 = x(e[i]) + 1, x1 = x(e[i + 1]) - 1, above = e[i] >= thr - 1e-9;
      s += `<path d="${vbar(x0, y(n), Math.max(x1 - x0, 1), y(0) - y(n))}" fill="${above ? "var(--series-1)" : "var(--neutral)"}"/>`;
      s += `<rect x="${x(e[i])}" y="${T}" width="${x(e[i + 1]) - x(e[i])}" height="${H - B - T}" fill="transparent" data-tip="<b>JS ${f(e[i])}–${f(e[i + 1])}</b><br>클립 ${n}개${above ? " · 상위 선별" : ""}"/>`;
    });
    s += `<line class="ax" x1="${L}" x2="${W - R}" y1="${y(0)}" y2="${y(0)}"/>`;
    ticks(e[0], e[e.length - 1], 5).forEach((t) => (s += `<text x="${x(t)}" y="${H - B + 16}" text-anchor="middle">${t}</text>`));
    s += `<text x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle">클립 최대 JS (Surprise)</text>`;
    if (thr != null) s += `<line x1="${x(thr)}" x2="${x(thr)}" y1="${T - 6}" y2="${y(0)}" stroke="var(--text)" stroke-width="1.5" stroke-dasharray="4 3"/><text x="${x(thr) - 4}" y="${T - 10}" text-anchor="end" style="fill:var(--text)">상위 5% 임계값 ${f(thr)}</text>`;
    return s + "</svg>";
  }

  function forest(rows) {
    if (!rows || !rows.length) return empty();
    const W = 340, rowH = 34, T = 10, L = 132, R = 14, H = T + rows.length * rowH + 36;
    const lo = Math.min(0, ...rows.map((r) => r.ci_lo)), hi = Math.max(0, ...rows.map((r) => r.ci_hi));
    const pad = (hi - lo) * 0.08, x = lin(lo - pad, hi + pad, L, W - R);
    let s = `<svg viewBox="0 0 ${W} ${H}" style="max-width:${Math.round(W * 1.5)}px" role="img" aria-label="Surprise 반응 효과">`;
    ticks(lo - pad, hi + pad, 4).forEach((t) => (s += `<line class="gl" x1="${x(t)}" x2="${x(t)}" y1="${T}" y2="${H - 30}"/><text x="${x(t)}" y="${H - 16}" text-anchor="middle">${sg(t, 2)}</text>`));
    s += `<line x1="${x(0)}" x2="${x(0)}" y1="${T}" y2="${H - 30}" stroke="var(--text-2)" stroke-width="1"/>`;
    rows.forEach((r, i) => {
      const cy = T + i * rowH + rowH / 2, main = r.primary || r.group === "개루프";
      s += `<text x="0" y="${cy + 4}" style="fill:var(--text)${r.primary ? ";font-weight:600" : ""}">${esc(r.label)}</text>`;
      s += `<line x1="${x(r.ci_lo)}" x2="${x(r.ci_hi)}" y1="${cy}" y2="${cy}" stroke="var(--series-1)" stroke-width="2" stroke-linecap="round" opacity="${main ? 1 : 0.55}"/>`;
      s += `<circle cx="${x(r.delta)}" cy="${cy}" r="${r.primary ? 5.5 : 4.5}" fill="${main ? "var(--series-1)" : "var(--surface)"}" stroke="var(--series-1)" stroke-width="2"/>`;
      s += `<rect x="0" y="${cy - rowH / 2}" width="${W}" height="${rowH}" fill="transparent" data-tip="<b>${esc(r.label)}</b><br>${sg(r.delta)} m · 95% CI [${sg(r.ci_lo)}, ${sg(r.ci_hi)}]<br>대상 클립 ${r.n_clips}개"/>`;
    });
    s += `<text x="${(L + W - R) / 2}" y="${H - 2}" text-anchor="middle">최소 간격 차이 (m), Surprise − 무작위</text>`;
    return s + "</svg>";
  }

  function grouped(rows) {
    if (!rows || !rows.length) return empty();
    const W = 340, H = 220, L = 30, R = 6, T = 10, B = 40;
    const ymax = nice(Math.max(...rows.flatMap((r) => [r.prior, r.cue])) * 1000);
    const y = lin(0, ymax, H - B, T), gw = (W - L - R) / rows.length, bw = Math.min(26, gw / 3);
    let s = `<svg viewBox="0 0 ${W} ${H}" style="max-width:${Math.round(W * 1.5)}px" role="img" aria-label="도시별 교체 비용 분해">`;
    ticks(0, ymax).forEach((t) => (s += `<line class="gl" x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}"/><text x="${L - 6}" y="${y(t) + 4}" text-anchor="end">${t}</text>`));
    rows.forEach((r, i) => {
      const cx = L + gw * i + gw / 2;
      [["prior", "var(--series-1)", "사전확률 항"], ["cue", "var(--series-2)", "단서 항"]].forEach(([k, col, nm], j) => {
        const v = r[k] * 1000, x0 = cx - bw - 1 + j * (bw + 2);
        s += `<path d="${vbar(x0, y(v), bw, y(0) - y(v))}" fill="${col}" data-tip="<b>${esc(r.type)} → ${esc(r.city)}</b><br>${nm} ${f(v, 1)} mnats"/>`;
      });
      s += `<text x="${cx}" y="${H - B + 16}" text-anchor="middle" style="fill:var(--text)">${esc(r.city)}</text>`;
      if (i % 2 === 0) s += `<text x="${cx + gw / 2}" y="${H - B + 32}" text-anchor="middle">${esc(r.type)}</text>`;
    });
    s += `<line class="ax" x1="${L}" x2="${W - R}" y1="${y(0)}" y2="${y(0)}"/>`;
    return `<div class="legend"><span><i style="background:var(--series-1)"></i>사전확률 항 (도시 맥락)</span><span><i style="background:var(--series-2)"></i>단서 항 (동작)</span><span>단위 mnats</span></div>` + s + "</svg>";
  }

  function hbars(obj, unit = "") {
    const ent = Object.entries(obj || {});
    if (!ent.length) return empty();
    const W = 420, rowH = 30, L = 70, R = 70, H = ent.length * rowH + 6, max = Math.max(...ent.map((e) => e[1]));
    const x = lin(0, max, L, W - R);
    let s = `<svg viewBox="0 0 ${W} ${H}" style="max-width:${Math.round(W * 1.5)}px" role="img">`;
    ent.forEach(([k, v], i) => {
      const y0 = i * rowH + 6;
      s += `<text x="0" y="${y0 + 14}" style="fill:var(--text)">${esc(k)}</text><path d="${hbar(L, y0, x(v) - L, 18)}" fill="var(--series-1)" data-tip="<b>${esc(k)}</b><br>${v.toLocaleString()}${unit}"/>`;
      s += `<text x="${x(v) + 6}" y="${y0 + 14}">${v.toLocaleString()}${unit}</text>`;
    });
    return s + "</svg>";
  }

  /* ── views ── */
  function vOverview(d) {
    const groups = [...new Set(d.stages.map((s) => s.group))];
    const n = d.stages.length, cnt = (k) => d.stages.filter((s) => s.status === k).length;
    const stages = `<div class="card stages"><h3>실험 단계</h3>
      ${groups.map((g) => `<h4>${esc(g)}</h4>` + d.stages.filter((s) => s.group === g).map((s) =>
        `<div class="stage" data-tip="${esc([s.metric, s.detail, s.hint].filter(Boolean).join("<br>"))}"><span class="st ${s.status}" aria-hidden="true">${ST[s.status][0]}</span>
          <div><div class="t">${esc(s.title)} <span class="pill ${s.status}" style="font-weight:500">· ${ST[s.status][1]}</span></div>${s.metric ? `<div class="m">${esc(s.metric)}</div>` : ""}</div></div>`).join("")).join("")}
      <div class="prog"><div class="track">${["pass", "partial", "fail"].map((k) => `<i style="width:${(100 * cnt(k)) / n}%;background:var(--${k === "pass" ? "good" : k === "partial" ? "warn" : "bad"})"></i>`).join("")}</div>
      <div class="cap">통과 ${cnt("pass")} · 부분 ${cnt("partial")} · 불통과 ${cnt("fail")} · 대기 ${cnt("pending")} (전체 ${n}단계)</div></div></div>`;
    const kpis = `<div class="kpis">${d.kpis.map((k) => `<div class="kpi"><div class="l">${esc(k.label)}</div><div class="v">${esc(k.value)}</div><div class="s">${esc(k.sub)}</div></div>`).join("")}</div>`;
    const h = d.js_hist;
    const hTable = h ? table([{ h: "JS 구간", f: (r) => `${f(r[0])}–${f(r[1])}` }, { h: "클립", n: 1, f: (r) => r[2] }], h.counts.map((c, i) => [h.edges[i], h.edges[i + 1], c])) : "";
    const eTable = table([{ h: "평가", f: (r) => esc(r.label) }, { h: "Δ (m)", n: 1, f: (r) => sg(r.delta) }, { h: "95% CI", n: 1, f: (r) => `[${sg(r.ci_lo)}, ${sg(r.ci_hi)}]` }, { h: "대상", n: 1, f: (r) => r.n_clips }], d.effects || []);
    const dTable = table([{ h: "유형", f: (r) => esc(r.type) }, { h: "도착 도시", f: (r) => esc(r.city) }, { h: "사전확률 항", n: 1, f: (r) => f(r.prior * 1000, 2) }, { h: "단서 항", n: 1, f: (r) => f(r.cue * 1000, 2) }], d.decomp || []);
    const q = d.top_quadrants || {};
    return `<div class="grid ov">${stages}<div class="grid">${kpis}<div class="row3">
      ${card("Surprise 분포", `학습 fold 클립 ${d.js_top?.n ?? "—"}개 · 상위 ${d.js_top?.k ?? "—"}개(파랑) 선별. 사분면: 맥락 위반 ${q.context_violation ?? 0} · 속는 단서 ${q.deceptive_cue ?? 0} · 롱테일 ${q.longtail ?? 0}`, histogram(h, d.js_threshold), hTable)}
      ${card("Surprise 반응 효과", "표시 객체와의 최소 간격, Surprise 반응 − 무작위 반응. 채운 점 = 판정에 쓴 주 분석", forest(d.effects), eTable)}
      ${card("도시별 NLL 분해", "도시를 바꿀 때 늘어나는 NLL (H5 확인, seed 20회 평균, 1 mnats = 0.001 nats)", grouped(d.decomp), dTable)}
    </div></div></div>`;
  }

  function vData(d) {
    const x = d.data || {};
    const ld = x.label_dist || [];
    const lt = table([{ h: "유형", f: (r) => TYPE[r.agent_type] || r.agent_type }, { h: "라벨", f: (r) => esc(r.label) }, { h: "샘플", n: 1, f: (r) => r.n.toLocaleString() },
      { h: "비율", n: 1, f: (r) => pct(r.frac) }, { h: "기대 범위", f: (r) => esc(r.expected) }, { h: "판정", f: (r) => (r.too_rare ? pill("fail", "너무 희소") : r.in_range ? pill("pass", "범위 안") : pill("partial", "범위 밖")) }], ld);
    const rv = x.review;
    let rvh = empty("검토 없음");
    if (rv) {
      const vc = rv.verdict_counts || {}, im = rv.interim || {};
      rvh = `<div class="prog" style="margin:0 0 12px"><div class="track"><i style="width:${(100 * rv.n_done) / rv.n_total}%;background:var(--accent)"></i></div>
        <div class="cap">판정 ${rv.n_done} / ${rv.n_total} · 잠김 ${rv.n_locked} · ${rv.complete ? "완료" : "보류 중 (블라인드 유지)"}</div></div>
        ${table([{ h: "verdict", f: (r) => r[0] }, { h: "뜻", f: (r) => r[1] }, { h: "개수", n: 1, f: (r) => r[2] }], [["0", "평범", vc["0"] || 0], ["1", "특이·대응 가능", vc["1"] || 0], ["2", "즉시 감속·회피", vc["2"] || 0]])}
        ${im.js_minus_random_strict != null ? `<p class="note" style="margin-top:10px">중간 분석(확정 아님, n=96 스냅샷): JS − 무작위 ${sg(im.js_minus_random_strict, 2)} · JS − 단서 NLL ${sg(im.js_minus_cue_nll_strict, 2)}</p>` : ""}
        <p class="note">클립별 순위와 방법 대응은 검토가 끝날 때까지 표시하지 않는다.</p>`;
    }
    return `<div class="grid"><div class="kpis">
        <div class="kpi"><div class="l">홀드아웃 샘플</div><div class="v">${(x.holdout_samples ?? 0).toLocaleString()}</div><div class="s">학습·평가에 쓰지 않음</div></div>
        <div class="kpi"><div class="l">모호 라벨 비율</div><div class="v">${pct(x.ambiguous_rate)}</div><div class="s">경계 근처 샘플</div></div>
        <div class="kpi"><div class="l">추적 연속률 (중앙값)</div><div class="v">${f(x.track_continuity)}</div><div class="s">기준 ≥ 0.8</div></div>
        <div class="kpi"><div class="l">블라인드 검토</div><div class="v">${rv ? `${rv.n_done} / ${rv.n_total}` : "—"}</div><div class="s">${rv && !rv.complete ? "보류 중" : ""}</div></div></div>
      <div class="row2">${card("도시별 클립", "", hbars(x.clips_by_city))}${card("유형별 샘플", "", hbars(x.samples_by_type))}</div>
      <div class="row2">${card("라벨 분포", "기대 범위는 설계 문서 기준. 범위 밖은 라벨 규칙 특성(예: 차선 변경 → KEEP)일 수 있음", lt)}${card("블라인드 검토 (H2)", "", rvh)}</div></div>`;
  }

  function vTransfer(d) {
    const t = d.transfer || {}, h5 = t.h5;
    let h5h = empty();
    if (h5) {
      const rows = Object.entries(h5.types);
      h5h = table([{ h: "유형", f: (r) => TYPE[r[0]] }, { h: "사전확률 초과 > 0", n: 1, f: (r) => pct(r[1].rates.a_prior_excess_pos, 0) }, { h: "단서 초과 ≈ 0", n: 1, f: (r) => pct(r[1].rates.b_cue_excess_null, 0) },
        { h: "단서 이동 작음", n: 1, f: (r) => pct(r[1].rates.c_cue_small, 0) }, { h: "H5", f: (r) => bool(r[1].h5_confirmed, `확인 ${pct(r[1].rates.h5_pass, 0)}`, `미확인 ${pct(r[1].rates.h5_pass, 0)}`) },
        { h: "비대칭", f: (r) => bool(r[1].asym_confirmed, `확인 ${pct(r[1].rates.asym_pass, 0)}`, `미확인 ${pct(r[1].rates.asym_pass, 0)}`) }], rows)
        + `<p class="note" style="margin-top:8px">seed ${h5.n_seeds}회, 통과 비율 기준 ${pct(h5.pass_rate_threshold, 0)}. 사전 등록 확인 실험(eval2).</p>`;
    }
    const lo = t.loco || [];
    const lt = table([{ h: "유형", f: (r) => TYPE[r.agent_type] }, { h: "사전확률: 도시 간", n: 1, f: (r) => f(r.G_prior_between * 1e3, 1) }, { h: "도시 안", n: 1, f: (r) => f(r.G_prior_within * 1e3, 1) },
      { h: "초과 [CI]", n: 1, f: (r) => `${f(r.G_prior_excess * 1e3, 1)} [${f(r.G_prior_excess_lo * 1e3, 1)}, ${f(r.G_prior_excess_hi * 1e3, 1)}]` },
      { h: "단서: 도시 간", n: 1, f: (r) => f(r.G_cue_between * 1e3, 1) }, { h: "seed 통과", n: 1, f: (r) => pct(r.h5_pass_rate, 0) }], lo);
    const od = t.odd || [];
    const ot = table([{ h: "유형", f: (r) => TYPE[r.agent_type] }, { h: "방향", f: (r) => `${CITY[r.src]} → ${CITY[r.dst]}` }, { h: "Δ사전확률", n: 1, f: (r) => sg(r.d_prior) }, { h: "Δ단서", n: 1, f: (r) => sg(r.d_cue) },
      { h: "차이 [95% CI]", n: 1, f: (r) => `${sg(r.d_prior_minus_d_cue)} [${sg(r.ci_lo)}, ${sg(r.ci_hi)}]` }, { h: "H4", f: (r) => bool(r.h4_pass) }], od);
    return `<div class="grid"><div class="row2">${card("도시별 NLL 분해 (H5 확인)", "도착 도시별 교체 비용. 사전확률 항이 단서 항보다 크다", grouped(d.decomp), "")}${card("H5 확인 실험 판정", "", h5h)}</div>
      ${card("LOCO 탐색 (seed 20회 평균, mnats)", "도시 간 교체 비용에서 도시 안 대조를 뺀 값이 '초과'. 탐색 결과", lo.length ? lt : empty())}
      ${card("ODD 미니 실험 (H4, Day 6)", "도시 간 난이도 차이가 섞이는 설계 한계로 불통과 → H5 확인 실험을 따름", od.length ? ot : empty())}</div>`;
  }

  function vPlanning(d) {
    const p = d.planning || {}, e2 = p.eval2, ml = p.miniloop;
    const board = [];
    if (e2) board.push(["eval2 개루프", "P1 v2 > v1 (두 도시)", e2.P1_pass], ["eval2 개루프", "P2 Surprise 반응 > 무작위 (안전 여유)", e2.P2_pass], ["eval2 개루프", "P3 NPS 비열등", e2.P3_noninferior]);
    if (ml) {
      const v = ml.verdict;
      board.push(["미니 폐루프", `M1 표시 객체 간격 ${sg(v.M1.delta)} m [${sg(v.M1.ci_lo)}, ${sg(v.M1.ci_hi)}]`, v.M1_pass],
        ["미니 폐루프", `M2 진행 손실 ${sg(v.M2.delta)} [${sg(v.M2.ci_lo)}, ${sg(v.M2.ci_hi)}]`, v.M2_pass],
        ["미니 폐루프", `M3 위험 사건 사전 표시 ${pct(v.M3.p_sur, 0)} vs 무작위 ${pct(v.M3.p_rand, 0)}`, v.M3_pass],
        ["미니 폐루프", `M4 도시별 방향 (${Object.keys(v.M4_same_direction || {}).map((c) => CITY[c] || c).join(", ")})`, Object.values(v.M4_same_direction || {}).every((x) => x >= 0.5)]);
    }
    const bt = board.length ? table([{ h: "평가", f: (r) => esc(r[0]) }, { h: "가설", f: (r) => esc(r[1]) }, { h: "판정", f: (r) => bool(r[2]) }], board) : empty();
    let vt = empty();
    if (ml && ml.variants) {
      const rows = ml.variants.filter((r) => r.agent_mode === "reactive");
      vt = table([{ h: "변형", f: (r) => esc(VAR[r.variant] || r.variant) }, { h: "과실 충돌", n: 1, f: (r) => pct(r.at_fault) }, { h: "근접 사건", n: 1, f: (r) => pct(r.near) },
        { h: "진행 (중앙값)", n: 1, f: (r) => f(r.progress) }, { h: "NPS 로그", n: 1, f: (r) => f(r.nps_log) }, { h: "NPS 시뮬", n: 1, f: (r) => f(r.nps_sim) }], rows);
    }
    const nv = (p.nps_validation || []);
    const nt = nv.length ? table([{ h: "도시", f: (r) => CITY[r.city] || r.city }, { h: "변형", f: (r) => esc(r.variant) }, { h: "클립", n: 1, f: (r) => r.n }, { h: "NPS", n: 1, f: (r) => f(r.planning_score) },
      { h: "충돌 점수", n: 1, f: (r) => f(r.s_collision) }, { h: "과실 충돌률", n: 1, f: (r) => pct(r.at_fault_rate) }], nv) : empty();
    return `<div class="grid"><div class="row2">${card("가설 판정", "사전 등록 확인 평가. 각 평가는 한 번만 실행(잠금)", bt)}
        ${card("Surprise 반응 효과", "채운 점 = 판정에 쓴 주 분석", forest(d.effects), "")}</div>
      ${card("미니 폐루프 변형별 결과 (반응형, eval2 1,200개 중 지도 범위 안)", "옆으로 비키는 반응(V1~V3)은 표시 대상과 무관하게 과실 충돌을 늘린다 — AlpaSim 재설계의 근거", vt)}
      ${card("validation NPS (5단계, 정답 객체 사용)", "정답 객체 상태를 인지 결과로 쓴 결과라 카메라 기반 모델과 직접 비교하지 않는다", nt)}</div>`;
  }

  function vLog(d) {
    const l = d.log || {};
    const locks = table([{ h: "확인 실행", f: (r) => esc(r.name) }, { h: "상태", f: (r) => (r.locked ? pill("pass", "완료·잠김") : pill("pending", "미실행")) }, { h: "시각", f: (r) => dt(r.time) }, { h: "잠금 파일", f: (r) => `<span class="mono">${esc(r.path)}</span>` }], l.locks || []);
    const errs = (l.errors || []);
    const runs = table([{ h: "run", f: (r) => esc(r.name) }, { h: "산출물", n: 1, f: (r) => r.n_outputs }, { h: "갱신", f: (r) => `${dt(r.updated)} <span class="m" style="color:var(--text-3)">(${ago(r.updated)})</span>` },
      { h: "오류", n: 1, f: (r) => { const e = errs.find((x) => x.run === r.name); return e ? (e.n ? pill("fail", `${e.n}건`) : "0") : "—"; } }], l.runs || []);
    const logs = (l.logs || []).map((g) => `<tr><td><b>${esc(g.file)}</b><div style="color:var(--text-3);font-size:12px">${dt(g.updated)} · ${ago(g.updated)}</div></td><td><div class="mono">${esc(g.tail.join("\n"))}</div></td></tr>`).join("");
    return `<div class="grid"><div class="row2">${card("확인 실행 잠금", "사전 등록 평가는 잠금 파일이 생기면 다시 실행할 수 없다", locks)}${card("run 폴더", "data/runs/", runs)}</div>
      ${card("최근 실행 로그", "data/runs/*.log 의 마지막 줄 (진행 막대 줄 제외)", logs ? `<table><thead><tr><th style="width:260px">파일</th><th>마지막 출력</th></tr></thead><tbody>${logs}</tbody></table>` : empty())}</div>`;
  }


  /* ── Surprise 개선 탭 ── */
  const SV = { adopted: "채택", candidate: "채택 후보", running: "진행 중", next: "다음 예정", planned: "계획됨", rejected: "기각", partial: "부분", deferred: "보류", done: "완료" };
  const DST = { done: ["pass", "완료"], open: ["partial", "결정 필요"], pending: ["pending", "대기"], rule: ["pending", "공통 규칙"] };
  const chip = (s) => `<span class="chip ${s}">${esc(SV[s] || s)}</span>`;
  const PART = { select: "선택", check: "점검" };

  function ciPlot(rows, { lo, hi, ref, unit, label }) {
    if (!rows || !rows.length) return empty();
    const W = 520, rowH = 26, T = 8, L = 250, R = 16, H = T + rows.length * rowH + 34;
    const x = lin(lo, hi, L, W - R);
    let s = `<svg viewBox="0 0 ${W} ${H}" style="max-width:${Math.round(W * 1.4)}px" role="img" aria-label="${esc(label)}">`;
    ticks(lo, hi, 5).forEach((t) => (s += `<line class="gl" x1="${x(t)}" x2="${x(t)}" y1="${T}" y2="${H - 28}"/><text x="${x(t)}" y="${H - 14}" text-anchor="middle">${t}</text>`));
    s += `<line x1="${x(ref)}" x2="${x(ref)}" y1="${T}" y2="${H - 28}" stroke="var(--text-2)" stroke-width="1"/>`;
    rows.forEach((r, i) => {
      const cy = T + i * rowH + rowH / 2, col = r.part === "check" ? "var(--series-2)" : "var(--series-1)";
      const cl = (v) => Math.max(lo, Math.min(hi, v));
      if (r.first) s += `<text x="0" y="${cy + 4}" style="fill:var(--text)">${esc(r.label)}</text>`;
      s += `<line x1="${x(cl(r.lo))}" x2="${x(cl(r.hi))}" y1="${cy}" y2="${cy}" stroke="${col}" stroke-width="2" stroke-linecap="round"/>`;
      s += `<circle cx="${x(cl(r.est))}" cy="${cy}" r="4.5" fill="${col}" stroke="var(--surface)" stroke-width="2"/>`;
      s += `<rect x="0" y="${cy - rowH / 2}" width="${W}" height="${rowH}" fill="transparent" data-tip="<b>${esc(r.label)}</b> · ${PART[r.part]}<br>${f(r.est, 3)}${unit} [${f(r.lo, 2)}, ${f(r.hi, 2)}]${r.note ? "<br>" + esc(r.note) : ""}"/>`;
    });
    s += `<text x="${(L + W - R) / 2}" y="${H - 1}" text-anchor="middle">${esc(label)}</text>`;
    return `<div class="legend"><span><i style="background:var(--series-1)"></i>선택 세트 (고르는 데 사용)</span><span><i style="background:var(--series-2)"></i>점검 세트 (확인만)</span></div>` + s + "</svg>";
  }
  const pairRows = (arr, key) => {
    const out = []; const seen = new Set();
    arr.forEach((r) => { if (!seen.has(r.label)) { seen.add(r.label); ["select", "check"].forEach((p, j) => { const q = arr.find((z) => z.label === r.label && z.part === p); if (q) out.push({ ...q, est: q[key], first: j === 0 }); }); } });
    return out;
  };

  let SV_SUB = "status", SV_ITEM = null;
  const SV_ROW2_START = "longtail";
  { const q = new URLSearchParams(location.search).get("sub"); if (q) SV_SUB = q; }   // ?sub=revs 처럼 하위 탭 바로 열기  // 2행: 맥락 벡터 맵(롱테일 지도)부터
  const SUBS = [["core", "핵심 요약"], ["cgloss", "핵심 용어"], ["flow", "흐름 다이어그램"], ["status", "진행 현황"], ["explain", "항목별 설명"], ["compare", "롱테일 방법 비교"], ["axes", "두 축 (Surprise·위험도)"], ["longtail", "롱테일 지도"], ["srw", "SRW 가중치 (정리)"], ["region", "영역 맵"], ["dr", "판단 관련성"], ["evov", "기대 위반 · 결과 한눈에"], ["evrep", "기대 위반 · 최종 보고서"], ["ev", "기대 위반 · eval3"], ["evml", "기대 위반 · ML 설명"], ["evcode", "기대 위반 · 코드 설명"], ["evrev", "기대 위반 · 사람 검토 (참고)"], ["refav", "RefAV 외부 확인 (설계)"], ["mined", "걸러낸 데이터 분석 (설계)"], ["du", "하류 효용 (설계)"], ["repur", "용도 전환 (c안)"], ["simv", "시뮬레이터 검증 (설계)"], ["cam", "카메라 파일럿 (설계)"], ["revs", "검토 화면"], ["gloss", "용어"]];
  function vSurprise(d) {
    const v = d.surprise_v2;
    if (!v) return empty("configs/surprise_v2_tracker.yaml 없음");
    const btn = ([k, l]) => `<button type="button" role="tab" data-sub="${k}" aria-selected="${k === SV_SUB}">${l}</button>`;
    const cut = SUBS.findIndex(([k]) => k === SV_ROW2_START);
    const nav = `<div class="subnav2">
      <div class="subnav" role="tablist" aria-label="Surprise 개선 하위 탭 1"><span class="subnav-lab">Surprise 개선</span>${SUBS.slice(0, cut).map(btn).join("")}</div>
      <div class="subnav" role="tablist" aria-label="Surprise 개선 하위 탭 2"><span class="subnav-lab">맥락 벡터 맵 · 기대 위반 축</span>${SUBS.slice(cut).map(btn).join("")}</div></div>`;
    return nav + SUBS.map(([k]) => `<div class="svsub" data-sub="${k}" ${k === SV_SUB ? "" : "hidden"}>${k === "core" ? vSvCore(v) : k === "cgloss" ? vSvCoreGloss(v) : k === "flow" ? vSvFlow(v) : k === "status" ? vSvStatus(v) : k === "explain" ? vSvExplain(v) : k === "compare" ? vSvCompare(v) : k === "axes" ? vSvAxes(v) : k === "srw" ? vSvSrw(v) : k === "region" ? vSvRegion(v) : k === "dr" ? vSvDr(v) : k === "evov" ? vSvEvOv(v) : k === "evrep" ? vSvEvRep(v) : k === "ev" ? vSvEv(v) : k === "evml" ? vSvEvMl(v) : k === "evcode" ? vSvEvCode(v) : k === "evrev" ? vSvEvRev(v) : k === "refav" ? vSvRefav(v) : k === "mined" ? vSvMined(v) : k === "du" ? vSvDu(v) : k === "repur" ? vSvRepur(v) : k === "simv" ? vSvSimv(v) : k === "cam" ? vSvCam(v) : k === "revs" ? vSvRevs(v) : k === "gloss" ? vSvGloss(v) : vSvLongtail(v)}</div>`).join("");
  }

  function svDetail(v, id) {
    const it = (v.items || []).find((x) => x.id === id) || {}, e = (v.explain || {})[id];
    if (!e) return empty("설명 없음");
    const li = (a) => `<ul>${(a || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>`;
    return `<div class="det"><h2>${esc(id)}. ${esc(e.title)}</h2>
      <div class="sub">${esc(e.area)} · 중요도 ${it.rank ?? "—"}위 · ${it.in_plan ? "11절 3일안에 포함" : "11절 3일안에서 제외"} · ${chip(it.status || "planned")}</div>
      <div class="blk"><h4>지금</h4><p>${esc(e.now)}</p></div>
      <div class="blk"><h4>근거</h4>${li(e.evidence)}</div>
      <div class="blk"><h4>제안</h4>${li(e.proposal)}</div>
      <div class="blk"><h4>실험 결과 (2026-12-15 개발 세트)</h4><div class="res">${it.result ? esc(it.result) : "아직 실험하지 않음"}</div></div></div>`;
  }
  function vSvExplain(v) {
    const it = (v.items || []).slice().sort((a, b) => a.rank - b.rank);
    if (!SV_ITEM && it.length) SV_ITEM = it[0].id;
    const list = `<div class="ilist" role="listbox" aria-label="개선 항목">${it.map((x) => `<button type="button" data-item="${esc(x.id)}" aria-current="${x.id === SV_ITEM}"><span class="rk">${x.rank}</span><span class="nm"><b>${esc(x.id)}</b> ${esc(x.name)}</span>${chip(x.status)}</button>`).join("")}</div>`;
    return `<div class="md"><div class="card"><h3>개선 항목 (중요도 순)</h3><p class="note">항목을 누르면 지금 상태, 근거, 제안, 실험 결과를 봅니다.</p>${list}</div>
      <div class="card sv-detail">${svDetail(v, SV_ITEM)}</div></div>`;
  }
  function vSvCompare(v) {
    const c = v.comparison;
    if (!c) return empty("configs/surprise_v2_explain.yaml 없음");
    const mt = table([{ h: "계열", f: (r) => `<b>${esc(r.family)}</b>` }, { h: "롱테일 정의", f: (r) => esc(r.def) }, { h: "가중 방식", f: (r) => esc(r.how) }, { h: "대표 예 (인용 확인 보류)", f: (r) => esc(r.ex) }, { h: "한계", f: (r) => esc(r.limit) }], c.methods || []);
    const pt = table([{ h: "계열의 요소", f: (r) => `<b>${esc(r.family)}</b>` }, { h: "받아들인 부분", f: (r) => esc(r.took) }, { h: "다르게 처리한 부분", f: (r) => esc(r.diff) }], c.position || []);
    const lt = table([{ h: "항목", f: (r) => `<b>${esc(r.item)}</b>` }, { h: "업계", f: (r) => esc(r.industry) }, { h: "이 연구", f: (r) => esc(r.ours) }], c.limits || []);
    const dl = `<div class="dlist">${(c.diffs || []).map((x, i) => `<div class="d"><b><span class="n">${i + 1}</span>${esc(x.title)}</b><p>${esc(x.body)}</p></div>`).join("")}</div>`;
    return `<div class="grid">
      <div class="callout">${esc(c.headline)}</div>
      <div class="notice">⚠ ${esc(c.hold)}</div>
      <div class="card"><h3>비교의 전제: 개선안을 모두 적용한 공식</h3><p class="note">${esc(c.assumption)}</p><div class="formula">${esc(c.formula)}</div></div>
      ${card("업계·학계의 롱테일 가중 방법", "엣지 케이스·롱테일에 가중치를 주는 8개 계열", mt)}
      ${card("개선 공식의 위치", "각 계열에서 받아들인 것과 다르게 처리한 것", pt)}
      <div class="card"><h3>차별점 7가지</h3><p class="note">핵심: "드문가"가 아니라 "무엇이 예상을 어겼는가"를 원인별로 잰다</p>${dl}</div>
      ${card("업계 방식이 앞서는 점 (한계)", "규모, 센서 수준의 롱테일, 학습된 표현은 업계 방식이 앞선다", lt)}
      <div class="card"><h3>정리</h3><p style="margin:0;font-size:14px">${esc(c.summary)}</p></div></div>`;
  }

  function vSvStatus(v) {
    const it = v.items || [], cnt = (s) => it.filter((x) => (Array.isArray(s) ? s.includes(x.status) : x.status === s)).length;
    const openDec = (v.decisions || []).filter((x) => x.status === "open").length;
    const st = v.steps || [], sd = st.filter((x) => x.status === "done").length;
    const b = v.bench || {};
    const kpis = `<div class="kpis">
      <div class="kpi"><div class="l">개선 항목</div><div class="v">${it.length}</div><div class="s">채택 후보 ${cnt(["adopted", "candidate"])} · 부분 ${cnt("partial")} · 기각 ${cnt("rejected")} · 진행 예정 ${cnt(["next", "planned", "running"])} · 보류 ${cnt("deferred")}</div></div>
      <div class="kpi"><div class="l">진행 단계</div><div class="v">${sd} / ${st.length}</div><div class="s">${esc(v.plan || "")}</div></div>
      <div class="kpi"><div class="l">결정 필요</div><div class="v">${openDec}</div><div class="s">아래 체크 목록 참고</div></div>
      <div class="kpi"><div class="l">주 잣대 E1</div><div class="v">${pct(b.e1_rate)}</div><div class="s">개발 클립 ${b.n_clips ?? "—"}개 · 사건 ${b.e1_events ?? "—"}개</div></div></div>`;

    const FIL = [["all", "전체"], ["cand", "채택 후보·부분"], ["rejected", "기각"], ["todo", "진행 예정"], ["deferred", "보류"]];
    const match = (k, s) => k === "all" || (k === "cand" && ["adopted", "candidate", "partial"].includes(s)) || (k === "todo" && ["next", "planned", "running"].includes(s)) || k === s;
    const itemTable = (k) => table([{ h: "순위", n: 1, f: (r) => r.rank }, { h: "항목", f: (r) => `<b>${esc(r.id)}</b> ${esc(r.name)}` }, { h: "11절", f: (r) => (r.in_plan ? "포함" : "—") },
      { h: "상태", f: (r) => chip(r.status) }, { h: "결과·근거", f: (r) => esc(r.result || "") }], it.filter((r) => match(k, r.status)));
    const items = `<div class="card"><h3>개선 항목 23가지 (중요도 순)</h3><p class="note">상태는 configs/surprise_v2_tracker.yaml, 근거 수치는 data/runs/surprise_v2/decisions.csv</p>
      <div class="filters svfilters" role="group" aria-label="상태 필터">${FIL.map(([k, l], i) => `<button type="button" data-f="${k}" aria-pressed="${i === 0}">${l}</button>`).join("")}</div><div class="sv-items">${itemTable("all")}</div></div>`;

    const days = [...new Set(st.map((x) => x.day))];
    const STP = { done: "pass", next: "partial", running: "partial", planned: "pending" };
    const steps = `<div class="card stages"><h3>진행 단계</h3>${days.map((dd) => `<h4>${esc(dd)}</h4>` + st.filter((x) => x.day === dd).map((x) =>
      `<div class="stage"><span class="st ${STP[x.status] || "pending"}" aria-hidden="true">${ST[STP[x.status] || "pending"][0]}</span><div><div class="t">${esc(x.name)} ${chip(x.status)}</div></div></div>`).join("")).join("")}</div>`;

    const decs = `<div class="card"><h3>결정 지점: 체크 목록과 기준</h3><p class="note">체크 표시는 추적 파일 기준. 직접 누른 체크는 이 브라우저에만 저장된다.</p>
      ${(v.decisions || []).map((x) => { const [cls, lab] = DST[x.status] || ["pending", x.status];
        return `<div class="dec ${x.status === "open" ? "open" : ""}"><div class="dh">${pill(cls, lab)}<b>${esc(x.id)} · ${esc(x.title)}</b>${x.blocking ? `<span class="chip">작업 멈춤</span>` : ""}</div>
          <div class="meta">${esc(x.when || "")}${x.outcome ? " — " + esc(x.outcome) : ""}</div>
          ${(x.criteria || []).map((c, i) => `<label><input type="checkbox" data-k="sv2:${esc(x.id)}:${i}" ${c.checked ? "checked" : ""}><span>${esc(c.text)}${c.note ? ` <span class="cn">(${esc(c.note)})</span>` : ""}</span></label>`).join("")}</div>`; }).join("")}</div>`;

    const pr = pairRows(v.paired || [], "delta");
    const prT = table([{ h: "비교", f: (r) => esc(r.label) }, { h: "뜻", f: (r) => esc(r.note) }, { h: "세트", f: (r) => PART[r.part] }, { h: "D1 배율 차이 [95% CI]", n: 1, f: (r) => `${sg(r.delta, 2)} [${sg(r.lo, 2)}, ${sg(r.hi, 2)}]` }], v.paired || []);
    const au = (v.object_auc || []).slice().sort((a, b) => a.auc - b.auc).map((r) => ({ ...r, label: r.score, est: r.auc }));
    const auR = pairRows(au.map((r) => ({ ...r })), "auc");
    const auT = table([{ h: "점수", f: (r) => esc(r.score) }, { h: "세트", f: (r) => PART[r.part] }, { h: "AUC [95% CI]", n: 1, f: (r) => `${f(r.auc)} [${f(r.lo, 2)}, ${f(r.hi, 2)}]` }, { h: "샘플 / 사건", n: 1, f: (r) => `${r.n.toLocaleString()} / ${r.pos}` }], v.object_auc || []);
    const bl = v.baseline || [];
    const bkeys = [...new Set(bl.map((r) => r.score))];
    const cell = (s, p, m) => { const r = bl.find((z) => z.score === s && z.part === p && z.metric === m); return r ? `${f(r.est, 2)} <span style="color:var(--text-3)">[${f(r.lo, 2)}, ${f(r.hi, 2)}]</span>` : "—"; };
    const blT = table([{ h: "점수", f: (s) => esc(s) }, { h: "D1 선택", n: 1, f: (s) => cell(s, "select", "D1_lift") }, { h: "D1 점검", n: 1, f: (s) => cell(s, "check", "D1_lift") },
      { h: "D3 선택", n: 1, f: (s) => cell(s, "select", "D3_pcorr_prox") }, { h: "E2 선택", n: 1, f: (s) => cell(s, "select", "E2_lift") }], bkeys);
    const finds = `<div class="row2">${card("짝 비교: 상위 20% E1 배율 차이", "0보다 크면 앞쪽 점수가 낫다. 같은 로그 재표본으로 계산한 차이", ciPlot(pr, { lo: Math.min(-2, ...pr.map((r) => r.lo)), hi: Math.max(1, ...pr.map((r) => r.hi)), ref: 0, unit: "", label: "D1 배율 차이" }), prT)}
      ${card("객체 단위: 사건을 일으킬 객체 고르기 (AUC)", "t0에 ego 15 m 안 객체 중 3초 안에 E1 사건을 일으키는 객체. 0.5 = 무작위. '사후' 점수는 미래 움직임을 보므로 일부 순환", ciPlot(auR, { lo: 0.3, hi: 1, ref: 0.5, unit: "", label: "AUC" }), auT)}</div>
      ${card("기준선 (공통 잣대)", "D1 상위 20% E1 배율 · D3 근접도와 객체 수를 통제한 편상관 · E2 미니 폐루프 사건 배율. 근접도만으로 D1 3.25: E1이 ego 근접을 포함하는 순환", blT)}`;
    const lg = v.log || [];
    const logT = lg.length ? table([{ h: "날짜", f: (r) => esc(r.date) }, { h: "항목", f: (r) => `<b>${esc(r.item)}</b>` }, { h: "결정", f: (r) => esc(r.decision) }, { h: "근거", f: (r) => esc(r.reason) }], lg) : empty();
    return `<div class="grid">${kpis}<div class="grid ov">${steps}${items}</div>${decs}
      <h3 style="margin:8px 0 0;font-size:16px">탐색 결과</h3>${finds}${card("결정 기록", "data/runs/surprise_v2/decisions.csv", logT)}</div>`;
  }

  /* 두 축: Surprise(맥락 항·단서 항) vs 위험도(거리·TTC·사건) */
  let AX_TYPE = "all", AX_COMBO = "sum";
  const AX_T = { all: "전체", vehicle: "차량", pedestrian: "보행자" };
  const AX_C = { ctx: "맥락 항만", cue: "단서 항만", sum: "두 항 평균", max: "둘 중 큰 값", min: "둘 다 (작은 값)", diff: "맥락 − 단서", js: "두 예측 불일치 (JS)", rel_w: "위험도 rel_w (기준)" };
  const AX_M = { retro: "사후", online: "실시간", risk: "위험도" };
  const AX_CELL_DESC = { "평범": "두 항 모두 낮음", "맥락 위반": "맥락 항만 높음", "단서 위반": "단서 항만 높음", "롱테일": "두 항 모두 높음" };

  function axPlot(rows, key, label) {
    const W = 560, rowH = 24, T = 8, L = 190, R = 16, H = T + rows.length * rowH + 34, lo = 0.2, hi = 1;
    const x = lin(lo, hi, L, W - R);
    let s = `<svg viewBox="0 0 ${W} ${H}" style="max-width:${Math.round(W * 1.3)}px" role="img" aria-label="${esc(label)}">`;
    ticks(lo, hi, 4).forEach((t) => (s += `<line class="gl" x1="${x(t)}" x2="${x(t)}" y1="${T}" y2="${H - 28}"/><text x="${x(t)}" y="${H - 14}" text-anchor="middle">${t}</text>`));
    s += `<line x1="${x(0.5)}" x2="${x(0.5)}" y1="${T}" y2="${H - 28}" stroke="var(--text-2)" stroke-width="1" stroke-dasharray="3 3"/>`;
    const ref = rows.find((r) => r.mode === "risk");
    if (ref) s += `<line x1="${x(ref[key])}" x2="${x(ref[key])}" y1="${T}" y2="${H - 28}" stroke="var(--text-2)" stroke-width="1"/>`;
    let last = null;
    rows.forEach((r, i) => {
      const cy = T + i * rowH + rowH / 2, col = r.mode === "retro" ? "var(--series-1)" : r.mode === "online" ? "var(--series-2)" : "var(--text-2)";
      const cl = (v) => Math.max(lo, Math.min(hi, v));
      if (r.combo !== last) s += `<text x="0" y="${cy + 4}" style="fill:var(--text)">${esc(AX_C[r.combo] || r.combo)}</text>`;
      last = r.combo;
      s += `<line x1="${x(cl(r[key + "_lo"]))}" x2="${x(cl(r[key + "_hi"]))}" y1="${cy}" y2="${cy}" stroke="${col}" stroke-width="2" stroke-linecap="round"/>`;
      s += `<circle cx="${x(cl(r[key]))}" cy="${cy}" r="4.5" fill="${col}" stroke="var(--surface)" stroke-width="2"/>`;
      s += `<rect x="0" y="${cy - rowH / 2}" width="${W}" height="${rowH}" fill="transparent" data-tip="<b>${esc(AX_C[r.combo] || r.combo)}</b> · ${AX_M[r.mode]}<br>AUC ${f(r[key], 3)} [${f(r[key + "_lo"], 3)}, ${f(r[key + "_hi"], 3)}]<br>양성 ${r["n_" + key.slice(4)]} / ego 근처 ${r.n_near}"/>`;
    });
    s += `<text x="${(L + W - R) / 2}" y="${H - 1}" text-anchor="middle">${esc(label)}</text>`;
    return `<div class="legend"><span><i style="background:var(--series-1)"></i>사후 (실제 행동 사용)</span><span><i style="background:var(--series-2)"></i>실시간 (미래 안 봄)</span><span><i style="background:var(--text-2)"></i>위험도 rel_w (기준선, 세로 실선)</span><span>점선: 0.5 = 무작위</span></div>` + s + "</svg>";
  }
  function axGrid(cells, rowsLab, colsLab, pick, tipf) {
    const mx = Math.max(...cells.map((c) => c.e1_obj || 0), 1e-9);
    const box = (c) => {
      if (!c) return `<div class="axc">—</div>`;
      const a = Math.round(8 + 50 * (c.e1_obj || 0) / mx);
      return `<div class="axc" style="background:color-mix(in srgb, var(--series-1) ${a}%, var(--surface))" data-tip="${tipf(c)}">
        <div class="t">${esc(c.label)}</div><div class="v">${pct(c.share)}</div>
        <div class="s">${c.risk_now_high != null ? `지금 위험 높음 ${pct(c.risk_now_high)}<br>` : ""}결과 근접 ${pct(c.near_out)}<br>E1 ${pct(c.e1_obj, 2)}</div></div>`;
    };
    return `<div class="axg"><div></div>${colsLab.map((x) => `<div class="axh">${esc(x)}</div>`).join("")}
      ${rowsLab.map((rl, i) => `<div class="axh r">${esc(rl)}</div>${colsLab.map((_, j) => box(pick(i, j))).join("")}`).join("")}</div>`;
  }
  function vSvAxes(v) {
    const a = v.axes;
    if (!a) return empty("data/runs/surprise_v2/surprise_risk/ 없음 — scripts/38_surprise_risk.py 실행");
    const t = AX_TYPE;
    const fl = `<div class="axfilters filters">${Object.entries(AX_T).map(([k, l]) => `<button type="button" data-t="${k}" aria-pressed="${k === t}">${l}</button>`).join("")}</div>`;
    const cr = a.combo.filter((r) => r.agent_type === t);
    const order = ["ctx", "cue", "sum", "max", "min", "diff", "js", "rel_w"];
    const rows = order.flatMap((c) => cr.filter((r) => r.combo === c && !(c === "js" && r.mode === "online")));
    const ctab = table([{ h: "결합", f: (r) => `<b>${esc(AX_C[r.combo])}</b>` }, { h: "구분", f: (r) => AX_M[r.mode] },
      { h: "ρ (rel_w)", n: 1, f: (r) => f(r.rho_rel_w, 3) },
      { h: "결과 근접 AUC [95%]", n: 1, f: (r) => `${f(r.auc_near_out, 3)} [${f(r.auc_near_out_lo, 3)}, ${f(r.auc_near_out_hi, 3)}]` },
      { h: "E1 AUC [95%]", n: 1, f: (r) => `${f(r.auc_e1_obj, 3)} [${f(r.auc_e1_obj_lo, 3)}, ${f(r.auc_e1_obj_hi, 3)}]` }], rows);
    // 독립성: 상관 막대
    const rho = rows.filter((r) => r.mode !== "risk");
    const rhoTab = table([{ h: "결합", f: (r) => esc(AX_C[r.combo]) }, { h: "구분", f: (r) => AX_M[r.mode] }, { h: "Spearman ρ (Surprise, rel_w)", n: 1, f: (r) => f(r.rho_rel_w, 3) }], rho);
    const maxRho = Math.max(...rho.map((r) => Math.abs(r.rho_rel_w)));
    // 2×2 칸
    const typeCells = (mode) => {
      const src = t === "all" ? null : a.cells.filter((c) => c.mode === mode && c.agent_type === t);
      let cells;
      if (src) cells = src;
      else {  // 전체 = 유형 합산 (가중 평균)
        const g = {}; a.cells.filter((c) => c.mode === mode).forEach((c) => { const k = c.cell; g[k] = g[k] || { cell: k, n: 0, rh: 0, no: 0, e1: 0 }; g[k].n += c.n; g[k].rh += c.risk_now_high * c.n; g[k].no += c.near_out * c.n; g[k].e1 += c.e1_obj * c.n; });
        const N = Object.values(g).reduce((s, x) => s + x.n, 0);
        cells = Object.values(g).map((x) => ({ cell: x.cell, n: x.n, share: x.n / N, risk_now_high: x.rh / x.n, near_out: x.no / x.n, e1_obj: x.e1 / x.n }));
      }
      return cells.map((c) => ({ ...c, label: c.cell }));
    };
    const cellGrid = (mode) => {
      const cs = typeCells(mode), by = (k) => cs.find((c) => c.cell === k);
      const lay = [["단서 위반", "롱테일"], ["평범", "맥락 위반"]];
      return axGrid(cs, ["단서 항 높음", "단서 항 낮음"], ["맥락 항 낮음", "맥락 항 높음"], (i, j) => by(lay[i][j]),
        (c) => `<b>${esc(c.cell)}</b> (${esc(AX_CELL_DESC[c.cell])})<br>샘플 ${c.n.toLocaleString()} · ${pct(c.share)}<br>지금 위험 높음 ${pct(c.risk_now_high)} · 결과 근접 ${pct(c.near_out)} · E1 ${pct(c.e1_obj, 2)}`);
    };
    // 두 축 지도
    const combos = ["ctx", "cue", "sum", "max", "min", "diff", "js"];
    const cf = `<div class="axcombo filters">${combos.map((k) => `<button type="button" data-c="${k}" aria-pressed="${k === AX_COMBO}">${esc(AX_C[k])}</button>`).join("")}</div>`;
    const mapGrid = (mode) => {
      const m = a.map.filter((r) => r.mode === mode && r.combo === AX_COMBO && r.agent_type === t).map((r) => ({ ...r, label: `Surprise ${r.surprise} · 위험 ${r.risk_now}` }));
      const by = (s, r) => m.find((x) => x.surprise === s && x.risk_now === r);
      return axGrid(m, ["Surprise 높음", "Surprise 낮음"], ["지금 위험 낮음", "지금 위험 높음"], (i, j) => by(i ? "낮음" : "높음", j ? "높음" : "낮음"),
        (c) => `<b>${esc(c.label)}</b><br>샘플 ${c.n.toLocaleString()} · ${pct(c.share)}<br>결과 근접 ${pct(c.near_out)} · E1 ${pct(c.e1_obj, 2)}`);
    };
    return `<div class="grid">
      <div class="callout">Surprise와 위험도는 서로 다른 축이다. Surprise는 맥락 항(사전확률)과 단서 항(동작)만으로, 위험도는 ego와의 거리·TTC·사건만으로 계산한다. 2026-12-15 개발 세트 탐색 결과이며, 확인 실험이 아니다.</div>
      ${fl}
      ${card("두 축은 독립인가", `Surprise 조합과 지금 위험도(rel_w)의 Spearman 상관. 가장 큰 |ρ| = <b>${f(maxRho, 3)}</b> — 0에 가까울수록 두 축이 다른 것을 잰다.`, `<div class="mono" style="white-space:normal">${rho.map((r) => `${esc(AX_C[r.combo])} (${AX_M[r.mode]}) <b>${f(r.rho_rel_w, 3)}</b>`).join(" · ")}</div>`, rhoTab)}
      <div class="row2">
        ${card("결과 근접을 맞히는가", "ego 15 m 안 객체 중 3초 안에 간격 5 m 미만 또는 TTC 3초 미만이 되는 객체를 고르는 AUC. 위험도가 맞혀야 하는 질문.", axPlot(rows, "auc_near_out", "AUC (결과 근접)"), ctab)}
        ${card("E1 사건을 맞히는가", "ego 15 m 안 객체 중 급기동 후 근접(E1)을 일으키는 객체를 고르는 AUC. 사후 항은 E1과 같은 미래 행동을 쓰므로 일부 순환.", axPlot(rows, "auc_e1_obj", "AUC (E1)"), ctab)}
      </div>
      <div class="row2">
        ${card("Surprise 2×2 칸 — 사후", "맥락 항 × 단서 항 (유형별 상위 10% = 높음). 칸 숫자는 샘플 비율, 색이 진할수록 E1 비율이 높다.", cellGrid("retro"))}
        ${card("Surprise 2×2 칸 — 실시간", "맥락 항 = KL(P_cue‖P_prior), 단서 항 = H(P_cue). 미래를 보지 않는다.", cellGrid("online"))}
      </div>
      <div class="card"><h3>두 축 지도: Surprise 높음/낮음 × 지금 위험 높음/낮음</h3>
        <p class="note">Surprise 높음 = 선택한 결합의 유형별 상위 10%, 지금 위험 높음 = 간격 5 m 미만 또는 TTC 3초 미만. 'Surprise 높음 · 위험 낮음' 칸이 위험 지표로는 보이지 않는 예상 밖 객체다.</p>
        ${cf}<div class="row2"><div><h4 class="axsub">사후</h4>${mapGrid("retro")}</div><div><h4 class="axsub">실시간</h4>${mapGrid("online")}</div></div></div>
      <div class="card"><h3>읽는 법</h3><p class="note">코드 src/nursurp/v2/surprise_risk.py · 실행 scripts/38_surprise_risk.py · 출력 data/runs/surprise_v2/surprise_risk/ · 결과 요약 reports/surprise_v2_results.md 마지막 절</p></div>
    </div>`;
  }
  const rerenderAxes = (root) => {
    const el = root.querySelector('.svsub[data-sub="axes"]');
    el.innerHTML = vSvAxes(DATA.surprise_v2); bindTips(el); bindToggles(el); bindAxes(root);
  };
  function bindAxes(root) {
    root.querySelectorAll(".axfilters button").forEach((b) => b.addEventListener("click", () => { AX_TYPE = b.dataset.t; rerenderAxes(root); }));
    root.querySelectorAll(".axcombo button").forEach((b) => b.addEventListener("click", () => { AX_COMBO = b.dataset.c; rerenderAxes(root); }));
  }


  /* 롱테일 지도 (0단계): 축별 롱테일 영역 × 점수 벡터, 위험 관계도 */
  let LT_AX = "cue", LT_KIND = "base";
  const LT_N = { ctx: "맥락 항", cue: "단서 항", joint: "결합 항" };
  const LT_Y = { veh: ["정지", "유지", "좌회전", "우회전"], ped: ["정지", "유지", "방향 전환", "횡단 시작"] };
  const LT_L = { L1: "강함 95~99%", L2: "극단 99%+", "L*": "단계 병합" };
  const ltRegion = (r) => { const [l, t, y] = r.split("|"); return `${LT_L[l] || l} · ${t === "veh" ? "차량" : "보행자"} · ${LT_Y[t][+y.slice(1)]}`; };
  const ltCluster = (r) => {
    const ys = [0, 1, 2, 3].map((k) => r["y" + k]); const k = ys.indexOf(Math.max(...ys));
    const veh = r.vehicle_share >= 0.5, nm = (veh ? LT_Y.veh : LT_Y.ped)[k];
    return `군집 ${r.cluster} · ${veh ? "차량" : "보행자"} ${pct(veh ? r.vehicle_share : 1 - r.vehicle_share, 0)} · ${nm} ${pct(ys[k], 0)}`;
  };
  const okChip = (ok, yes, no) => `<span class="chip ${ok ? "adopted" : "rejected"}">${esc(ok ? yes : no)}</span>`;

  function ltHeat(grid, ax) {
    const g = grid.filter((r) => r.axis === ax), W = 520, H = 250, L = 46, B = 34, T = 6, R = 8;
    const cw = (W - L - R) / 20, ch = (H - T - B) / 10, col = {};
    const row = {}; let N = 0;
    g.forEach((r) => { col[r.x_bin] = (col[r.x_bin] || 0) + r.n; row[r.r_bin] = (row[r.r_bin] || 0) + r.n; N += r.n; });
    let s = `<svg viewBox="0 0 ${W} ${H}" style="max-width:${W * 1.3}px" role="img" aria-label="축 분위 × 위험 분위 밀도">`;
    g.forEach((r) => {
      const lift = (r.n / col[r.x_bin]) / (row[r.r_bin] / N), x = L + r.x_bin * cw, y = T + (9 - r.r_bin) * ch;
      const c = lift >= 1 ? `color-mix(in srgb, var(--series-2) ${Math.min(90, Math.round((lift - 1) * 120))}%, var(--line))` : `color-mix(in srgb, var(--series-1) ${Math.min(90, Math.round((1 - lift) * 120))}%, var(--line))`;
      s += `<rect x="${x + 1}" y="${y + 1}" width="${cw - 2}" height="${ch - 2}" rx="2" fill="${c}" data-tip="<b>${LT_N[ax]} 분위 ${r.x_bin * 5}~${r.x_bin * 5 + 5}%</b><br>위험(rel_w) 분위 ${r.r_bin * 10}~${r.r_bin * 10 + 10}%<br>샘플 ${r.n.toLocaleString()} · 기대 대비 ${f(lift, 2)}배"/>`;
    });
    [0, 25, 50, 75, 100].forEach((t) => (s += `<text x="${L + (t / 5) * cw}" y="${H - B + 14}" text-anchor="middle">${t}</text>`));
    s += `<text x="${(L + W - R) / 2}" y="${H - 3}" text-anchor="middle">${LT_N[ax]} 분위 (%) — 점선 오른쪽 한 칸(95~100%)이 롱테일</text>`;
    s += `<text x="${L - 6}" y="${T + 10}" text-anchor="end">위험 높음</text><text x="${L - 6}" y="${H - B - 2}" text-anchor="end">낮음</text>`;
    s += `<line x1="${L + 19 * cw}" x2="${L + 19 * cw}" y1="${T}" y2="${H - B}" stroke="var(--text)" stroke-dasharray="3 3"/>`;
    return `<div class="legend"><span><i style="background:var(--series-2)"></i>기대보다 많음</span><span><i style="background:var(--line)"></i>기대 수준 (독립)</span><span><i style="background:var(--series-1)"></i>기대보다 적음</span></div>` + s + "</svg>";
  }
  function ltCurve(curve, ax) {
    const c = curve.filter((r) => r.axis === ax).sort((a, b) => a.x_bin - b.x_bin), W = 520, H = 200, L = 46, B = 34, T = 8, R = 10;
    const hi = Math.max(0.2, ...c.map((r) => r.risk_now_high)), x = lin(0, 19, L, W - R), y = lin(0, hi, H - B, T);
    let s = `<svg viewBox="0 0 ${W} ${H}" style="max-width:${W * 1.3}px" role="img" aria-label="축 분위별 지금 위험 높음 비율">`;
    ticks(0, hi, 4).forEach((t) => (s += `<line class="gl" x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}"/><text x="${L - 6}" y="${y(t) + 4}" text-anchor="end">${(t * 100).toFixed(0)}%</text>`));
    s += `<path d="${c.map((r, i) => `${i ? "L" : "M"}${x(r.x_bin)},${y(r.risk_now_high)}`).join("")}" fill="none" stroke="var(--series-1)" stroke-width="2"/>`;
    c.forEach((r) => (s += `<circle cx="${x(r.x_bin)}" cy="${y(r.risk_now_high)}" r="4" fill="var(--series-1)" stroke="var(--surface)" stroke-width="2"/><rect x="${x(r.x_bin) - 11}" y="${T}" width="22" height="${H - B - T}" fill="transparent" data-tip="<b>분위 ${r.x_bin * 5}~${r.x_bin * 5 + 5}%</b><br>지금 위험 높음 ${pct(r.risk_now_high)}<br>결과 근접 ${pct(r.near_out)} · E1 ${pct(r.e1_obj, 2)}<br>샘플 ${r.n.toLocaleString()}"/>`));
    [0, 25, 50, 75, 100].forEach((t) => (s += `<text x="${x(t / 5 - (t === 100 ? 1 : 0))}" y="${H - B + 14}" text-anchor="middle">${t}</text>`));
    s += `<text x="${(L + W - R) / 2}" y="${H - 3}" text-anchor="middle">${LT_N[ax]} 분위 (%)</text>`;
    return s + "</svg>";
  }
  function ltLambda(td) {
    const rows = [];
    ["ctx", "cue", "joint"].forEach((ax) => {
      td.filter((r) => r.axis === ax && r.mode === "사후" && r.subset === "전체").sort((a, b) => b.q - a.q).forEach((r, i) => rows.push({ ...r, label: `${LT_N[ax]} · 상위 ${r.q * 100}%`, grp: i === 0 }));
      td.filter((r) => r.axis === ax && r.q === 0.1 && (r.subset !== "전체" || r.mode === "실시간")).forEach((r) => rows.push({ ...r, label: `   ${r.mode === "실시간" ? "실시간" : r.subset} (10%)`, sub: true }));
    });
    const W = 560, rowH = 20, T = 6, L = 200, R = 14, H = T + rows.length * rowH + 32, lo = 0.25, hi = 2.5, x = lin(lo, hi, L, W - R);
    let s = `<svg viewBox="0 0 ${W} ${H}" style="max-width:${W * 1.3}px" role="img" aria-label="꼬리 의존성">`;
    [0.5, 1, 1.5, 2, 2.5].forEach((t) => (s += `<line class="gl" x1="${x(t)}" x2="${x(t)}" y1="${T}" y2="${H - 26}"/><text x="${x(t)}" y="${H - 12}" text-anchor="middle">${t}</text>`));
    s += `<line x1="${x(1)}" x2="${x(1)}" y1="${T}" y2="${H - 26}" stroke="var(--text-2)" stroke-dasharray="3 3"/>`;
    rows.forEach((r, i) => {
      const cy = T + i * rowH + rowH / 2, cl = (v) => Math.max(lo, Math.min(hi, v)), col = r.sub ? "var(--series-2)" : "var(--series-1)";
      s += `<text x="0" y="${cy + 4}" style="fill:${r.sub ? "var(--text-2)" : "var(--text)"}">${esc(r.label)}</text>`;
      if (r.lo != null) s += `<line x1="${x(cl(r.lo))}" x2="${x(cl(r.hi))}" y1="${cy}" y2="${cy}" stroke="${col}" stroke-width="2" stroke-linecap="round"/>`;
      s += `<circle cx="${x(cl(r.lambda))}" cy="${cy}" r="4" fill="${col}" stroke="var(--surface)" stroke-width="2"/><rect x="0" y="${cy - rowH / 2}" width="${W}" height="${rowH}" fill="transparent" data-tip="<b>${esc(r.label.trim())}</b><br>λ ${f(r.lambda, 2)}${r.lo != null ? ` [${f(r.lo, 2)}, ${f(r.hi, 2)}]` : ""}"/>`;
    });
    s += `<text x="${(L + W - R) / 2}" y="${H - 1}" text-anchor="middle">λ = P(위험 상위 q | 축 상위 q) / P(위험 상위 q) — 점선 1 = 독립</text>`;
    return `<div class="legend"><span><i style="background:var(--series-1)"></i>전체 (q = 10, 5, 1%)</span><span><i style="background:var(--series-2)"></i>유형·도시·실시간 (q = 10%)</span></div>` + s + "</svg>";
  }
  const SRW_H = { planner: "플래너 (미니 폐루프 사건, W)", predict: "예측 (등속 FDE, w)", robust: "견고성 (CTRV FDE, w)" };
  const LVN = (x) => (x === "L0" ? "평범" : x === "L1" ? "약함" : String(x).startsWith("T") ? `롱테일 군집 ${String(x).slice(1)}` : x);
  function vSvSrw(v) {
    const S = v.srw;
    if (!S) return empty("data/runs/surprise_v2/srw/ 없음 — scripts/44_srw_fit.py 실행");
    const ci = (x, lo, hi, d = 1) => `${pct(x, d)} <span class="muted">[${pct(lo, d)}, ${pct(hi, d)}]</span>`;
    const vt = table([{ h: "헤드", f: (r) => `<b>${SRW_H[r.head]}</b>` },
      { h: "V1 맵 안정성", f: (r) => `${okChip(r.V1_pass, "통과", "불통과")} ${f(r.V1_rank_corr, 2)}` },
      { h: "V2 맥락 축", f: (r) => `${okChip(r.V2_ctx_pass, "필요", "불필요")} ${pct(r.V2_ctx_inc)}` },
      { h: "V2 단서 축", f: (r) => `${okChip(r.V2_cue_pass, "필요", "불필요")} ${pct(r.V2_cue_inc)}` },
      { h: "V3 상호작용", f: (r) => `${okChip(r.V3_pass, "필요", "불필요")} ${pct(r.V3_inter_inc)}` },
      { h: "위험만 대비 이득", n: 1, f: (r) => pct(r.surprise_vs_risk_only) },
      { h: "V5 도시 간", f: (r) => `${okChip(r.V5_pass, "통과", "불통과")} ${f(r.V5_rank_corr, 2)}` },
      { h: "V6 실시간/사후", f: (r) => `${okChip(r.V6_pass, "통과", "불통과")} ${f(r.V6_online_over_retro, 2)}` }], S.verdict);
    const dv = table([{ h: "헤드", f: (r) => SRW_H[r.head] }, { h: "변형", f: (r) => esc(r.variant) },
      { h: "점검 이탈도 증가 (95% 구간)", n: 1, f: (r) => `${pct(r.rel_increase)} <span class="muted">[${pct(r.lo / r.full)}, ${pct(r.hi / r.full)}]</span>` }], S.deviance);
    const v7 = table([{ h: "결과", f: (r) => ({ caution_w: "3초 안 주의", e1_obj: "E1", e2_obj: "미니 폐루프 사건" }[r.outcome] || r.outcome) },
      { h: "ι 상위 5% − 같은 칸 나머지", n: 1, f: (r) => `${f(r.diff, 4)} <span class="muted">[${f(r.lo, 4)}, ${f(r.hi, 4)}]</span>` },
      { h: "결합 축 복원", f: (r) => okChip(!r.revive, "안 함", "복원") }], S.v7);
    const top = (h) => table([{ h: "유형", f: (r) => (r.type === "vehicle" ? "차량" : "보행자") }, { h: "맥락", f: (r) => LVN(r.ctx_lvl) }, { h: "단서", f: (r) => LVN(r.cue_lvl) }, { h: "위험", f: (r) => r.risk },
      { h: "샘플", n: 1, f: (r) => r.n.toLocaleString() }, { h: "가중치 (95% 구간)", n: 1, f: (r) => `${f(r.applied, 2)} <span class="muted">[${f(r.lo, 2)}, ${f(r.hi, 2)}]</span>` }], S[`top_${h}`] || []);
    const on = table([{ h: "헤드", f: (r) => SRW_H[r.head] }, { h: "단계", f: (r) => r.levels }, { h: "항", f: (r) => `<b>${r.mode}</b>` },
      { h: "위험만 대비 개선", n: 1, f: (r) => ci(r["위험만_rel"], r["위험만_lo"], r["위험만_hi"]) },
      { h: "맥락 뺌", n: 1, f: (r) => ci(r["맥락 뺌_rel"], r["맥락 뺌_lo"], r["맥락 뺌_hi"], 2) },
      { h: "단서 뺌", n: 1, f: (r) => ci(r["단서 뺌_rel"], r["단서 뺌_lo"], r["단서 뺌_hi"]) }], S.explore_online);
    const ev = table([{ h: "가중치", f: (r) => `<b>${r.weights}</b>` }, { h: "상한", n: 1, f: (r) => r.cap }, { h: "λ", n: 1, f: (r) => r.lambda },
      { h: "전체 오차", n: 1, f: (r) => (r.overall_rel > 0 ? "+" : "") + pct(r.overall_rel, 2) },
      { h: "사후 롱테일·위험", n: 1, f: (r) => `${pct(r.high_rel, 2)} ${r.high_hi < 0 ? "✓" : "<span class=muted>(0 포함)</span>"}` },
      { h: "실시간 롱테일·위험", n: 1, f: (r) => `${pct(r.high_online_rel, 2)} ${r.high_online_hi < 0 ? "✓" : "<span class=muted>(0 포함)</span>"}` },
      { h: "V4", f: (r) => okChip(r.v4_pass, "통과", "불통과") }], S.explore_v4);
    return `<div class="grid">
      <div class="callout"><b>정리 (2026-12-15, 개발 세트 탐색):</b> Surprise는 위험과 다른 축이다. 미래를 보지 않는 형태(실시간 단서 엔트로피)로는 위험 영역 위에 예측 오차를 약 5% 더 설명하고, 이를 가중치로 쓰면 롱테일·위험 영역 오차가 0.3~0.5% 줄고 전체 비용은 +0.2%다. 미니 폐루프 사건(플래너)에는 보태는 몫이 없다. 사후 항의 큰 이득(14%)은 미래 행동을 쓰는 순환이 대부분이다. eval3 확인은 효과가 작아 보류. 자세한 내용: reports/surprise_risk_weight_model.md 8절.</div>
      ${card("판정 (사전 고정 V1~V3·V5·V6)", "부트스트랩 100회, 선택 적합 → 점검 평가. V4·V7은 아래.", vt)}
      <div class="row2">${card("축·상호작용을 뺄 때 점검 이탈도 증가", "구간이 0을 포함하면 그 축은 필요하다고 볼 수 없다", dv)}${card("V7 결합 축 복원 점검", "같은 (맥락, 단서) 칸 안에서 ι 상위 5%의 결과 비율 차이", v7)}</div>
      <div class="row2">${card("플래너 가중치 W 상위 칸", "표본 200 이상, 구간이 1을 포함하지 않는 칸. 모두 Surprise 평범·약함 × 위험 영역 — 사실상 위험 가중치", top("planner"))}${card("예측 가중치 w 상위 칸 (사후 항)", "같은 위험 영역 안에서 Surprise가 더하는 배율. 상한 5", top("predict"))}</div>
      ${card("사후 탐색 A — 실시간 항으로 다시 적합", "결과를 본 뒤 정한 탐색(확인 증거 아님). 실시간 맥락 = KL(P_cue‖P_prior), 실시간 단서 = H(P_cue)", on)}
      ${card("사후 탐색 B — V4 가중 재학습 (상한 × 혼합 λ)", "판정: 사후 롱테일·위험 영역 오차 구간 < 0 이고 전체 증가 ≤ 2%. 실시간 롱테일 열은 미래를 모르는 시점에 고른 집단", ev)}
    </div>`;
  }
  let RM_TY = "vehicle", RM_MET = "lift", DR_TY = "vehicle";
  const TYN = { vehicle: "차량", pedestrian: "보행자" };
  const CLS = { vehicle: ["정지", "유지", "좌회전", "우회전"], pedestrian: ["정지", "유지", "회전", "횡단 시작"] };
  function rmGrid(cells, valf, tipf, kind) {
    // 6×6 격자: 행 = 맥락 구간 c0(아래)~c5(위), 열 = 단서 구간 u0~u5
    const cs = 54, L = 70, T = 8, B = 40, W = L + 6 * cs + 8, H = T + 6 * cs + B;
    let s = `<svg viewBox="0 0 ${W} ${H}" style="max-width:${W * 1.25}px" role="img" aria-label="맥락 구간 × 단서 구간 조합 맵">`;
    cells.forEach((r) => {
      const v = valf(r); if (v == null) return;
      const x = L + r.u * cs, y = T + (5 - r.c) * cs;
      let fill;
      if (kind === "ratio") { const z = Math.max(-1, Math.min(1, Math.log(v) / Math.log(2.5))); fill = z >= 0 ? `color-mix(in srgb, var(--series-2) ${Math.round(z * 85)}%, var(--line))` : `color-mix(in srgb, var(--series-1) ${Math.round(-z * 85)}%, var(--line))`; }
      else { const z = Math.max(0, Math.min(1, v)); fill = `color-mix(in srgb, var(--series-1) ${Math.round(8 + z * 82)}%, var(--surface))`; }
      const mark = r._mark ? `<text x="${x + cs - 8}" y="${y + 14}" text-anchor="end" style="font-weight:700">${r._mark}</text>` : "";
      s += `<rect x="${x + 1}" y="${y + 1}" width="${cs - 2}" height="${cs - 2}" rx="4" fill="${fill}" ${r.small ? 'stroke="var(--text-2)" stroke-dasharray="3 2"' : ""} data-tip="${tipf(r)}"/>`;
      s += `<text x="${x + cs / 2}" y="${y + cs / 2 + 4}" text-anchor="middle" style="pointer-events:none">${kind === "ratio" ? f(v, 2) : f(v, 2)}</text>${mark}`;
    });
    for (let i = 0; i < 6; i++) {
      s += `<text x="${L + i * cs + cs / 2}" y="${T + 6 * cs + 14}" text-anchor="middle">u${i}</text>`;
      s += `<text x="${L - 8}" y="${T + (5 - i) * cs + cs / 2 + 4}" text-anchor="end">c${i}</text>`;
    }
    s += `<text x="${L + 3 * cs}" y="${H - 6}" text-anchor="middle">단서·실시간 H(P_cue) 분위 구간 → (u5 = 상위 1/6)</text>`;
    s += `<text transform="translate(12 ${T + 3 * cs}) rotate(-90)" text-anchor="middle">맥락·실시간 KL 구간 →</text>`;
    return s + "</svg>";
  }
  function vSvRegion(v) {
    const R = v.regionmap;
    if (!R) return empty("data/runs/surprise_v2/regionmap/ 없음 — scripts/47~52 실행");
    const ty = RM_TY;
    const tyb = `<div class="rmty filters">${Object.entries(TYN).map(([k, l]) => `<button type="button" data-t="${k}" aria-pressed="${k === ty}">${l}</button>`).join("")}</div>`;
    const v1 = table([{ h: "유형", f: (r) => TYN[r.type] }, { h: "맵", f: (r) => `<b>${esc(r.map)}</b> <span class="muted">${r.use}</span>` },
      { h: "방법", f: (r) => (r.chosen ? `<b>${r.method}</b> ✓` : r.method) },
      { h: "입력 특징 R² (점검)", n: 1, f: (r) => (r.method === "분위6" ? "—" : f(r.r2_check, 2)) },
      { h: "V-a 안정성", f: (r) => `${okChip(r.Va, "통과", "불통과")} ARI ${f(r.ari, 2)} · 비율 차 ${pct(r.share_diff, 0)}` },
      { h: "V-b 분리도", f: (r) => `${okChip(r.Vb, "통과", "불통과")} ${pct(r.sep_pass_frac, 0)}` }], R.m1_verdict);
    const reg = (R.m1_regions || []).filter((r) => r.type === ty && r.use === "주");
    const rt = table([{ h: "맵", f: (r) => esc(r.map) }, { h: "영역", n: 1, f: (r) => r.region }, { h: "샘플", n: 1, f: (r) => r.n.toLocaleString() },
      { h: "평균 / 중앙", n: 1, f: (r) => `${f(r.mean, 3)} / ${f(r.median, 3)}` }, { h: "90 / 99 분위", n: 1, f: (r) => `${f(r.q90, 3)} / ${f(r.q99, 3)}` },
      { h: "롱테일 비율", n: 1, f: (r) => pct(r.tail_share, 0) },
      { h: "행동 구성", f: (r) => CLS[ty].map((c, i) => `${c} ${pct(r[`label_${i}`], 0)}`).join(" · ") },
      { h: "희소 맥락", n: 1, f: (r) => pct((r["rarity_희소"] || 0) + (r["rarity_매우 희소"] || 0), 0) }], reg);
    const m2 = (R.m2_cells || []).filter((r) => r.type === ty && r.map === "주(실시간)");
    const m3 = (R.m3_cells || []).filter((r) => r.type === ty).map((r) => ({ ...r, _mark: r.sig ? (r.lo > 1 ? "▲" : "▼") : "", small: r.n < 500 }));
    const metb = `<div class="rmmet filters">${[["lift", "신규 주의 향상 배율 (M3)"], ["score", "결합 점수 평균 (M2)"], ["inter", "상호작용 배율 (M2)"]].map(([k, l]) => `<button type="button" data-m="${k}" aria-pressed="${k === RM_MET}">${l}</button>`).join("")}</div>`;
    const grid = RM_MET === "lift"
      ? rmGrid(m3, (r) => r.lift, (r) => `<b>c${r.c} · u${r.u}</b><br>샘플 ${r.n.toLocaleString()} · 신규 주의 ${r.events}건<br>향상 배율 ${f(r.lift, 2)} [${f(r.lo, 2)}, ${f(r.hi, 2)}]<br>라스베이거스 ${f(r.lift_las_vegas, 2)} · 피츠버그 ${f(r.lift_us_pa_pittsburgh_hazelwood, 2)}`, "ratio")
      : RM_MET === "score"
        ? rmGrid(m2, (r) => r.mean, (r) => `<b>c${r.c} · u${r.u}</b><br>샘플 ${r.n.toLocaleString()}<br>H(P_joint) 평균 ${f(r.mean, 3)} · 99분위 ${f(r.q99, 3)}<br>결합 롱테일 ${pct(r.tail_share)}`, "score")
        : rmGrid(m2, (r) => r.interaction_ratio, (r) => `<b>c${r.c} · u${r.u}</b><br>두 항 효과의 합으로 기대한 값 대비 ${f(r.interaction_ratio, 2)}배<br>ι(실시간) 평균 ${f(r.iota_mean, 3)}`, "ratio");
    const gnote = RM_MET === "lift" ? "칸 = 맥락 구간 × 단서 구간. 1보다 크면 그 칸에서 신규 주의가 유형 평균보다 많다. ▲▼ = 95% 구간이 1을 포함하지 않음. 점선 칸은 표본 500개 미만."
      : RM_MET === "score" ? "실시간 결합 점수 H(P_joint) 칸 평균. 진할수록 큼." : "축소 추정 모델의 칸 예측 / 두 항 효과만의 예측. 1보다 크면 조합이 각 항의 합보다 더 놀랍다.";
    const vt = table([{ h: "유형", f: (r) => TYN[r.type] },
      { h: "V-d 상호정보량", f: (r) => `${okChip(r.Vd, "귀무 초과", "귀무 수준")} ${f(r.Vd_mi, 4)} (귀무 95분위 ${f(r.Vd_null_p95, 4)})` },
      { h: "유의 칸", n: 1, f: (r) => r.sig_cells },
      { h: "V-e 도시 간 재현", f: (r) => `${okChip(r.Ve, "통과", "불통과")} ρ ${f(r.Ve_rho, 2)}` },
      { h: "V-f 실시간/사후", f: (r) => okChip(r.Vf, "통과", "불통과") }], R.m3_verdict);
    const mm = (R.m3_models || []).filter((r) => r.type === ty && ["new_caution", "e1_obj"].includes(r.target));
    const mt = table([{ h: "목표", f: (r) => (r.target === "new_caution" ? "신규 주의" : "E1") }, { h: "모형", f: (r) => esc(r.model) }, { h: "기준", f: (r) => r.ref },
      { h: "점검 이탈도 감소 (95% 구간)", n: 1, f: (r) => `${pct(r.rel_gain, 2)} <span class="muted">[${pct(r.lo, 2)}, ${pct(r.hi, 2)}]</span>${r.lo > 0 ? " ✓" : ""}` },
      { h: "점검 사건", n: 1, f: (r) => r.events }], mm);
    const rc = table([{ h: "목표", f: (r) => (r.target === "new_caution" ? "신규 주의" : "E1") }, { h: "점검 사건", n: 1, f: (r) => r.events_check },
      { h: "위험 영역 위 희귀성 추가 몫", n: 1, f: (r) => `${pct(r.rel_gain, 2)} <span class="muted">[${pct(r.lo, 2)}, ${pct(r.hi, 2)}]</span>` },
      { h: "상위 5% 재현율", n: 1, f: (r) => `${pct(r.recall5_risk)} → ${pct(r.recall5_risk_rarity)}` }], R.rarity_check);
    const m2v = table([{ h: "결합 점수", f: (r) => esc(r.map) }, { h: "V-c 상호작용 뺄 때 이탈도 증가", n: 1, f: (r) => `${okChip(r.Vc, "조합 맵 필요", "불필요")} ${pct(r.interaction_rel_increase)} <span class="muted">[${pct(r.lo)}, ${pct(r.hi)}]</span>` }], R.m2_verdict);
    return `<div class="grid">
      <div class="callout"><b>정리 (2026-12-16, 개발 세트 탐색):</b> 두 항(실시간 맥락 KL, 실시간 단서 H)의 영역 맵과 6×6 조합 맵은 <b>기하 위험(신규 주의)과 사실상 독립</b>이다 — 상호정보량은 귀무보다 크지만 0.003 nats 수준이고, 예측 이득은 구간이 0을 포함하며, 칸별 배율은 도시 간에 재현되지 않는다. 예외 두 가지: <b>차량 c5·u0</b>(맥락 놀람 최상위 × 단서 확신, 신규 주의 2.2배, 두 도시 재현, 표본 314)과 <b>E1에 대한 추가 몫</b>(+2.1%). 자세한 내용: reports/surprise_region_map_plan.md 8절.</div>
      ${tyb}
      <div class="row2">
        ${card(`조합 맵 — ${TYN[ty]}`, gnote, metb + (RM_MET === "score" ? `<div class="legend"><span><i style="background:color-mix(in srgb, var(--series-1) 15%, var(--surface))"></i>낮음</span><span><i style="background:var(--series-1)"></i>높음</span></div>` : `<div class="legend"><span><i style="background:var(--series-2)"></i>1보다 큼</span><span><i style="background:var(--line)"></i>1 근처</span><span><i style="background:var(--series-1)"></i>1보다 작음</span></div>`) + grid)}
        <div class="grid">${card("M3 판정 (V-d·V-e·V-f)", "정의역 = 지금 주의 아닌 샘플. 주 반응 = 신규 주의", vt)}${card("M2 판정 (V-c)", "조합 맵이 두 항 효과의 합 이상을 담는가", m2v)}${card("맥락 희귀성 점검 (위험 영역 위 추가 몫)", "탐색. 희귀 층 = 맥락 전체 칸의 선택 부분 표본 수", rc)}</div>
      </div>
      ${card(`M3 모형 비교 — ${TYN[ty]}`, "유형별 로지스틱, 선택 적합 → 점검 평가. ✓ = 구간 하한 > 0", mt)}
      ${card(`M1 주 맵 영역 요약 — ${TYN[ty]}`, "영역 = 실시간 점수 분위 6구간 (사전 규칙으로 선택). 롱테일 = 유형별 상위 5%", rt)}
      ${card("M1 영역 분할 방법 비교 (V-a·V-b)", "✓ = 사전 규칙으로 선택된 방법. 입력 특징 R²는 입력 특징 기반 영역이 점수 분산을 설명하는 몫", v1)}
    </div>`;
  }
  function bindRm(root) {
    const rer = () => { const el = root.querySelector('.svsub[data-sub="region"]'); el.innerHTML = vSvRegion(DATA.surprise_v2); bindTips(el); bindToggles(el); bindRm(root); };
    root.querySelectorAll(".rmty button").forEach((b) => b.addEventListener("click", () => { RM_TY = b.dataset.t; rer(); }));
    root.querySelectorAll(".rmmet button").forEach((b) => b.addEventListener("click", () => { RM_MET = b.dataset.m; rer(); }));
  }
  function drChart(rows) {
    // Δ(앞당긴 시간) × 프레임 내 AUC — 위험(series-1) vs 실시간 결합 H(series-2), 95% 구간 막대, 0.5 = 무작위
    const W = 460, H = 262, L = 44, R = 96, T = 12, B = 48, pw = W - L - R, ph = H - T - B;
    const xs = (d) => L + (d / 3) * pw, ys = (a) => T + (1 - (a - 0.3) / 0.7) * ph;
    const S = [["risk", "위험", "var(--series-1)", -5], ["on_joint_raw", "실시간 결합 H", "var(--series-2)", 5]];
    const ends = [];
    let s = `<svg viewBox="0 0 ${W} ${H}" style="max-width:${W * 1.3}px" role="img" aria-label="앞당긴 시간별 프레임 내 AUC">`;
    [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach((a) => { s += `<line x1="${L}" x2="${L + pw}" y1="${ys(a)}" y2="${ys(a)}" ${a === 0.5 ? 'stroke="var(--text-2)" stroke-dasharray="4 3"' : 'stroke="var(--grid)"'}/><text x="${L - 6}" y="${ys(a) + 4}" text-anchor="end">${a.toFixed(1)}</text>`; });
    s += `<text x="${L + pw}" y="${ys(0.5) - 5}" text-anchor="end" class="muted">0.5 = 무작위</text>`;
    [0, 1, 2, 3].forEach((d) => { s += `<text x="${xs(d)}" y="${T + ph + 20}" text-anchor="middle">${d}초 전</text>`; });
    s += `<text x="${L + pw / 2}" y="${H - 4}" text-anchor="middle">핵심 시점보다 앞선 시간 Δ</text>`;
    S.forEach(([k, lab, col, dx]) => {
      const pts = rows.filter((r) => r.score === k).sort((a, b) => a.delta - b.delta);
      s += `<polyline points="${pts.map((r) => `${xs(r.delta) + dx},${ys(r.auc)}`).join(" ")}" fill="none" stroke="${col}" stroke-width="2"/>`;
      pts.forEach((r) => {
        s += `<line x1="${xs(r.delta) + dx}" x2="${xs(r.delta) + dx}" y1="${ys(r.lo)}" y2="${ys(r.hi)}" stroke="${col}" stroke-width="2" stroke-linecap="round" opacity="0.55"/>`;
        s += `<circle cx="${xs(r.delta) + dx}" cy="${ys(r.auc)}" r="5" fill="${col}" stroke="var(--surface)" stroke-width="2" data-tip="<b>${lab}</b> · ${r.delta}초 전<br>AUC ${f(r.auc, 3)} [${f(r.lo, 3)}, ${f(r.hi, 3)}]<br>장면 ${r.n_frames} · 판단 핵심 ${r.n_pos}"/>`;
      });
      const last = pts[pts.length - 1];
      if (last) ends.push([ys(last.auc), lab]);
    });
    if (ends.length === 2 && Math.abs(ends[0][0] - ends[1][0]) < 16) {   // 끝 라벨 겹침 방지
      const m = (ends[0][0] + ends[1][0]) / 2, up = ends[0][0] <= ends[1][0] ? 0 : 1;
      ends[up][0] = m - 8; ends[1 - up][0] = m + 8;
    }
    ends.forEach(([y, lab]) => { s += `<text x="${xs(3) + 12}" y="${y + 4}">${lab}</text>`; });
    return s + "</svg>";
  }
  function vSvDr(v) {
    const D = v.decision_rel;
    if (!D) return empty("data/runs/surprise_v2/decision_rel/ 없음 — scripts/53~55 실행");
    const ty = DR_TY;
    const tyb = `<div class="drty filters">${Object.entries(TYN).map(([k, l]) => `<button type="button" data-t="${k}" aria-pressed="${k === ty}">${l}</button>`).join("")}</div>`;
    const SN = { risk: "위험", on_ctx_raw: "실시간 맥락 KL", on_cue_raw: "실시간 단서 H", on_joint_raw: "실시간 결합 H", combo: "조합 (위험 + 세 항)", diff: "조합 − 위험" };
    const B = (D.eval_B || []).filter((r) => r.type === ty);
    const ci = (r) => `${f(r.auc, 3)} <span class="muted">[${f(r.lo, 3)}, ${f(r.hi, 3)}]</span>`;
    const bt = table([{ h: "Δ", n: 1, f: (r) => `${r.delta}초 전` }, { h: "장면 · 판단 핵심", n: 1, f: (r) => `${r.n_frames} · ${r.n_pos}` },
      ...["risk", "on_ctx_raw", "on_cue_raw", "on_joint_raw", "combo"].map((k) => ({ h: SN[k], n: 1, f: (r) => { const x = B.find((b) => b.delta === r.delta && b.score === k); return x ? ci(x) + (k !== "risk" && x.hi < 0.5 ? " ▼" : "") : "—"; } })),
      { h: "H-DR 조합 − 위험", n: 1, f: (r) => { const x = B.find((b) => b.delta === r.delta && b.score === "diff"); return x ? `${okChip(x.lo > 0, "통과", "불통과")} ${f(x.auc, 3)} <span class="muted">[${f(x.lo, 3)}, ${f(x.hi, 3)}]</span>` : "—"; } }],
      B.filter((r) => r.score === "risk"));
    const C = (D.eval_C || []).filter((r) => r.type === ty);
    const base = C.find((r) => r.cell === "S낮음·R낮음");
    const ct = table([{ h: "칸 (3초 전)", f: (r) => `<b>${r.cell.replace("S", "Surprise ").replace("·R", " · 위험 ")}</b>` }, { h: "비율", n: 1, f: (r) => pct(r.share, 1) },
      { h: "샘플", n: 1, f: (r) => r.n.toLocaleString() },
      { h: "판단 핵심 비율 [95%]", n: 1, f: (r) => `${pct(r.crit_rate, 1)} <span class="muted">[${pct(r.crit_lo, 1)}, ${pct(r.crit_hi, 1)}]</span>${base && r !== base && base.crit_rate ? ` <span class="muted">×${f(r.crit_rate / base.crit_rate, 2)}</span>` : ""}` },
      { h: "Dormant 비율 [95%]", n: 1, f: (r) => `${pct(r.dormant_rate, 1)} <span class="muted">[${pct(r.dorm_lo, 1)}, ${pct(r.dorm_hi, 1)}] · ${r.dormant}/${r.n_prev}</span>` }], C);
    const E = (D.eval_E || []).filter((r) => r.type === ty && (r.delta === 0 || r.delta === 3));
    const et = table([{ h: "Δ", n: 1, f: (r) => `${r.delta}초 전` }, { h: "예산", n: 1, f: (r) => pct(r.budget, 0) },
      ...["risk", "on_cue_raw", "on_joint_raw", "combo"].map((k) => ({ h: `${SN[k]} 정밀도 / 재현율`, n: 1, f: (r) => { const x = E.find((e) => e.delta === r.delta && e.budget === r.budget && e.score === k); return x ? `${pct(x.precision, 1)} / ${pct(x.recall, 1)}` : "—"; } })),
      { h: "기본 비율", n: 1, f: (r) => pct(r.base, 1) }], E.filter((r) => r.score === "risk"));
    const S = (D.summary || []).find((r) => r.type === ty) || {};
    const rv = (D.review || []).filter((r) => r.type === ty);
    const rn = (k) => (rv.find((r) => r.verdict === k) || { n: 0 }).n;
    const acc = rn("correct") + rn("wrong") ? rn("correct") / (rn("correct") + rn("wrong")) : null;
    const at = table([{ h: "항목", f: (r) => r[0] }, { h: "값", n: 1, f: (r) => r[1] }], [
      ["수용 매칭", `${(S["수용"] || 0).toLocaleString()} (${pct(S.accept_rate, 0)})`], ["모호 · 거부", `${S["모호"] || 0} · ${S["거부"] || 0}`],
      ["사람 검수 (맞음 / 틀림 / 판단 불가)", `${rn("correct")} / ${rn("wrong")} / ${rn("unsure")}`], ["검수 정확도 (판단 가능 중)", acc == null ? "—" : `${okChip(acc >= 0.8, "기준 80% 충족", "미달")} ${pct(acc, 1)}`]]);
    return `<div class="grid">
      <div class="callout"><b>정리 (2026-12-16, 개발 세트):</b> 반응 변수를 기하 위험 대신 nuReasoning <b>자차 판단 핵심 객체</b>(Driving.Critical components)로 바꿨다. 매칭 검수 정확도 97.9%. <b>주 가설 H-DR(조합이 위험만보다 낫다) 불통과</b> — 두 유형, 0~3초 모두. <b>차량</b>에서는 판단 핵심 객체가 오히려 덜 놀랍고(AUC 0.42~0.48), 'Surprise 높음 · 위험 낮음' 칸은 판단 핵심이 될 비율이 기본 칸의 1/3인 <b>Distractor</b> 쪽이다. <b>보행자</b>만 약한 신호(3초 전 결합 H AUC 0.70 ≈ 위험 0.69, 장면 26~36개). 자세한 내용: reports/surprise_region_map_plan.md 10절.</div>
      ${tyb}
      <div class="row2">
        ${card(`B · 앞선 시점 점수로 판단 핵심 맞히기 — ${TYN[ty]}`, "같은 장면 안 객체끼리 비교한 AUC (점검 부분), 막대 = 로그 부트스트랩 95% 구간", `<div class="legend"><span><i style="background:var(--series-1)"></i>위험</span><span><i style="background:var(--series-2)"></i>실시간 결합 H</span></div>` + drChart(B))}
        <div class="grid">${card("A · 매칭과 사람 검수", "주석의 거리·방향·차로 문구로 트랙에 매칭 (헝가리안, 비용 ≤ 0.5)", at)}${card(`C · Surprise × 위험 2×2 — ${TYN[ty]}`, "3초 전 칸 배정. Surprise 높음 = 실시간 단서 H 상위 10%, 위험 높음 = 지금 주의. ×값 = 둘 다 낮은 칸 대비. Dormant = 이전 핵심 시점엔 아니었다가 판단 핵심이 됨", ct)}</div>
      </div>
      ${card(`B · 점수별 AUC 전체 — ${TYN[ty]}`, "▼ = 구간 상한 < 0.5 (판단 핵심과 반대 방향). 조합은 선택 부분에서 적합", bt)}
      ${card(`E · 같은 예산에서 판단 핵심 찾기 — ${TYN[ty]}`, "점검 부분 샘플 중 점수 상위 1·5·10%를 골랐을 때", et)}
    </div>`;
  }
  // ── 기대 위반 축 · eval3 ──
  const EV_Q = { reverse: "후진", sudden_stop: "급정지", hard_accel: "급가속", path_entry: "경로 진입", cut_in: "끼어들기", pull_out: "출발", u_turn: "유턴", hesitation: "머뭇거림", lane_drift: "차로 쏠림", sudden_start: "보행자 출발", run: "달리기", reversal: "방향 반전" };
  const EV_M = [["proposed", "제안 (V_L1 초과)", "var(--series-2)"], ["residual_ctrv", "CTRV 잔차", "var(--neutral)"], ["maxrank_ctrv", "결합 (max-rank)", "var(--series-1)"]];
  function evChart(rows) {
    // 숨긴 범주별 재현율@5% — 방법 3개 묶음 막대 (eval3)
    const cats = ["reverse", "sudden_stop", "hard_accel", "path_entry"];
    const W = 560, H = 250, L = 40, R = 10, T = 14, B = 34, pw = W - L - R, ph = H - T - B;
    const gw = pw / cats.length, bw = Math.min(30, (gw - 24) / 3);
    const ys = (v) => T + (1 - v) * ph;
    let g = [0, 0.25, 0.5, 0.75, 1].map((t) => `<line x1="${L}" x2="${W - R}" y1="${ys(t)}" y2="${ys(t)}" stroke="var(--grid)"/><text x="${L - 6}" y="${ys(t) + 4}" text-anchor="end" class="axis">${t * 100}%</text>`).join("");
    cats.forEach((c, i) => {
      const x0 = L + i * gw + (gw - 3 * bw - 4) / 2;
      EV_M.forEach(([m, name, col], j) => {
        const r = rows.find((x) => x.kind === `재현율 ${c}` && x.method === m && Math.abs(x.budget - 0.05) < 1e-9);
        if (!r) return;
        const x = x0 + j * (bw + 2), y = ys(r.value), h = Math.max(1, ys(0) - y);
        g += `<rect x="${x}" y="${y}" width="${bw}" height="${h}" rx="3" fill="${col}" data-tip="${esc(`${EV_Q[c]} · ${name}: ${pct(r.value, 1)} (사건 ${r.n_events}건)`)}"/>`;
      });
      g += `<text x="${L + i * gw + gw / 2}" y="${H - 12}" text-anchor="middle" class="axis">${EV_Q[c]}</text>`;
    });
    return `<svg viewBox="0 0 ${W} ${H}" class="chart" role="img" aria-label="eval3 숨긴 범주별 재현율">${g}</svg>`;
  }
  function vSvEv(v) {
    const E = v.expviol;
    if (!E) return empty("data/runs/expviol/ 없음 — scripts/56~62 실행");
    const e3 = E.eval3, V = e3 ? e3.verdict : null;
    const ci = (d, lo, hi, u = "%p") => `${d >= 0 ? "+" : ""}${f(100 * d, 1)}${u} <span class="muted">[${f(100 * lo, 1)}, ${f(100 * hi, 1)}]</span>`;
    const vrows = V ? [
      ["P1 (주)", "결합(max-rank) − CTRV 잔차, 숨긴 범주 평균 재현율@5%", ci(V.P1.diff, V.P1.lo, V.P1.hi), V.P1.passed],
      ["S1", "같은 비교, 등속(CV) 잔차 기준", ci(V.S1.diff, V.S1.lo, V.S1.hi), V.S1.passed],
      ["S2", "제안만 찾고 CTRV는 못 찾은 숨긴 사건 비율", ci(V.S2.value, V.S2.lo, V.S2.hi, "%"), V.S2.passed],
      ["S3", "제안 단독 − CTRV (보고만)", ci(V.S3.diff, V.S3.lo, V.S3.hi), null],
      ["S4 차량", `기동 시작, FPR 5%: + 단서 불확실성 − 물리 (사건 ${V.S4_vehicle.n_events})`, ci(V.S4_vehicle.diff, V.S4_vehicle.lo, V.S4_vehicle.hi), V.S4_vehicle.passed],
      ["S4 보행자", `같은 비교 (사건 ${V.S4_pedestrian.n_events})`, ci(V.S4_pedestrian.diff, V.S4_pedestrian.lo, V.S4_pedestrian.hi), V.S4_pedestrian.passed],
      ["S5", "갑작스러움 A와 위반 크기 독립 |ρ| < 0.1", `차량 ${f(V.S5_vehicle.rho, 2)} · 보행자 ${f(V.S5_pedestrian.rho, 2)}`, V.S5_vehicle.passed && V.S5_pedestrian.passed]] : [];
    const vt = table([{ h: "가설", f: (r) => `<b>${r[0]}</b>` }, { h: "내용", f: (r) => esc(r[1]) }, { h: "결과 [95% 구간]", n: 1, f: (r) => r[2] },
      { h: "판정", f: (r) => (r[3] == null ? `<span class="muted">보고만</span>` : okChip(r[3], "통과", "불통과")) }], vrows);
    const rr = e3 ? e3.results : [];
    const mean = (m) => (rr.find((x) => x.kind === "평균 재현율" && x.method === m && Math.abs(x.budget - 0.05) < 1e-9) || {});
    const mt = table([{ h: "방법", f: (r) => r[1] }, { h: "평균 재현율@5% [95%]", n: 1, f: (r) => { const x = mean(r[0]); return x.value == null ? "—" : `${pct(x.value, 1)} <span class="muted">[${pct(x.lo, 1)}, ${pct(x.hi, 1)}]</span>`; } },
      ...["reverse", "sudden_stop", "hard_accel", "path_entry"].map((c) => ({ h: EV_Q[c], n: 1, f: (r) => { const x = rr.find((y) => y.kind === `재현율 ${c}` && y.method === r[0] && Math.abs(y.budget - 0.05) < 1e-9); return x ? pct(x.value, 0) : "—"; } }))],
      [["random", "무작위"], ["rule_known", "알려진 범주 규칙"], ["uncertainty", "단서 불확실성"], ["residual_cv", "등속 잔차"], ["residual_ctrv", "CTRV 잔차"], ["proposed", "제안 (V_L1 초과)"], ["maxrank_cv", "결합 (V_L1 초과 + 등속)"], ["maxrank_ctrv", "결합 (V_L1 초과 + CTRV)"]]);
    const legend = `<div class="legend">${EV_M.map(([, n, c]) => `<span><i style="background:${c}"></i>${n}</span>`).join("")}</div>`;
    const meta = V ? V.meta : {};
    const ev = meta.events || {};
    // 개발 세트
    const TY = (t) => TYN[t] || t;
    const GN = { speed: "속도 수준", physics: "물리 외삽", heading: "진행 방향", lateral: "횡방향", longitudinal: "종방향" };
    const h0 = table([{ h: "유형", f: (r) => TY(r.type) }, { h: "단서 그룹", f: (r) => GN[r.group] || r.group }, { h: "기여 비율", n: 1, f: (r) => pct(Math.max(0, r.share), 0) },
      { h: "기여 [95%] (nats)", n: 1, f: (r) => `${f(r.contrib, 3)} <span class="muted">[${f(r.lo, 3)}, ${f(r.hi, 3)}]</span>` }, { h: "판정", f: (r) => okChip(r.pass_group, "기여", "0") }], E.h0 || []);
    const h1 = table([{ h: "유형", f: (r) => TY(r.type) }, { h: "점수", f: (r) => r.score }, { h: "대상", f: (r) => r.against }, { h: "Cramér's V", n: 1, f: (r) => `${f(r.cramers_v, 2)} ${okChip(r.pass, "< 0.2", "≥ 0.2")}` }], (E.h1 || []).filter((r) => r.score === "V_L1"));
    const h3 = table([{ h: "유형", f: (r) => TY(r.type) }, { h: "비교", f: (r) => esc(r.test.replace("us_pa_pittsburgh_hazelwood", "pittsburgh")) }, { h: "Kendall τ", n: 1, f: (r) => `${f(r.tau, 2)} ${okChip(r.pass_, "통과", "불통과")}` }], E.h3 || []);
    const pa = (E.expA_primary || []).filter((r) => Math.abs(r.budget - 0.05) < 1e-9);
    const ea = table([{ h: "비교 (개발 세트 점검 부분, @5%)", f: (r) => esc(r.comparison.replace("residual_", "").replace("ctrv", "CTRV 잔차").replace("cv", "등속 잔차")) },
      { h: "차이 [95%]", n: 1, f: (r) => ci(r.diff, r.lo, r.hi) }, { h: "판정", f: (r) => (/residual_cv/.test(r.comparison) ? okChip(r.lo > 0, "관문 2 통과", "관문 2 불통과") : `<span class="muted">보조</span>`) }], pa);
    const ed = table([{ h: "유형", f: (r) => TY(r.type) }, { h: "목표", f: (r) => (r.target === "tgt_onset" ? "기동 시작" : "E1") }, { h: "모델", f: (r) => esc(r.model) },
      { h: "재현율 @FPR 5%", n: 1, f: (r) => pct(r.recall, 1) }, { h: "사건", n: 1, f: (r) => r.events }, { h: "AUC", n: 1, f: (r) => f(r.auc, 3) }], (E.early_D || []).filter((r) => Math.abs(r.fpr_target - 0.05) < 1e-9));
    const p2 = table([{ h: "유형", f: (r) => TY(r.type) }, { h: "ρ(A, V_L1)", n: 1, f: (r) => f(r.rho_A_VL1, 2) }, { h: "ρ(순간 놀람 최대, V_L1)", n: 1, f: (r) => f(r.rho_Stmax_VL1, 2) },
      { h: "근접 전 순간 놀람 선행", n: 1, f: (r) => `${pct(r.detected_before_respond, 1)} (${r.n_respond}건)` }, { h: "τ 중앙값", n: 1, f: (r) => `${f(r.tau_median, 1)}초` }, { h: "잡음 비율", n: 1, f: (r) => pct(r.noise_share, 0) }], E.p2_summary || []);
    return `<div class="grid">
      <div class="callout"><b>최종 상태: 연구 완료 (P7, 2026-12-17)</b> · 최종 보고서는 "기대 위반 · 최종 보고서" 탭 · 결론은 데이터 기반 분석만 사용. 후속 탐색에서 고른 데이터를 학습에 더해도 예측기 개선 없음(하류 효용 U1 불통과).<br><b>정리:</b> 기대 위반 점수는 잔차를 <b>대체하지 못하지만</b>(개발 세트 관문 2 불통과, eval3 S3 −11.9%p), 잔차가 구조적으로 못 보는 사건을 <b>메운다</b>. 사전 등록한 eval3 확인에서 <b>P1 통과: 결합이 CTRV 잔차 단독보다 숨긴 범주를 ${V ? f(100 * V.P1.diff, 1) : "—"}%p 더 찾았다</b>. 보행자 기동 시작 조기 신호도 재현됐다. 한계: 라스베이거스 한 도시, 자체 정의한 트랙 쿼리로 채점. 사람 검토(H2 · 실험 B)는 이번 실험에서 제외(데이터 기반 분석만). 자세한 내용: reports/expectation_violation_plan.md 11~18절, reports/prereg_eval3.md.</div>
      <div class="row2">
        ${card("eval3 · 숨긴 범주별 재현율@5%", `라스베이거스 신규 ${meta.n_clips ? meta.n_clips.toLocaleString() : "—"} 클립 · 샘플 ${meta.n_samples ? meta.n_samples.toLocaleString() : "—"}개 · 사건 수 후진 ${ev.reverse || "—"} · 급정지 ${ev.sudden_stop || "—"} · 급가속 ${ev.hard_accel || "—"} · 경로 진입 ${ev.path_entry || "—"}`, legend + evChart(rr), mt)}
        ${card("eval3 · 사전 등록 판정", `한 번 실행 후 잠금${e3 && e3.locked ? ` (${esc(e3.locked)})` : ""}. 동결 모델은 개발 세트로만 적합`, vt)}
      </div>
      ${card("개발 세트 · 관문 2 실험 A", "제안 점수 단독 vs 잔차. 등속 잔차와의 비교가 관문 2 주 판정", ea)}
      <div class="row2">
        ${card("관문 1 · 단서 사용 (H0)", "단서 그룹 Shapley 기여. 구간 하한 > 0이면 그 그룹을 씀", h0)}
        ${card("H1 직교성 · H3 강건성", "H1: V_L1 수준과 기존 범주의 Cramér's V (기준 < 0.2). H3: 위반 순위 일치도", h1 + h3)}
      </div>
      <div class="row2">
        ${card("P4b · 조기 경보 모델 사다리", "오경보율 5%에서의 재현율. M3 − M2 = 사전 충돌 D의 추가 몫 (H-D 불통과)", ed)}
        ${card("P2 · 시간 축", "갑작스러움 A와 순간 놀람이 위반 크기와 독립인지, 근접 전에 먼저 나타나는지", p2)}
      </div>
    </div>`;
  }
  // ── ML 설명 탭 차트 ──
  let EVML_TY = "vehicle", EVML_DS = "개발 세트 (점검 부분)";
  function gBars(cats, series, o = {}) {
    // 묶음 세로 막대. series = [{name, color, vals}], o.max(기본 1), o.fmt, o.ref = 가로 기준선 값 배열(카테고리별) 또는 숫자
    const W = o.w || 520, H = o.h || 240, L = 44, R = 10, T = 14, B = 36, pw = W - L - R, ph = H - T - B, mx = o.max || 1;
    const fmt = o.fmt || ((v) => pct(v, 0)), ys = (v) => T + (1 - Math.max(0, v) / mx) * ph, gw = pw / cats.length;
    const bw = Math.min(28, (gw - 18) / series.length - 2);
    let g = [0, 0.25, 0.5, 0.75, 1].map((t) => `<line x1="${L}" x2="${W - R}" y1="${ys(t * mx)}" y2="${ys(t * mx)}" stroke="var(--grid)"/><text x="${L - 6}" y="${ys(t * mx) + 4}" text-anchor="end" class="axis">${fmt(t * mx)}</text>`).join("");
    cats.forEach((c, i) => {
      const x0 = L + i * gw + (gw - series.length * (bw + 2)) / 2;
      series.forEach((sr, j) => {
        const v = sr.vals[i]; if (v == null) return;
        const x = x0 + j * (bw + 2), y = ys(v);
        g += `<rect x="${x}" y="${y}" width="${bw}" height="${Math.max(1, ys(0) - y)}" rx="3" fill="${sr.color}" data-tip="${esc(`${c} · ${sr.name}: ${fmt(v)}`)}"/>`;
      });
      const rf = Array.isArray(o.ref) ? o.ref[i] : o.ref;
      if (rf != null) g += `<line x1="${L + i * gw + 6}" x2="${L + (i + 1) * gw - 6}" y1="${ys(rf)}" y2="${ys(rf)}" stroke="var(--text)" stroke-dasharray="4 3" stroke-width="1.5"><title>기준 ${fmt(rf)}</title></line>`;
      g += `<text x="${L + i * gw + gw / 2}" y="${H - 14}" text-anchor="middle" class="axis">${esc(c)}</text>`;
    });
    const lg = `<div class="legend">${series.map((sr) => `<span><i style="background:${sr.color}"></i>${esc(sr.name)}</span>`).join("")}${o.refName ? `<span><i style="background:none;border-top:2px dashed var(--text);height:0;margin-top:6px"></i>${esc(o.refName)}</span>` : ""}</div>`;
    return lg + `<svg viewBox="0 0 ${W} ${H}" class="chart" role="img" style="max-width:${W + 120}px">${g}</svg>`;
  }
  function cmHeat(rows, labels) {
    // 행 정규화 혼동 행렬. 색 = 행 비율(파랑 한 색), 칸 안 = 비율, 툴팁 = 건수
    const n = labels.length, c = 74, L = 110, T = 34, W = L + n * c + 10, H = T + n * c + 10;
    let g = `<text x="${L + (n * c) / 2}" y="12" text-anchor="middle" class="axis">예측 →</text>`;
    labels.forEach((lb, j) => { g += `<text x="${L + j * c + c / 2}" y="${T - 8}" text-anchor="middle" class="axis">${esc(lb)}</text>`; });
    labels.forEach((tl, i) => {
      g += `<text x="${L - 8}" y="${T + i * c + c / 2 + 4}" text-anchor="end" class="axis">${esc(tl)}</text>`;
      labels.forEach((pl, j) => {
        const r = rows.find((x) => x.true === tl && x.pred === pl) || { n: 0, row_share: 0 };
        const a = r.row_share, x = L + j * c, y = T + i * c;
        g += `<rect x="${x + 1}" y="${y + 1}" width="${c - 2}" height="${c - 2}" rx="4" fill="var(--series-1)" fill-opacity="${(0.06 + 0.94 * a).toFixed(3)}" stroke="${i === j ? "var(--text)" : "none"}" stroke-width="${i === j ? 1.5 : 0}" data-tip="${esc(`실제 ${tl} → 예측 ${pl}: ${r.n.toLocaleString()}건 (행 ${pct(a, 1)})`)}"/>`;
        g += `<text x="${x + c / 2}" y="${y + c / 2 + 5}" text-anchor="middle" style="font-size:13px;font-weight:600;fill:${a > 0.55 ? "#fff" : "var(--text)"}" pointer-events="none">${pct(a, 0)}</text>`;
      });
    });
    g += `<text x="14" y="${T + (n * c) / 2}" text-anchor="middle" class="axis" transform="rotate(-90 14 ${T + (n * c) / 2})">실제</text>`;
    return `<svg viewBox="0 0 ${W} ${H}" class="chart" role="img" aria-label="혼동 행렬" style="max-width:${W}px">${g}</svg>`;
  }
  function calChart(rows) {
    // 보정 곡선: x = 평균 확신도, y = 실제 정확도, 대각선 = 완전 보정
    const W = 360, H = 260, L = 44, R = 12, T = 12, B = 40, pw = W - L - R, ph = H - T - B, lo = 0.3;
    const xs = (v) => L + ((v - lo) / (1 - lo)) * pw, ys = (v) => T + (1 - (v - lo) / (1 - lo)) * ph;
    let g = [0.4, 0.6, 0.8, 1].map((t) => `<line x1="${L}" x2="${W - R}" y1="${ys(t)}" y2="${ys(t)}" stroke="var(--grid)"/><text x="${L - 6}" y="${ys(t) + 4}" text-anchor="end" class="axis">${pct(t, 0)}</text><text x="${xs(t)}" y="${H - 22}" text-anchor="middle" class="axis">${pct(t, 0)}</text>`).join("");
    g += `<line x1="${xs(lo)}" y1="${ys(lo)}" x2="${xs(1)}" y2="${ys(1)}" stroke="var(--neutral)" stroke-dasharray="4 3"/>`;
    const S = [["개발 세트 (점검 부분)", "var(--series-1)", "개발 세트"], ["eval3", "var(--series-2)", "eval3"]];
    S.forEach(([ds, col]) => {
      const r = rows.filter((x) => x.dataset === ds && x.confidence >= lo).sort((a, b) => a.confidence - b.confidence);
      if (!r.length) return;
      g += `<polyline fill="none" stroke="${col}" stroke-width="2" points="${r.map((x) => `${xs(x.confidence)},${ys(x.accuracy)}`).join(" ")}"/>`;
      r.forEach((x) => { g += `<circle cx="${xs(x.confidence)}" cy="${ys(x.accuracy)}" r="5" fill="${col}" stroke="var(--surface)" stroke-width="2" data-tip="${esc(`${ds}: 확신도 ${pct(x.confidence, 1)} → 정확도 ${pct(x.accuracy, 1)} (${x.n.toLocaleString()}개)`)}"/>`; });
    });
    g += `<text x="${L + pw / 2}" y="${H - 4}" text-anchor="middle" class="axis">평균 확신도 (최대 확률)</text>`;
    return `<div class="legend">${S.map(([, c, n]) => `<span><i style="background:${c}"></i>${n}</span>`).join("")}<span><i style="background:none;border-top:2px dashed var(--neutral);height:0;margin-top:6px"></i>완전 보정</span></div><svg viewBox="0 0 ${W} ${H}" class="chart" role="img" aria-label="보정 곡선">${g}</svg>`;
  }
  function detCM(r) {
    const cell = (lab, n, hi) => `<td class="n" style="background:${hi ? "color-mix(in srgb, var(--series-1) 22%, transparent)" : "transparent"}"><b>${n.toLocaleString()}</b><div class="muted">${lab}</div></td>`;
    return `<table class="cm2"><thead><tr><th></th><th class="n">상위 5% (경보)</th><th class="n">나머지</th></tr></thead><tbody>
      <tr><th>숨긴 범주 샘플</th>${cell("TP", r.TP, true)}${cell("FN", r.FN, false)}</tr>
      <tr><th>그 외</th>${cell("FP", r.FP, false)}${cell("TN", r.TN, true)}</tr></tbody></table>
      <p class="note">정밀도 ${pct(r.precision, 2)} · 재현율 ${pct(r.recall, 1)} · 정확도 ${pct(r.accuracy, 1)} · 기저율 ${pct(r.base_rate, 2)}</p>`;
  }
  function vSvEvMl(v) {
    const E = v.expviol || {}, V = E.eval3 ? E.eval3.verdict : null;
    const T = (head, rows) => table(head.map((h, i) => ({ h, f: (r) => r[i] })), rows);
    const ci = (d, lo, hi, u = "%p") => (d == null ? "—" : `${d >= 0 ? "+" : ""}${f(100 * d, 1)}${u} <span class="muted">[${f(100 * lo, 1)}, ${f(100 * hi, 1)}]</span>`);
    const ok = (x) => (x == null ? `<span class="muted">보고만</span>` : okChip(x, "통과", "불통과"));
    const setup = T(["항목", "내용"], [
      ["입력", "샘플 = 한 객체의 한 시점. 맥락 C(지도·신호·시간대) + 단서 K(과거 3초 궤적의 속도·가감속·회전율 등)"],
      ["학습 목표", "다음 3초 행동 클래스 y — 차량 STOP·KEEP·TURN_L·TURN_R / 보행자 STOP·KEEP·TURN·CROSS_START"],
      ["데이터", "개발 세트를 선택 부분(학습·설계)과 점검 부분(평가)으로 로그 단위 분할. 최종 확인은 새 데이터 eval3"],
      ["하려는 것", "분류 정확도 향상이 아니라, 학습한 분포를 '기대'로 쓰고 기대에서 벗어난 정도(놀람)를 새 분류 축으로 쓰는 것"]]);
    const models = T(["모델", "방법", "역할"], [
      ["사전확률 P_prior(y | C)", "맥락 칸별 빈도 + 계층 축소 추정", "맥락만 본 기대"],
      ["단서 모델 P_cue(y | K)", "움직임 특징 로지스틱 회귀", "움직임만 본 기대"],
      ["결합 모델 P_joint(y | C, K)", "두 확률의 로그 + 곱 16개를 입력으로 한 로지스틱 회귀", "둘을 함께 본 기대"],
      ["공통", "5-fold 교차 적합(OOF), 보정 확인 ECE ≤ 0.016", "점수 = −log p 이므로 확률이 틀리면 점수 전체가 틀어짐"]]);
    const scores = T(["점수", "정의", "ML 관점의 의미"], [
      ["L0", "−log P_prior(y)", "맥락만 쓴 모델의 샘플별 로그 손실"],
      ["L1", "−log P_joint(y)", "결합 모델의 샘플별 로그 손실"],
      ["<b>V_L1 초과 (주 점수)</b>", "L1 − 그 클래스의 평균 L1", "클래스 기저율 효과를 뺀 손실. 그냥 L1은 드문 클래스가 상위권 독점"],
      ["B_k", "단서 그룹 부분집합 32개 재학습 → Shapley 값", "손실을 단서 그룹별로 분해 — 어느 단서가 '배신'했는가"],
      ["D", "KL(P_joint ‖ P_prior)", "결과 전에 계산되는 두 모델 예측의 차이"],
      ["s_t · A · τ", "0.5초 이동량의 혼합 가우시안 우도 − 엔트로피, A = 최대/합, τ = 첫 초과→근접 반응", "시간 축 이상 탐지"]]);
    const evald = T(["요소", "내용"], [
      ["채점표", "정답 라벨이 없으므로 궤적에서 직접 계산하는 트랙 쿼리 12종(급정지, 후진, 끼어들기 등)"],
      ["숨긴 범주", "가장 드문 4개(후진·경로 진입·급정지·급가속)는 설계에 쓰지 않고 채점에만 사용. 성능을 보기 전에 빈도 규칙으로 선정 — 보지 못한 클래스(open-set) 평가"],
      ["지표", "재현율@5% — 점수 상위 5%를 골랐을 때 숨긴 사건을 찾은 비율(라벨링 예산 고정 상황의 데이터 마이닝 지표)"],
      ["기준선", "무작위 · 알려진 범주 규칙 · 단서 불확실성 H(P_cue) · 등속/CTRV 예측 잔차(물리 오차 기반 이상 탐지)"],
      ["불확실성", "로그 단위 부트스트랩 200회 95% 구간(같은 주행의 샘플 상관 반영)"],
      ["과적합 방지", "판정 기준을 결과 보기 전에 configs/expviol.yaml에 고정(P0). 최종 확인은 새 데이터에서 1회"]]);
    const dev = T(["단계", "질문", "수치", "판정"], [
      ["관문 1 (H0)", "모델이 단서를 실제로 쓰는가", "NLL 차량 0.56→0.28, 보행자 0.81→0.26 · 기여 속도 44/52%, 물리 외삽 41/41%", ok(true)],
      ["H1 직교성", "위반 점수가 기존 범주와 겹치지 않는가", "Cramér's V 차량 ≤ 0.08, 보행자 구역 0.23", `${okChip(true, "차량 통과", "")} ${okChip(false, "", "보행자 불통과")}`],
      ["H3 강건성", "모델·학습 도시가 바뀌어도 순위가 같은가", "Kendall τ 모델 간 0.67~0.95, 도시 간 0.71~0.87", ok(true)],
      ["시간 축", "갑작스러움이 위반 크기와 다른 축인가", "ρ(A, V_L1) −0.04 / 0.04", ok(true)],
      ["관문 2 (실험 A)", "숨긴 범주를 잔차보다 더 찾는가", "제안 36.0% vs 등속 잔차 46.1% (−10.1%p [−21.7, +4.3])", ok(false)],
      ["상보성 (탐색)", "둘이 찾는 사건이 다른가", "후진 제안 75% vs 잔차 0% · 급정지 9% vs 86% · 결합 62.7%", `<span class="muted">결합 가설 도출</span>`],
      ["H-D", "D가 조기 경보에 보태는가", "기동 시작 재현율 @FPR 5%: D 추가 +0.5%p", ok(false)],
      ["조기 경보 (탐색)", "단서 불확실성이 물리 기준선에 보태는가", "물리 대비 차량 +15%p, 보행자 +36%p", `<span class="muted">eval3 가설로 등록</span>`]]);
    const e3 = V ? T(["가설", "수치 [95% 구간]", "판정"], [
      ["<b>P1: 결합 − CTRV 잔차, 재현율@5%</b>", ci(V.P1.diff, V.P1.lo, V.P1.hi), ok(V.P1.passed)],
      ["S1: 결합 − 등속 잔차", ci(V.S1.diff, V.S1.lo, V.S1.hi), ok(V.S1.passed)],
      ["S2: 제안 점수만 찾은 숨긴 사건 비율", ci(V.S2.value, V.S2.lo, V.S2.hi, "%"), ok(V.S2.passed)],
      ["S3: 제안 단독 − CTRV", ci(V.S3.diff, V.S3.lo, V.S3.hi), ok(null)],
      ["S4: 기동 조기 신호 (단서 불확실성 − 물리)", `보행자 ${ci(V.S4_pedestrian.diff, V.S4_pedestrian.lo, V.S4_pedestrian.hi)} · 차량 ${ci(V.S4_vehicle.diff, V.S4_vehicle.lo, V.S4_vehicle.hi)}`, `${ok(V.S4_pedestrian.passed)} ${ok(V.S4_vehicle.passed)}`],
      ["S5: 갑작스러움과 위반 크기 독립", `ρ ${f(V.S5_vehicle.rho, 2)} / ${f(V.S5_pedestrian.rho, 2)}`, ok(V.S5_vehicle.passed && V.S5_pedestrian.passed)]]) : empty("eval3 결과 없음");
    const MC = E.metrics_cls || [], TYB = `<div class="evmlty filters">${Object.entries(TYN).map(([k, l]) => `<button type="button" data-t="${k}" aria-pressed="${k === EVML_TY}">${l}</button>`).join("")}</div>`;
    const DSB = `<div class="evmlds filters">${["개발 세트 (점검 부분)", "eval3"].map((k) => `<button type="button" data-d="${esc(k)}" aria-pressed="${k === EVML_DS}">${k}</button>`).join("")}</div>`;
    const dv = MC.filter((r) => r.dataset === "개발 세트 (점검 부분)");
    const mOrder = [["사전확률", "var(--neutral)"], ["단서", "var(--series-2)"], ["결합", "var(--series-1)"]];
    const accChart = (key, nm) => gBars(["차량", "보행자"], mOrder.map(([m, c]) => ({ name: m, color: c, vals: ["vehicle", "pedestrian"].map((t) => { const r = dv.find((x) => x.type === t && x.model === m); return r ? r[key] : null; }) })),
      { w: 420, h: 220, ref: key === "accuracy" ? ["vehicle", "pedestrian"].map((t) => (dv.find((x) => x.type === t) || {}).majority_baseline) : null, refName: key === "accuracy" ? "다수 클래스 기준선" : null });
    const mt = table([{ h: "데이터", f: (r) => r.dataset }, { h: "유형", f: (r) => TYN[r.type] }, { h: "모델", f: (r) => `<b>${r.model}</b>` },
      { h: "정확도", n: 1, f: (r) => pct(r.accuracy, 1) }, { h: "균형 정확도", n: 1, f: (r) => pct(r.balanced_accuracy, 1) }, { h: "macro-F1", n: 1, f: (r) => f(r.macro_f1, 3) },
      { h: "NLL", n: 1, f: (r) => f(r.nll, 3) }, { h: "ECE", n: 1, f: (r) => f(r.ece, 3) }, { h: "다수 클래스", n: 1, f: (r) => pct(r.majority_baseline, 1) }, { h: "샘플", n: 1, f: (r) => r.n.toLocaleString() }], MC);
    const CMr = (E.confusion || []).filter((r) => r.type === EVML_TY && r.dataset === EVML_DS);
    const labs = [...new Set(CMr.map((r) => r.true))];
    const cmT = table([{ h: "실제 \\ 예측", f: (r) => `<b>${r}</b>` }, ...labs.map((p) => ({ h: p, n: 1, f: (t) => { const x = CMr.find((y) => y.true === t && y.pred === p); return x ? `${x.n.toLocaleString()} <span class="muted">(${pct(x.row_share, 1)})</span>` : "—"; } }))], labs);
    const cal = (E.calib || []).filter((r) => r.type === EVML_TY);
    const calT = table([{ h: "데이터", f: (r) => r.dataset }, { h: "평균 확신도", n: 1, f: (r) => pct(r.confidence, 1) }, { h: "실제 정확도", n: 1, f: (r) => pct(r.accuracy, 1) }, { h: "샘플", n: 1, f: (r) => r.n.toLocaleString() }], cal);
    const perfBlock = `<div class="card"><div class="head"><h3>2-1. 모델 성능: 정확도 · 혼동 행렬 · 보정</h3></div>
      <p class="note">이 연구에서 분류 정확도는 목표가 아니라 <b>'기대'가 믿을 만한지</b>를 확인하는 점검이다. 정확도는 다수 클래스(KEEP·STOP)가 많아 기준선(점선)부터 높으므로, 드문 클래스까지 보는 <b>균형 정확도</b>와 확률 품질(NLL · ECE)을 함께 본다.</p>
      <div class="row2">${card("정확도 (개발 세트 점검 부분)", "점선 = 항상 가장 흔한 클래스를 고를 때", accChart("accuracy"), mt)}${card("균형 정확도 (클래스별 재현율 평균)", "드문 클래스(회전·횡단 시작)까지 고르게 맞히는가", accChart("balanced_accuracy"), mt)}</div>
      ${TYB}${DSB}
      <div class="row2">${card(`혼동 행렬 — 결합 모델 · ${TYN[EVML_TY]} · ${EVML_DS}`, "행 = 실제 행동, 열 = 예측(argmax), 칸 = 행 비율(그 행동 중 몇 %를 그렇게 예측했나). 대각선이 맞힌 비율", cmHeat(CMr, labs), cmT)}
      ${card(`보정 곡선 — 결합 모델 · ${TYN[EVML_TY]}`, "확신도 10구간(샘플 30개 이상). 대각선에 붙을수록 '80%라고 하면 실제로 80% 맞는' 확률 — 놀람 점수 −log p의 전제", calChart(cal), calT)}</div></div>`;
    const H0 = E.h0 || [], GN = { speed: "속도", physics: "물리 외삽", heading: "진행 방향", lateral: "횡방향", longitudinal: "종방향" };
    const gk = ["speed", "physics", "heading", "lateral", "longitudinal"];
    const shap = gBars(gk.map((k) => GN[k]), [["vehicle", "차량", "var(--series-1)"], ["pedestrian", "보행자", "var(--series-2)"]].map(([t, n, c]) => ({ name: n, color: c, vals: gk.map((k) => { const r = H0.find((x) => x.type === t && x.group === k); return r ? Math.max(0, r.share) : null; }) })), { max: 0.6, w: 520 });
    const AR = E.expA_recall || [], HQ = ["reverse", "sudden_stop", "hard_accel", "path_entry"];
    const meanR = (m) => { const v = HQ.map((q) => (AR.find((x) => x.method === m && x.query === q) || {}).recall).filter((x) => x != null); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
    const dm = [["proposed_primary(V_L1_excess)", "제안 단독", "var(--series-2)"], ["residual_cv", "등속 잔차 (관문 2 비교 대상)", "var(--neutral)"]];
    const expA = gBars(HQ.map((q) => EV_Q[q]).concat(["평균"]), dm.map(([m, n, c]) => ({ name: n, color: c, vals: HQ.map((q) => (AR.find((x) => x.method === m && x.query === q) || {}).recall).concat([meanR(m)]) })), { w: 560 });
    const LD = (E.early_D || []).filter((r) => r.target === "tgt_onset" && Math.abs(r.fpr_target - 0.05) < 1e-9);
    const lm = ["M0 물리", "M1 +단서 H", "M2 +사전 엔트로피", "M3 +D"];
    const ladder = gBars(["물리만", "+ 단서 H", "+ 맥락 엔트로피", "+ D"], [["vehicle", "차량", "var(--series-1)"], ["pedestrian", "보행자", "var(--series-2)"]].map(([t, n, c]) => ({ name: n, color: c, vals: lm.map((m) => (LD.find((x) => x.type === t && x.model === m) || {}).recall ?? null) })), { max: 0.6, w: 520 });
    const devCharts = `<div class="row2">${card("관문 1 · 단서 그룹별 기여 비율 (Shapley)", "결합 모델의 NLL 개선을 단서 그룹으로 나눈 몫. 속도와 물리 외삽이 대부분", shap)}${card("관문 2 · 숨긴 범주 재현율@5% (개발 세트)", "제안 단독은 후진을, 잔차는 급정지·급가속을 찾는다 — 상보성의 근거", expA)}</div>
      ${card("P4b · 기동 시작 재현율 @FPR 5% — 모델 사다리", "모델을 하나씩 쌓을 때. 단서 H에서 크게 오르고, D(마지막)는 거의 0", ladder)}`;
    const DC = E.detect_confusion || [];
    const dcm = [["proposed", "제안 (V_L1 초과)"], ["residual_ctrv", "CTRV 잔차"], ["maxrank_ctrv", "결합 (max-rank)"]];
    const rr = E.eval3 ? E.eval3.results : [];
    const evFound = table([{ h: "숨긴 범주", f: (q) => `<b>${EV_Q[q]}</b>` }, { h: "사건", n: 1, f: (q) => { const x = rr.find((y) => y.kind === `재현율 ${q}` && y.method === "proposed" && Math.abs(y.budget - 0.05) < 1e-9); return x ? x.n_events : "—"; } },
      ...dcm.map(([m, n]) => ({ h: `${n} 찾음 / 놓침`, n: 1, f: (q) => { const x = rr.find((y) => y.kind === `재현율 ${q}` && y.method === m && Math.abs(y.budget - 0.05) < 1e-9); if (!x) return "—"; const k = Math.round(x.value * x.n_events); return `<b>${k}</b> / ${x.n_events - k} <span class="muted">(${pct(x.value, 0)})</span>`; } }))], HQ);
    const rv = (q, m) => (rr.find((y) => y.kind === (q ? `재현율 ${q}` : "평균 재현율") && y.method === m && Math.abs(y.budget - 0.05) < 1e-9) || {}).value ?? null;
    const e3Bar = gBars(HQ.map((q) => EV_Q[q]).concat(["평균 (P1)"]), EV_M.map(([m, n, c]) => ({ name: n, color: c, vals: HQ.map((q) => rv(q, m)).concat([rv(null, m)]) })), { w: 560 });
    const e3Charts = `<div class="row2">${card("eval3 · 숨긴 범주별 재현율@5%", "사전 등록 주 지표(P1)의 구성. 사건 단위(객체 하나의 사건 = 1건), 범주별 재현율의 평균", e3Bar)}${card("eval3 · 범주별 찾음 / 놓침 (사건 단위)", "상위 5% 예산 안에 그 사건의 샘플이 하나라도 들어오면 '찾음'", evFound)}</div>
      <div class="card"><div class="head"><h3>eval3 · 탐지 혼동 행렬 (샘플 단위, 유형 안 상위 5% = 경보) — ${TYN[EVML_TY]}</h3></div>
      <p class="note">숨긴 범주를 모두 합쳐 샘플 단위로 센 표다. 차량 숨긴 샘플의 대부분이 급정지·급가속이라 <b>잔차가 강한 범주에 가중</b>되고, 그래서 여기서는 결합이 CTRV보다 낮다. 사전 등록 지표(P1)는 <b>범주별 사건 재현율의 평균</b>이라 드문 후진도 같은 무게를 받는다 — 두 표의 차이가 '보완'의 의미(잔차 사각지대를 메우되 잔차 강세 범주에서는 약간 손해)다. 기저율이 0.15~1.5%라 정확도는 모든 방법이 94~95%로 거의 같아 비교 지표로 쓰지 않는다.</p>
      <div class="row3">${dcm.map(([m, n]) => { const r = DC.find((x) => x.type === EVML_TY && x.method === m); return r ? card(n, "", detCM(r)) : ""; }).join("")}</div></div>`;
    return `<div class="grid">
      <div class="callout"><b>한 문장 요약:</b> 행동 분포 모델의 손실(기대 위반)은 물리 예측 오차와 <b>상보적인</b> 이상 신호이고, 둘을 결합하면 라벨링 예산 5%에서 보지 못한 사건 범주를 더 많이 찾는다${V ? ` (eval3 +${f(100 * V.P1.diff, 1)}%p)` : ""}. 흐름: 확률 모델로 '기대'를 만들고 → 기대에서 벗어난 정도를 점수로 매기고 → 그 점수가 찾기 어려운 사건을 같은 예산에서 더 찾는지 비교했다.</div>
      <div class="row2">${card("1. 문제 설정", "", setup)}${card("2. 모델: 기대를 만드는 세 개의 확률 모델", "", models)}</div>
      ${perfBlock}
      ${card("3. 점수: 기대 위반을 수치로", "", scores)}
      ${card("4. 평가 설계: 정답이 없는 문제를 채점하는 방법", "", evald)}
      ${devCharts}
      ${card("5. 개발 세트 단계별 결과", "관문 2 실패의 해석: 잔차는 물리 예측 오차라 속도가 크게 변하는 사건(급정지·급가속)을, 기대 위반은 행동 클래스 수준의 이탈이라 물리량 변화는 작지만 행동이 예상과 다른 사건(후진)을 찾는다. 그래서 두 순위의 최댓값(max-rank) 결합을 주 방법으로 사전 등록했다", dev)}
      ${card("6. 확인: eval3 (라스베이거스 신규 클립, 1회 실행)", "모든 모델은 개발 세트로만 학습해 고정한 뒤 적용", e3)}
      ${e3Charts}
      ${card("7. 결론", "", `<ol class="steps">
        <li>기대 위반 점수는 <b>단독 이상 탐지기로는 물리 잔차보다 약하다</b> (개발 세트 −10%p, eval3 −12%p).</li>
        <li>대신 잔차와 오차 구조가 다른 신호라서, <b>결합하면 같은 예산에서 숨긴 범주를 9~10%p 더 찾는다</b> — 새 데이터에서 사전 등록 기준으로 확인.</li>
        <li>위반 점수는 모델 종류와 학습 도시에 강건하고, 크기와 갑작스러움은 서로 다른 축이다.</li>
        <li><b>한계:</b> 라스베이거스 한 도시 · 자체 정의한 운동학 쿼리로 채점(외부 정답 Argoverse 2 + RefAV 확인 필요) · 사람 검토(H2 사람 타당도, 실험 B 새 유형 수율)는 이번 실험에서 제외하고 데이터 기반 분석만으로 결론을 냄(2026-12-17).</li></ol>`)}
    </div>`;
  }
  // ── 간단한 마크다운 렌더러 (코드 설명 탭: reports/expectation_violation_code_guide.md) ──
  function mdInline(t) {
    let h = esc(t);
    h = h.replace(/`([^`]+)`/g, "<code>$1</code>");
    h = h.replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
    // 링크: 대시보드에서는 열 수 없으므로 텍스트 + 경로(작게)
    h = h.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (m, a, u) => `<code title="${u.replace(/^\.\.\//, "")}">${a}</code>`);
    return h.replace(/\\\|/g, "|");
  }
  function mdBlock(src) {
    const L = src.split("\n"); let i = 0, h = "";
    while (i < L.length) {
      const l = L[i];
      if (l.startsWith("```")) { const buf = []; i++; while (i < L.length && !L[i].startsWith("```")) buf.push(L[i++]); i++; h += `<pre class="codeblk">${esc(buf.join("\n"))}</pre>`; continue; }
      if (l.startsWith("|")) {
        const rows = []; while (i < L.length && L[i].startsWith("|")) rows.push(L[i++]);
        const cells = (r) => r.trim().replace(/^\|/, "").replace(/\|$/, "").split(/(?<!\\)\|/).map((c) => c.trim());
        const head = cells(rows[0]), body = rows.slice(2).map(cells);
        h += `<table><thead><tr>${head.map((c) => `<th>${mdInline(c)}</th>`).join("")}</tr></thead><tbody>${body.map((r) => `<tr>${r.map((c) => `<td>${mdInline(c)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
        continue;
      }
      if (/^> ?/.test(l)) { const q = []; while (i < L.length && /^> ?/.test(L[i])) q.push(L[i++].replace(/^> ?/, "")); h += `<blockquote class="mdq">${mdInline(q.join(" "))}</blockquote>`; continue; }
      if (/^#{3,4} /.test(l)) { h += `<h4 class="mdh">${mdInline(l.replace(/^#+ /, ""))}</h4>`; i++; continue; }
      if (/^\s*- /.test(l)) { const it = []; while (i < L.length && /^\s*- /.test(L[i])) { const m = L[i++].match(/^(\s*)- (.*)$/); it.push([m[1].length > 0, m[2]]); } h += `<ul class="mdl">${it.map(([sub, x]) => `<li${sub ? ' class="sub"' : ""}>${mdInline(x)}</li>`).join("")}</ul>`; continue; }
      if (/^\d+\. /.test(l)) { const it = []; while (i < L.length && /^\d+\. /.test(L[i])) it.push(L[i++].replace(/^\d+\. /, "")); h += `<ol class="mdl">${it.map((x) => `<li>${mdInline(x)}</li>`).join("")}</ol>`; continue; }
      if (l.trim() === "") { i++; continue; }
      const buf = []; while (i < L.length && L[i].trim() !== "" && !/^(```|\||\s*- |#|\d+\. |>)/.test(L[i])) buf.push(L[i++]);
      if (buf.length) h += `<p>${mdInline(buf.join(" "))}</p>`; else i++;
    }
    return h;
  }
  function vSvEvCode(v) {
    const md = v.code_guide;
    if (!md) return empty("reports/expectation_violation_code_guide.md 없음");
    const parts = md.split(/\n(?=## )/);
    const intro = parts[0].replace(/^# .*\n/, "");
    const cards = parts.slice(1).map((sec) => { const nl = sec.indexOf("\n"); return card(sec.slice(3, nl).trim(), "", `<div class="mdbody">${mdBlock(sec.slice(nl + 1))}</div>`); }).join("");
    return `<div class="grid"><div class="callout">${mdInline(intro.trim().replace(/\n/g, " "))} <span class="muted">· 원본 reports/expectation_violation_code_guide.md (경로에 마우스를 올리면 파일 위치)</span></div>${cards}</div>`;
  }
  function vSvEvRev(v) {
    const md = v.review_trend;
    if (!md) return empty("reports/expectation_violation_review_trend.md 없음");
    const parts = md.split(/\n(?=## )/);
    const cards = parts.slice(1).map((sec) => { const nl = sec.indexOf("\n"); return card(sec.slice(3, nl).trim(), "", `<div class="mdbody">${mdBlock(sec.slice(nl + 1))}</div>`); }).join("");
    return `<div class="grid">
      <div class="callout warn"><b>참고용 · 이번 실험에 반영하지 않음.</b> 사용자 결정(2026-12-17)으로 기대 위반 축 실험의 결론은 사람 검토(H2 평정, 실험 B) 없이 <b>데이터 기반 분석만으로</b> 냈습니다. 이 탭의 수치는 중간까지 판정한 38개(전체 135개의 28%)의 기술 통계이며, 어떤 가설 판정·계획서 결과·다른 탭에도 쓰이지 않습니다. 출처 키를 열었으므로 이 135개 풀은 더 이상 블라인드 검토가 아닙니다.</div>
      ${cards}
      <div class="muted">원본 reports/expectation_violation_review_trend.md · 계획서 20절</div>
    </div>`;
  }
  function vSvRefav(v) {
    const md = v.refav_plan;
    if (!md) return empty("reports/refav_external_validation_plan.md 없음");
    const parts = md.split(/\n(?=## )/);
    const cards = parts.slice(1).map((sec) => { const nl = sec.indexOf("\n"); return card(sec.slice(3, nl).trim(), "", `<div class="mdbody">${mdBlock(sec.slice(nl + 1))}</div>`); }).join("");
    return `<div class="grid">
      <div class="callout warn"><b>설계만 · 미실행 (2026-12-17).</b> Argoverse 2 + RefAV 정답으로 기대 위반 축의 보완 주장(eval3 P1 +8.8%p)을 외부에서 다시 확인하는 실험 설계입니다. 데이터는 아직 받지 않았고, 아래 수치는 모두 계획값입니다. 시작하려면 P0(파일 목록·정답 공개 여부 확인 → 다운로드 크기 승인 → 사전 고정)부터 진행합니다.</div>
      ${cards}
      <div class="muted">원본 reports/refav_external_validation_plan.md</div>
    </div>`;
  }
  function vSvMined(v) {
    const md = v.mined_plan;
    if (!md) return empty("reports/mined_data_analysis_plan.md 없음");
    const parts = md.split(/\n(?=## )/);
    const cards = parts.slice(1).map((sec) => { const nl = sec.indexOf("\n"); return card(sec.slice(3, nl).trim(), "", `<div class="mdbody">${mdBlock(sec.slice(nl + 1))}</div>`); }).join("");
    return `<div class="grid">
      <div class="callout"><b>실행 완료 (2026-12-17) · 결과는 맨 아래 9절.</b> 사전 규칙 판정: 정제 기본 아님 · 세 학습 대상 모두 "범위 축소"(예측 불가형 93~100%, 데이터 부족형 0%) · NPS 보류 아님 · eval3 재현 통과(Spearman 0.96/0.97). 아래 1~8절은 설계 원문입니다.<br><span class="muted">설계 요약:</span> 하류 효용 실험("고른 데이터를 학습에 더하면 모델이 좋아지는가") 전에, 기대 위반 ∨ 잔차 결합 순위가 어떤 데이터를 고르는지 분석해 학습 대상·넣는 방식·평가를 정하는 설계입니다. 아래 판정 규칙과 일정은 모두 계획값이며, 시작하려면 D0(판정 규칙 고정)부터 진행합니다.</div>
      ${cards}
      <div class="muted">원본 reports/mined_data_analysis_plan.md</div>
    </div>`;
  }
  function vSvSimv(v) {
    const md = v.sim_plan;
    if (!md) return empty("reports/sim_validation_plan.md 없음");
    const parts = md.split(/\n(?=## )/);
    const cards = parts.slice(1).map((sec) => { const nl = sec.indexOf("\n"); return card(sec.slice(3, nl).trim(), "", `<div class="mdbody">${mdBlock(sec.slice(nl + 1))}</div>`); }).join("");
    return `<div class="grid">
      <div class="callout warn"><b>전제 미충족 · 시작하지 않음 (2026-12-17).</b> 하류 효용 a안에서 U1이 불통과했습니다. 아래는 설계 원문입니다.<br><span class="muted">설계 요약:</span> 하류 효용 실험이 통과한 경우에만 시작하는 시뮬레이터 최종 검증 설계입니다. 플래너는 고정하고 예측기만 바꿔, 고른 데이터로 학습한 예측기가 폐루프에서 잔차 사각지대 장면의 사고·근접을 줄이는지 봅니다. S1 미니 폐루프(주, CPU, $0) → S2 AlpaSim(선택, GPU). AlpaSim 가능성은 로컬 소스 읽기로만 확인했고 실행하지 않았습니다.</div>
      ${cards}
      <div class="muted">원본 reports/sim_validation_plan.md</div>
    </div>`;
  }
  function vSvDu(v) {
    const md = v.du_plan;
    if (!md) return empty("reports/downstream_utility_plan.md 없음");
    const parts = md.split(/\n(?=## )/);
    const cards = parts.slice(1).map((sec) => { const nl = sec.indexOf("\n"); return card(sec.slice(3, nl).trim(), "", `<div class="mdbody">${mdBlock(sec.slice(nl + 1))}</div>`); }).join("");
    return `<div class="grid">
      <div class="callout warn"><b>a안(최소 직접 검정) 실행 · U1 불통과 (2026-12-17).</b> 고른 데이터에 숨긴 범주가 무작위의 약 10배 들어갔지만, 예측기 오차는 숨긴 범주 평균 −0.026 m [−0.089, +0.041](잔차 대비)로 거의 변하지 않았고 전체 오차는 +0.9% 나빠졌습니다. 마이닝의 가치는 발견·검토 우선순위·평가 세트에 머문다고 보고, 시뮬레이터 검증은 시작하지 않습니다. 결과는 맨 아래 10절. <br><span class="muted">설계 요약:</span> 기대 위반 ∨ 잔차로 고른 데이터를 학습에 더하면, 같은 양의 잔차·무작위 데이터보다 예측기가 숨긴 범주에서 더 좋아지는지 보는 실험 설계입니다. 걸러낸 데이터 분석이 끝난 뒤 학습 대상을 확정해 시작하고, 통과하면 시뮬레이터 검증으로 넘어갑니다. 아래 기준과 일정은 모두 계획값입니다.</div>
      ${cards}
      <div class="muted">원본 reports/downstream_utility_plan.md</div>
    </div>`;
  }
  function vSvEvRep(v) {
    const md = v.final_report;
    if (!md) return empty("reports/expectation_violation_report.md 없음");
    const parts = md.split(/\n(?=## )/);
    const head = parts[0].replace(/^# .*\n/, "");
    const cards = parts.slice(1).map((sec) => { const nl = sec.indexOf("\n"); return card(sec.slice(3, nl).trim(), "", `<div class="mdbody">${mdBlock(sec.slice(nl + 1))}</div>`); }).join("");
    return `<div class="grid">
      <div class="callout"><b>기대 위반 축 연구 — 최종 보고서 · 실험 종료 (2026-12-17).</b> 본 연구와 후속 탐색 모두 마무리(데이터 기반 결론). eval3 사전 등록 확인에서 보완 주장 통과(+8.8%p). 같은 날 후속 탐색: 차로 맥락·회전 진단 효과 없음, 고른 데이터를 학습에 더해도 예측기 개선 없음(하류 효용 U1 불통과) → 마이닝의 쓸모는 발견·검토 우선순위·평가 세트. 시뮬레이터 검증은 시작하지 않음.</div>
      <div class="card mdbody">${mdBlock(head.trim())}</div>
      ${cards}
      <div class="muted">원본 reports/expectation_violation_report.md · 상세 기록 reports/expectation_violation_plan.md</div>
    </div>`;
  }
  function vSvRepur(v) {
    const md = v.repurpose_plan;
    if (!md) return empty("reports/repurpose_plan.md 없음");
    const parts = md.split(/\n(?=## )/);
    const cards = parts.slice(1).map((sec) => { const nl = sec.indexOf("\n"); return card(sec.slice(3, nl).trim(), "", `<div class="mdbody">${mdBlock(sec.slice(nl + 1))}</div>`); }).join("");
    return `<div class="grid">
      <div class="callout"><b>c1·c2 실행 완료 · c3 설계만 (2026-12-17).</b> c2 감시기: 보행자 재현율@10% 물리 대비 +9.4%p [+5.9, +13.0] 통과, 차량 이득 없음. 고른 데이터를 학습이 아닌 용도로 쓰는 세 안(평가·스트레스 테스트 세트 / 실시간 예측 실패 감시기 / 시뮬레이션 시나리오 씨앗)과 우선순위입니다. c1 스트레스 세트는 data/runs/expviol/stress_set/ (결과 4절), c2 결과 5절.</div>
      ${cards}
      <div class="muted">원본 reports/repurpose_plan.md · 데이터 카드 data/runs/expviol/stress_set/README.md</div>
    </div>`;
  }
  function vSvEvOv(v) {
    const md = v.ev_overview;
    if (!md) return empty("reports/ev_results_overview.md 없음");
    const parts = md.split(/\n(?=## )/);
    const head = parts[0].replace(/^# .*\n/, "").trim();
    const verdictChip = (h) => h.replace(/<td>(<b>)?(통과|보행자 통과|완료)(<\/b>)?( \(개발 판정\))?<\/td>/g, (m) => m.replace("<td>", '<td class="okc">'))
      .replace(/<td>(<b>)?(불통과|불통과 → 상보성 발견|범위 축소)(<\/b>)?<\/td>/g, (m) => m.replace("<td>", '<td class="badc">'));
    const cards = parts.slice(1).map((sec) => { const nl = sec.indexOf("\n"); return card(sec.slice(3, nl).trim(), "", `<div class="mdbody">${verdictChip(mdBlock(sec.slice(nl + 1)))}</div>`); }).join("");
    return `<div class="grid">
      <div class="callout">${mdInline(head)}</div>
      ${cards}
      <div class="muted">원본 reports/ev_results_overview.md · 각 항목의 자세한 내용은 오른쪽 탭들</div>
    </div>`;
  }
  function vSvRevs(v) {
    const S = v.review_screens || [];
    if (!S.length) return empty("검토 화면 정보 없음");
    const ctl = (r) => window.__EMBED__ ? "" : (r.live ? `<button type="button" class="revbtn" data-act="stop" data-port="${r.port}">끄기</button>` : `<button type="button" class="revbtn on" data-act="start" data-port="${r.port}">켜기</button>`);
    const live = (r) => (r.live ? `<a href="http://127.0.0.1:${r.port}/" target="_blank" rel="noopener">http://127.0.0.1:${r.port}</a> <span class="pill ok">켜짐</span>` : `<span class="muted">:${r.port}</span> <span class="pill">꺼짐</span>`) + " " + ctl(r);
    const prog = (r) => r.n_total == null ? "—" : `${r.n_done} / ${r.n_total}` + (r.n_total ? ` <span class="muted">(${Math.round(100 * r.n_done / r.n_total)}%)</span>` : "");
    const cards = S.map((r) => `<div class="card"><h3 style="margin:0 0 6px">${esc(r.name)} <span class="muted" style="font-weight:400">· ${esc(r.stage)}</span></h3>
      <table><tbody>
        <tr><td style="width:120px" class="muted">주소</td><td>${live(r)}</td></tr>
        <tr><td class="muted">목적</td><td>${esc(r.purpose)}</td></tr>
        <tr><td class="muted">진행</td><td>${prog(r)}</td></tr>
        <tr><td class="muted">상태</td><td>${esc(r.status)}</td></tr>
        <tr><td class="muted">블라인드 키</td><td>${esc(r.blind)}</td></tr>
        <tr><td class="muted">쓰임</td><td>${esc(r.used)}</td></tr>
        <tr><td class="muted">실행 · 저장</td><td><code>python ${esc(r.script)}</code> · <code>${esc(r.csv)}</code></td></tr>
      </tbody></table></div>`).join("");
    const summary = table([{ h: "화면", f: (r) => esc(r.name) }, { h: "단계", f: (r) => esc(r.stage) }, { h: "진행", f: prog }, { h: "상태", f: (r) => esc(r.status) }, { h: "서버", f: (r) => (r.live ? `<a href="http://127.0.0.1:${r.port}/" target="_blank" rel="noopener">:${r.port} 켜짐</a>` : `:${r.port} 꺼짐`) + " " + ctl(r) }], S);
    return `<div class="grid">
      <div class="callout">프로젝트의 사람 검토 화면 모음입니다. 진행 수는 판정 파일만 집계하고, 블라인드 출처 키는 열지 않습니다. 서버 켜짐 여부는 대시보드를 갱신한 시점 기준입니다(스냅샷에서는 링크가 동작하지 않을 수 있음). 아래 두 화면(최종 모델 · 벡터맵)은 실험 종료 뒤 재검토·확인 실험용이며, 기대 위반 축 실험 결론에는 쓰지 않습니다.</div>
      <div class="revmsg muted">${window.__EMBED__ ? "스냅샷 화면에서는 서버를 켜고 끌 수 없습니다. python scripts/dashboard.py 로 연 모니터에서 쓰세요." : "켜기·끄기는 미리 등록한 검토 스크립트만 실행·종료합니다. 판정 파일은 그대로 남습니다."}</div>
      ${card("한눈에", "", summary)}
      ${cards}
    </div>`;
  }
  function vSvCam(v) {
    const md = v.camera_plan;
    if (!md) return empty("reports/camera_pilot_plan.md 없음");
    const parts = md.split(/\n(?=## )/);
    const cards = parts.slice(1).map((sec) => { const nl = sec.indexOf("\n"); return card(sec.slice(3, nl).trim(), "", `<div class="mdbody">${mdBlock(sec.slice(nl + 1))}</div>`); }).join("");
    return `<div class="grid">
      <div class="callout warn"><b>분석·설계만 · 미실행 (2026-12-17).</b> 카메라 데이터(방향지시등·브레이크등·후진등·보행자 몸 방향)를 더하면 최종 모델의 결론이 달라질 수 있는지 분석하고, 30 클립 파일럿의 설계와 비용을 비교한 문서입니다. 다운로드(약 64 GB + VLM 가중치 5~6 GB)는 승인 전이라 하지 않았습니다.</div>
      ${cards}
      <div class="muted">원본 reports/camera_pilot_plan.md · 선행 조사 reports/visual_cue_feasibility.md</div>
    </div>`;
  }
  function vSvCore(v) {
    const md = v.core_summary;
    if (!md) return empty("reports/core_summary.md 없음");
    const parts = md.split(/\n(?=## )/);
    const head = parts[0].replace(/^# .*\n/, "").trim();
    const cards = parts.slice(1).map((sec) => { const nl = sec.indexOf("\n"); return card(sec.slice(3, nl).trim(), "", `<div class="mdbody">${mdBlock(sec.slice(nl + 1))}</div>`); }).join("");
    return `<div class="grid">
      <div class="callout"><b>nur-suprise 핵심 요약 (2026-12-17).</b> Surprise 구상과 실패 → 기대 위반 축 + 시간 축으로 도출한 결론 → 최종 계산 방법(머신러닝 관점 · 코드 흐름)을 한 문서로 줄였습니다.</div>
      <div class="card mdbody">${mdBlock(head)}</div>
      ${cards}
      <div class="muted">원본 reports/core_summary.md · 자세한 내용은 "기대 위반 · 결과 한눈에", "기대 위반 · 최종 보고서", "Surprise 계산 방법" 탭</div>
    </div>`;
  }
  function bindRevs(root) {
    const el = root.querySelector('.svsub[data-sub="revs"]');
    if (!el) return;
    el.querySelectorAll(".revbtn").forEach((b) => b.addEventListener("click", async () => {
      const act = b.dataset.act, port = b.dataset.port;
      el.querySelectorAll(".revbtn").forEach((x) => (x.disabled = true));
      const msg = el.querySelector(".revmsg"); msg.textContent = `:${port} ${act === "start" ? "켜는" : "끄는"} 중…`;
      let res;
      try { res = await (await fetch(`/api/review/${act}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ port: Number(port) }) })).json(); }
      catch (e) { res = { ok: false, msg: String(e) }; }
      try { const j = await (await fetch("/api/monitor", { cache: "no-store" })).json(); if (!j.error) DATA = j; } catch (e) { /* 그대로 둠 */ }
      el.innerHTML = vSvRevs(DATA.surprise_v2); bindTips(el); bindToggles(el); bindRevs(root);
      const m2 = el.querySelector(".revmsg"); m2.textContent = `:${port} ${res.ok ? "✓" : "✗"} ${res.msg}`; m2.style.color = res.ok ? "" : "var(--warn-ink)";
    }));
  }
  function bindEvMl(root) {
    const rer = () => { const el = root.querySelector('.svsub[data-sub="evml"]'); el.innerHTML = vSvEvMl(DATA.surprise_v2); bindTips(el); bindToggles(el); bindEvMl(root); };
    root.querySelectorAll(".evmlty button").forEach((b) => b.addEventListener("click", () => { EVML_TY = b.dataset.t; rer(); }));
    root.querySelectorAll(".evmlds button").forEach((b) => b.addEventListener("click", () => { EVML_DS = b.dataset.d; rer(); }));
  }
  let GL_Q = "";
  function vSvGloss(v) {
    const G = v.glossary;
    if (!G || !G.length) return empty("reports/glossary.md 없음");
    const q = GL_Q.trim().toLowerCase();
    const rows = q ? G.filter((t) => (t.term + " " + t.desc).toLowerCase().includes(q)) : G;
    const secs = [...new Set(rows.map((t) => t.section))];
    const body = secs.map((sec) => card(sec, "", table([{ h: "용어", f: (r) => `<b>${esc(r.term)}</b>` }, { h: "뜻", f: (r) => esc(r.desc) }], rows.filter((t) => t.section === sec)))).join("");
    return `<div class="grid">
      <div class="filters gl"><input type="search" placeholder="용어 검색 (예: TTC, 초과, eval3)" value="${esc(GL_Q)}" aria-label="용어 검색" style="min-width:280px"> <span class="muted">${rows.length} / ${G.length}개 · 원본 reports/glossary.md</span></div>
      ${body || empty("검색 결과 없음")}
    </div>`;
  }
  let CG_Q = "";
  function vSvFlow(v) {
    const F = v.core_flow;
    if (!F || !F.parts) return empty("configs/core_flow.yaml 없음");
    const tone = (t) => /불통과|실패|없음|못 함|안 됨/.test(t) ? "fl-bad" : /통과|확인|완료|유효|고정/.test(t) ? "fl-ok" : "";
    const boxHtml = (d) => `<div class="fl-box${d.accent ? " fl-acc" : ""}${d.conclusion ? " fl-end" : ""}">
        <div class="fl-no">${esc(d.no)}</div><div class="fl-t">${esc(d.title)}</div>
        ${d.verdict ? `<div class="fl-v ${tone(d.verdict)}">${esc(d.verdict)}</div>` : ""}
        <ul>${d.findings.map((f) => `<li>${esc(f)}</li>`).join("")}</ul></div>`;
    const part = (P) => {
      const st = P.stages, r1 = st.slice(0, 4), r2 = st.slice(4, 8).reverse();
      const row = (arr, dir) => arr.map((d, i) => boxHtml(d) + (i < arr.length - 1 ? `<div class="fl-ar">${dir}</div>` : "")).join("");
      return card(P.title, "", `<p class="muted" style="margin:0 0 12px">${esc(P.summary)}</p>
        <div class="fl-grid">${row(r1, "→")}</div>
        <div class="fl-down"><span>↓</span></div>
        <div class="fl-grid">${row(r2, "←")}</div>`);
    };
    return `<div class="grid">
      <div class="callout"><b>연구 전체 흐름.</b> 1부(Surprise 구상 → 위험 검증 → 질문 전환)와 2부(기대 위반 축 + 시간 축 → eval3 확인 → 후속)를 단계별 판정과 핵심 발견으로 정리했습니다. 위 줄은 왼쪽 → 오른쪽, 아래 줄은 오른쪽 → 왼쪽으로 읽습니다. 굵은 테두리 = 불통과·전환점 또는 핵심 확인 단계.</div>
      ${F.parts.map(part).join("")}
      <div class="muted">원본 configs/core_flow.yaml</div>
    </div>`;
  }
  function vSvCoreGloss(v) {
    const G = v.core_glossary;
    if (!G || !G.length) return empty("reports/core_glossary.md 없음");
    const q = CG_Q.trim().toLowerCase();
    const rows = q ? G.filter((t) => (t.term + " " + t.desc).toLowerCase().includes(q)) : G;
    const secs = [...new Set(rows.map((t) => t.section))];
    const body = secs.map((sec) => card(sec, "", table([{ h: "용어", f: (r) => `<b>${esc(r.term)}</b>` }, { h: "뜻", f: (r) => esc(r.desc) }], rows.filter((t) => t.section === sec)))).join("");
    return `<div class="grid">
      <div class="callout">핵심 요약(reports/core_summary.md)을 읽기 위한 점수 · 평가 용어 20개와 머신러닝 기본 개념을 모았습니다. 프로젝트 전체 용어 81개는 "용어" 탭에 있습니다.</div>
      <div class="filters cgl"><input type="search" placeholder="검색 (예: 엔트로피, 재현율, OOF)" value="${esc(CG_Q)}" aria-label="핵심 용어 검색" style="min-width:280px"> <span class="muted">${rows.length} / ${G.length}개 · 원본 reports/core_glossary.md</span></div>
      ${body || empty("검색 결과 없음")}
    </div>`;
  }
  function bindCoreGloss(root) {
    const inp = root.querySelector('.svsub[data-sub="cgloss"] .cgl input');
    if (!inp) return;
    inp.addEventListener("input", () => {
      CG_Q = inp.value; const el = root.querySelector('.svsub[data-sub="cgloss"]'); const pos = inp.selectionStart;
      el.innerHTML = vSvCoreGloss(DATA.surprise_v2); bindCoreGloss(root);
      const n = el.querySelector(".cgl input"); n.focus(); n.setSelectionRange(pos, pos);
    });
  }
  function bindGloss(root) {
    const inp = root.querySelector('.svsub[data-sub="gloss"] .gl input');
    if (!inp) return;
    inp.addEventListener("input", () => {
      GL_Q = inp.value; const el = root.querySelector('.svsub[data-sub="gloss"]'); const pos = inp.selectionStart;
      el.innerHTML = vSvGloss(DATA.surprise_v2); bindGloss(root);
      const n = el.querySelector(".gl input"); n.focus(); n.setSelectionRange(pos, pos);
    });
  }
  function bindDr(root) {
    const rer = () => { const el = root.querySelector('.svsub[data-sub="dr"]'); el.innerHTML = vSvDr(DATA.surprise_v2); bindTips(el); bindToggles(el); bindDr(root); };
    root.querySelectorAll(".drty button").forEach((b) => b.addEventListener("click", () => { DR_TY = b.dataset.t; rer(); }));
  }
  function vSvLongtail(v) {
    const L = v.longtail;
    if (!L) return empty("data/runs/surprise_v2/longtail/ 없음 — scripts/39_longtail_joint.py, 40_longtail_map.py 실행");
    const ax = LT_AX;
    const vt = table([{ h: "축", f: (r) => `<b>${LT_N[r.axis]}</b>` }, { h: "롱테일 샘플", n: 1, f: (r) => r.n_tail.toLocaleString() },
      { h: "T1 기본 영역 재현", f: (r) => `${okChip(r.T1_base_pass_frac >= 0.8, "통과", "미흡")} 기준 통과 ${pct(r.T1_base_pass_frac, 0)} · 중앙 차이 ${pct(r.T1_base_median_reldiff, 0)}` },
      { h: "T1 군집 재현", f: (r) => `${okChip(r.T1_cluster_ari >= 0.6, "통과", "미흡")} k=${r.T1_k} · ARI ${f(r.T1_cluster_ari, 2)}` },
      { h: "T3 꼬리 의존성 λ(10%)", f: (r) => `${okChip(!r.T3_independent, "위험과 연결", "독립")} ${f(r.T3_lambda10, 2)} [${f(r.T3_lo, 2)}, ${f(r.T3_hi, 2)}]` },
      { h: "T4 도시 간 순위 상관", n: 1, f: (r) => `${f(r.T4_rho_city, 2)} (${r.T4_n_regions}개 영역)` }], L.verdict);
    const ov = table([{ h: "두 축", f: (r) => `${LT_N[r.a]} · ${LT_N[r.b]}` }, { h: "롱테일 겹침 (자카드)", n: 1, f: (r) => `${f(r.jaccard, 2)} ${r.jaccard > 0.5 ? okChip(false, "", "0.5 초과 — 묶어 보고") : ""}` }], L.overlap);
    const jn = table([{ h: "유형", f: (r) => (r.agent_type === "vehicle" ? "차량" : "보행자") }, { h: "맥락", n: 1, f: (r) => f(r.prior, 3) }, { h: "단서", n: 1, f: (r) => f(r.cue, 3) }, { h: "풀링", n: 1, f: (r) => f(r.pool, 3) }, { h: "결합", n: 1, f: (r) => f(r.joint, 3) }], L.joint_nll);
    const axb = `<div class="ltax filters">${Object.entries(LT_N).map(([k, l]) => `<button type="button" data-a="${k}" aria-pressed="${k === ax}">${l}</button>`).join("")}</div>`;
    const kb = `<div class="ltkind filters">${[["base", "기본 영역 (단계 × 유형 × 행동)"], ["cluster", "군집 영역"]].map(([k, l]) => `<button type="button" data-k="${k}" aria-pressed="${k === LT_KIND}">${l}</button>`).join("")}</div>`;
    const src = (LT_KIND === "base" ? L.regions : L.clusters).filter((r) => r.axis === ax).sort((a, b) => b.risk_ratio - a.risk_ratio);
    const bar = (r) => { const sc = (z) => Math.max(0, Math.min(100, ((z - 0.25) / 1.75) * 100)); return `<span class="rbar"><i style="left:${sc(r.risk_ratio_lo)}%;width:${Math.max(1, sc(r.risk_ratio_hi) - sc(r.risk_ratio_lo))}%"></i><b style="left:${sc(r.risk_ratio)}%"></b><u style="left:${sc(1)}%"></u></span>`; };
    const rt = table([{ h: "영역", f: (r) => `<b>${esc(LT_KIND === "base" ? ltRegion(r.region) : ltCluster(r))}</b>` },
      { h: "샘플", n: 1, f: (r) => r.n.toLocaleString() }, { h: "놀람 (nats)", n: 1, f: (r) => f(r.surprise_nats, 2) },
      { h: "다른 축 분위 (맥락/단서/결합)", n: 1, f: (r) => `${f(r.ctx_q, 2)} / ${f(r.cue_q, 2)} / ${f(r.joint_q, 2)}` },
      { h: "라스베이거스", n: 1, f: (r) => pct(r.lv_share, 0) },
      { h: "위험 배율 (rel_w, 평범 대비)", f: (r) => `${bar(r)} ${f(r.risk_ratio, 2)} [${f(r.risk_ratio_lo, 2)}, ${f(r.risk_ratio_hi, 2)}]` },
      { h: "지금 위험 높음", n: 1, f: (r) => pct(r.risk_now_high) }, { h: "E1", n: 1, f: (r) => pct(r.e1_obj, 2) }, { h: "미니 폐루프 사건", n: 1, f: (r) => pct(r.e2_obj, 2) },
      ...(LT_KIND === "base" ? [{ h: "선택/점검 차이", n: 1, f: (r) => (r.share_reldiff == null ? "—" : `${r.share_reldiff < 0.2 ? "" : "⚠ "}${pct(r.share_reldiff, 0)}`) }] : [])], src);
    return `<div class="grid">
      <div class="callout">0단계 롱테일 지도: Surprise 세 축(맥락·단서·결합)마다 롱테일(유형별 상위 5%)을 영역으로 나누고, 영역마다 점수 벡터와 위험(rel_w)과의 관계를 잰다. 개발 세트 탐색, 기준은 결과 보기 전 고정 (decisions.csv).</div>
      ${card("판정 요약 (T1~T4)", "T1 재현성 · T3 꼬리 의존성 · T4 도시 간. T2 겹침과 결합 모델 NLL은 아래 표.", vt)}
      <div class="row2">${card("T2 축 간 롱테일 겹침", "자카드 > 0.5 이면 두 축을 묶어 보고 (사전 고정)", ov)}${card("결합 모델 (L1) — OOF 평균 NLL", "풀링 = 두 모델 로그 확률만, 결합 = 곱(상호작용) 추가. 낮을수록 좋음", jn)}</div>
      ${card("꼬리 의존성: 축의 롱테일이 위험의 꼬리와 이어지는가", "1보다 크면 그 축의 롱테일에서 위험 상위 객체가 기대보다 많다. 95% 구간은 로그 부트스트랩 300회.", ltLambda(L.tail_dep))}
      ${axb}
      <div class="row2">
        ${card(`위험 관계도 — ${LT_N[ax]}`, "열마다 위험 분위 분포를 전체 분포(독립일 때의 기대)와 비교. 점선 오른쪽 한 칸(상위 5%)이 롱테일.", ltHeat(L.relation_grid, ax))}
        ${card(`축 분위별 지금 위험 높음 비율 — ${LT_N[ax]}`, "간격 5 m 미만 또는 TTC 3초 미만인 샘플 비율", ltCurve(L.relation_curve, ax))}
      </div>
      <div class="card"><h3>영역별 점수 벡터 — ${LT_N[ax]}</h3><p class="note">위험 배율 = 영역의 rel_w 평균 / 평범(세 축 모두 80% 미만) 평균. 막대는 95% 구간, 세로선은 1. 위험 배율 순.</p>${kb}${rt}</div>
    </div>`;
  }
  const rerenderLt = (root) => { const el = root.querySelector('.svsub[data-sub="longtail"]'); el.innerHTML = vSvLongtail(DATA.surprise_v2); bindTips(el); bindToggles(el); bindLt(root); };
  function bindLt(root) {
    root.querySelectorAll(".ltax button").forEach((b) => b.addEventListener("click", () => { LT_AX = b.dataset.a; rerenderLt(root); }));
    root.querySelectorAll(".ltkind button").forEach((b) => b.addEventListener("click", () => { LT_KIND = b.dataset.k; rerenderLt(root); }));
  }

  function bindSurprise(root) {
    root.querySelectorAll(".subnav button").forEach((btn) => btn.addEventListener("click", () => {
      SV_SUB = btn.dataset.sub;
      root.querySelectorAll(".subnav button").forEach((x) => x.setAttribute("aria-selected", String(x === btn)));
      root.querySelectorAll(".svsub").forEach((x) => (x.hidden = x.dataset.sub !== SV_SUB));
    }));
    root.querySelectorAll(".ilist button").forEach((btn) => btn.addEventListener("click", () => {
      SV_ITEM = btn.dataset.item;
      root.querySelectorAll(".ilist button").forEach((x) => x.setAttribute("aria-current", String(x === btn)));
      root.querySelector(".sv-detail").innerHTML = svDetail(DATA.surprise_v2, SV_ITEM);
    }));
    bindAxes(root);
    bindLt(root);
    bindRm(root);
    bindDr(root);
    bindGloss(root);
    bindEvMl(root);
    bindRevs(root);
    bindCoreGloss(root);
    root.querySelectorAll(".svfilters button").forEach((btn) => btn.addEventListener("click", () => {
      root.querySelectorAll(".svfilters button").forEach((x) => x.setAttribute("aria-pressed", String(x === btn)));
      const k = btn.dataset.f, v = DATA.surprise_v2, it = v.items || [];
      const match = (s) => k === "all" || (k === "cand" && ["adopted", "candidate", "partial"].includes(s)) || (k === "todo" && ["next", "planned", "running"].includes(s)) || k === s;
      root.querySelector(".sv-items").innerHTML = table([{ h: "순위", n: 1, f: (r) => r.rank }, { h: "항목", f: (r) => `<b>${esc(r.id)}</b> ${esc(r.name)}` }, { h: "11절", f: (r) => (r.in_plan ? "포함" : "—") },
        { h: "상태", f: (r) => chip(r.status) }, { h: "결과·근거", f: (r) => esc(r.result || "") }], it.filter((r) => match(r.status)));
    }));
    root.querySelectorAll('input[type="checkbox"][data-k]').forEach((cb) => {
      try { const sv = localStorage.getItem(cb.dataset.k); if (sv != null) cb.checked = sv === "1"; } catch (e) { /* 저장소 없음 */ }
      cb.addEventListener("change", () => { try { localStorage.setItem(cb.dataset.k, cb.checked ? "1" : "0"); } catch (e) { /* 무시 */ } });
    });
  }


  /* ── Surprise 계산 방법 탭 ── */
  let M_SUB = "code";
  const fmtT = (t) => esc(t).replace(/`([^`]+)`/g, "<code>$1</code>");
  const mBlocks = (bs) => (bs || []).map((b) => {
    if (b.p) return `<p>${fmtT(b.p)}</p>`;
    if (b.ul) return `<ul>${b.ul.map((x) => `<li>${fmtT(x)}</li>`).join("")}</ul>`;
    if (b.pre) return `<div class="formula">${esc(b.pre)}</div>`;
    if (b.table) return `<div class="tbl" style="margin-top:0"><table><thead><tr>${b.table.cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${b.table.rows.map((r) => `<tr>${r.map((c, i) => `<td>${i === 0 ? `<b>${fmtT(c)}</b>` : fmtT(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
    return "";
  }).join("");
  function vMethod(d) {
    const m = d.method;
    if (!m) return empty("configs/surprise_method.yaml 없음");
    const link = (c) => `<a href="vscode://file${esc(m.repo)}/${esc(c.path)}:${c.line}" title="VS Code 에서 열기">${esc(c.path)}:${c.line} <span>${esc(c.name)}</span></a>`;
    const codeView = (m, traitsTitle) => `<div class="grid"><div class="callout">${esc(m.intro)}</div><div class="flow">${esc(m.flow)}</div><p class="note" style="margin:0">${esc(m.cache)} 코드 위치를 누르면 VS Code 에서 해당 줄이 열린다.</p>
      ${(m.stages || []).map((s) => `<div class="card"><div class="stg"><div class="num">${esc(s.n)}</div><div class="mtext"><h3 style="margin:0 0 6px">${esc(s.title)}</h3>
        <div class="codes">${(s.code || []).map(link).join("")}</div>${mBlocks(s.blocks)}</div></div></div>`).join("")}
      <div class="card mtext"><h3>${traitsTitle}</h3><ul>${(m.traits || []).map((x) => `<li>${fmtT(x)}</li>`).join("")}</ul></div></div>`;
    const mlView = (ml) => `<div class="grid"><div class="callout">${esc(ml.summary)}</div>
      ${(ml.sections || []).map((s) => `<div class="card mtext"><h3 style="margin:0 0 8px">${esc(s.title)}</h3>${mBlocks(s.blocks)}</div>`).join("")}</div>`;
    const L = m.latest || {};
    const views = { code: codeView(m, "코드로 본 v1 의 특징"), ml: mlView(m.ml || {}),
      code2: m.latest ? codeView(L, "코드로 본 최신판의 특징") : empty("configs/surprise_method_latest.yaml 없음"),
      ml2: m.latest ? mlView(L.ml || {}) : empty("configs/surprise_method_latest.yaml 없음") };
    const subs = [["code", "코드 흐름 (5단계)"], ["ml", "머신러닝 관점"], ["code2", "코드 흐름 (최신: 롱테일 지도 + 기대 위반 · 시간 축)"], ["ml2", "머신러닝 관점 (최신)"]];
    return `<div class="subnav" role="tablist" aria-label="계산 방법 하위 탭">${subs.map(([k, l]) => `<button type="button" role="tab" data-msub="${k}" aria-selected="${k === M_SUB}">${l}</button>`).join("")}</div>
      ${subs.map(([k]) => `<div class="msub" data-msub="${k}" ${M_SUB === k ? "" : "hidden"}>${views[k]}</div>`).join("")}`;
  }
  function bindMethod(root) {
    root.querySelectorAll(".subnav button").forEach((btn) => btn.addEventListener("click", () => {
      M_SUB = btn.dataset.msub;
      root.querySelectorAll(".subnav button").forEach((x) => x.setAttribute("aria-selected", String(x === btn)));
      root.querySelectorAll(".msub").forEach((x) => (x.hidden = x.dataset.msub !== M_SUB));
    }));
  }

  /* ── render & data ── */
  const VIEWS = { overview: vOverview, data: vData, transfer: vTransfer, planning: vPlanning, surprise: vSurprise, method: vMethod, log: vLog };
  let DATA = null;
  function render() {
    if (!DATA) return;
    for (const [k, fn] of Object.entries(VIEWS)) {
      const el = $("#" + k);
      try { el.innerHTML = fn(DATA); } catch (e) { el.innerHTML = empty("표시 오류: " + e.message); console.error(e); }
      bindTips(el); bindToggles(el);
      if (k === "surprise") bindSurprise(el);
      if (k === "method") bindMethod(el);
    }
    $("#updated").textContent = (window.__EMBED__ ? "스냅샷 " : "갱신 ") + dt(DATA.generated);
  }
  async function load() {
    if (window.__EMBED__) { DATA = window.__EMBED__; return render(); }
    try { const r = await fetch("/api/monitor", { cache: "no-store" }); const j = await r.json(); if (j.error) throw new Error(j.error); DATA = j; render(); }
    catch (e) { $("#overview").innerHTML = empty("데이터를 불러오지 못함: " + e.message); }
  }
  document.querySelectorAll("nav button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll("nav button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
    Object.keys(VIEWS).forEach((k) => ($("#" + k).hidden = k !== b.dataset.tab));
    history.replaceState(null, "", "#" + b.dataset.tab);
  }));
  const start = location.hash.slice(1);
  if (VIEWS[start]) document.querySelector(`nav button[data-tab="${start}"]`).click();
  $("#refresh").addEventListener("click", load);
  $("#theme").addEventListener("click", () => {
    const cur = document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    document.documentElement.dataset.theme = cur === "dark" ? "light" : "dark";
  });
  if (window.__EMBED__) $("#refresh").hidden = true; else setInterval(load, 15000);
  load();
})();
