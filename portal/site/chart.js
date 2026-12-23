/* The nomogram, the noise drawing and the bars. The rule is K >= (ln M - ln a) / ln(1/q).
   Left scale: one logarithmic scale, the accepted risk a below 1 and the number of looks M above 1.
   Right scale: K, from 0 at the top downwards. The arm runs from a on the left scale to K = 0 on the right one
   and carries q at the fraction L / (L + c) of its length, with L = ln(1/q) and c = (length of one K) / (length of one ln unit).
   Then M, q and the exact K lie on one straight line, whatever a is. */
(() => {
  'use strict';
  const $ = (s) => document.querySelector(s), ln = Math.log, LO = ln(0.001), HI = ln(1e5), KMAX = 16;
  const S = (tag, at = {}, ...kids) => { const e = document.createElementNS('http://www.w3.org/2000/svg', tag); for (const k in at) e.setAttribute(k, at[k]); e.append(...kids); return e; };
  const st = { M: 100, q: 0.2, a: 0.05 };
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x)), num = (x) => x.toLocaleString('en-GB'), f1 = (x) => +x.toFixed(1);
  const exact = () => (ln(st.M) - ln(st.a)) / -ln(st.q), whole = () => Math.max(1, Math.ceil(exact() - 1e-9));
  const pc = (p) => { const v = p * 100; return v >= 99.95 ? (p >= 1 - 1e-12 ? '100 %' : 'over 99.9 %') : v < 0.001 ? 'under 0.001 %' : `${+v.toFixed(v >= 1 ? 1 : v >= 0.1 ? 2 : 3)} %`; };
  /* chance of at least one series of K passes in M independent looks, by recursion over the looks */
  const chance = (M, q, K) => { if (K > M) return 0; const s = q ** K, P = new Float64Array(M + 1); P[K] = s; for (let n = K + 1; n <= M; n++) P[n] = P[n - 1] + (1 - P[n - K - 1]) * (1 - q) * s; return P[M]; };

  /* ---- the chart ---- */
  const box = $('#chart'), svg = S('svg'), scales = S('g', { 'aria-hidden': 'true' }), arm = S('g', { 'aria-hidden': 'true' }), index = S('g', { 'aria-hidden': 'true' }), clip = S('rect');
  svg.append(S('defs', {}, S('clipPath', { id: 'inside' }, clip)), scales, arm, index); box.append(svg);
  const nice = (v, d) => { const m = 10 ** Math.floor(Math.log10(v) + 1e-9), s = d < 0 && Math.abs(v / m - 1) < 1e-6 ? m / 10 : m; return +(Math.round(v / s + d) * s).toPrecision(6); };
  const grips = {
    M: { name: 'Looks at the run, M', lo: 1, hi: 1e5, get: () => st.M, put: (v) => { st.M = Math.round(clamp(v, 1, 1e5)); }, say: () => `${num(st.M)} looks`, key: (d) => nice(st.M, d) },
    a: { name: 'False alarms you accept, alpha', lo: 0.1, hi: 50, get: () => f1(st.a * 100), put: (v) => { st.a = clamp(v, 0.1, 50) / 100; }, say: () => `${f1(st.a * 100)} percent`, key: (d) => nice(st.a * 100, d) },
    q: { name: 'Chance that noise passes one look, q', lo: 0.1, hi: 95, get: () => +(st.q * 100).toFixed(2), put: (v) => { st.q = clamp(v, 0.1, 95) / 100; }, say: () => `${+(st.q * 100).toFixed(2)} percent`, key: (d) => { const v = st.q * 100; return v + d * (v < 1 || (v <= 1 && d < 0) ? 0.1 : 1); } },
    /* the reading end: M and a stay, q is the largest chance per look that this K allows */
    k: { name: 'Passes in a row, K', lo: 1, hi: 60, get: whole, put: (v) => { st.q = clamp(Math.floor(Math.exp(-(ln(st.M) - ln(st.a)) / v) * 1e4) / 1e4, 0.001, 0.95); }, say: () => `${whole()} in a row, exactly ${exact().toFixed(2)}`, key: (d) => clamp((d < 0 && exact() - Math.floor(exact()) > 0.02 && whole() > 1 ? Math.floor(exact()) + 1 : whole()) + d, 1, 60) },
  };
  for (const id of ['M', 'a', 'q', 'k']) {
    const g = grips[id]; g.el = S('g', { class: 'grip ' + id, role: 'slider', tabindex: 0, 'aria-label': g.name, 'aria-orientation': 'vertical', 'aria-valuemin': g.lo, 'aria-valuemax': g.hi },
      S('circle', { class: 'f', r: 18 }), S('circle', { class: 'o', r: 9.5 }), S('circle', { class: 'd', r: 2.6 }), S('circle', { class: 'hit', r: 25 }));
    svg.append(g.el);
    g.el.addEventListener('keydown', (e) => { const d = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1 }[e.key]; let v;
      if (d) v = g.key(d); else if (e.key === 'PageUp') v = g.get() * (id === 'k' ? 1 : 2) + (id === 'k' ? 5 : 0); else if (e.key === 'PageDown') v = id === 'k' ? g.get() - 5 : g.get() / 2; else if (e.key === 'Home') v = g.lo; else if (e.key === 'End') v = g.hi; else return;
      e.preventDefault(); svg.classList.remove('hand'); g.put(id === 'k' ? Math.max(1, v) : v); show(); });
    g.el.addEventListener('pointerdown', (e) => { if (e.button) return; e.preventDefault(); g.el.setPointerCapture(e.pointerId); svg.classList.add('hand'); g.el.focus({ preventScroll: true }); g.on = true; });
    g.el.addEventListener('pointermove', (e) => { if (g.on) { drag(id, at(e)); show(); } });
    for (const t of ['pointerup', 'pointercancel', 'lostpointercapture']) g.el.addEventListener(t, () => { g.on = false; });
  }
  let G;
  const at = (e) => { const r = svg.getBoundingClientRect(); return [(e.clientX - r.left) * G.W / r.width, (e.clientY - r.top) * G.H / r.height]; };
  const yL = (v) => G.yB - G.a * (ln(v) - LO), yR = (k) => G.yT + G.b * k;
  const onArm = (t) => { const y = yL(st.a); return [G.x0 + t * (G.x1 - G.x0), y + t * (G.yT - y)]; }, tq = (q) => { const L = -ln(q); return L / (L + G.c); };
  const drag = (id, [x, y]) => {
    if (id === 'M') grips.M.put(+Math.exp(LO + (G.yB - y) / G.a).toPrecision(2));
    if (id === 'a') { const v = Math.exp(LO + (G.yB - y) / G.a) * 100; grips.a.put(v > 10 ? Math.round(v) : v > 1 ? Math.round(v * 2) / 2 : Math.round(v * 10) / 10); }
    if (id === 'q') { const [ax, ay] = onArm(0), dx = G.x1 - ax, dy = G.yT - ay, t = clamp(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0.02, 0.9), v = Math.exp(-G.c * t / (1 - t)) * 100; grips.q.put(v > 10 ? Math.round(v) : v > 1 ? Math.round(v * 2) / 2 : Math.round(v * 10) / 10); }
    if (id === 'k') { let k = clamp((y - G.yT) / G.b, 0.25, KMAX); if (Math.abs(k - Math.round(k)) < 0.16 && k > 0.8) k = Math.round(k); grips.k.put(k); }
  };
  svg.addEventListener('click', (e) => { if (e.target.closest('.grip')) return; const [x, y] = at(e), [ax, ay] = onArm(0), L = Math.hypot(G.x1 - ax, G.yT - ay), off = Math.abs((G.x1 - ax) * (ay - y) - (ax - x) * (G.yT - ay)) / L;
    const id = x < G.x0 + 14 ? (y < yL(0.7) ? 'M' : 'a') : x > G.x1 - 14 ? 'k' : off < 34 ? 'q' : ''; if (id) { drag(id, [x, y]); show(); } });

  const text = (x, y, s, at = {}) => { const t = S('text', { x, y, ...at }); t.append(...[].concat(s)); return t; }, it = (s, size) => S('tspan', { class: 'it', ...(size ? { style: `font-size:${size}px` } : {}) }, s);
  function layout() {
    const W = Math.max(280, Math.round(box.clientWidth)), small = W < 560, tall = $('.right').offsetHeight - $('.legend').offsetHeight, H = small ? Math.round(clamp(W * 1.62, 500, 640)) : Math.round(clamp(tall || W * 0.86, 560, 760));
    G = { W, H, small, x0: small ? 72 : 104, x1: W - (small ? 46 : 70), yT: small ? 54 : 66, yB: H - (small ? 44 : 50) }; G.a = (G.yB - G.yT) / (HI - LO); G.b = (G.yB - G.yT) / KMAX; G.c = G.b / G.a;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`); for (const [k, v] of Object.entries({ x: 0, y: 0, width: W, height: G.yB + 16 })) clip.setAttribute(k, v);
    let big = '', fine = ''; const lab = S('g'), fs = small ? 13 : 15;
    for (let e = -3; e < 5; e++) for (let m = 1; m < 10; m++) { const v = m * 10 ** e, y = yL(v), l = m === 1 || m === 2 || m === 5; if (l) big += `M${G.x0} ${y}h-9`; else fine += `M${G.x0} ${y}h-6`;
      if (m < 3 || (m < 5 && !small)) for (let j = 1; j < (m < 2 ? 5 : 2); j++) fine += `M${G.x0} ${yL(v + j * (m < 2 ? 0.2 : 0.5) * 10 ** e)}h-4`;
      if (l) lab.append(text(G.x0 - 14, y, v < 0.99 ? `${+(v * 100).toPrecision(3)} %` : num(v), { 'text-anchor': 'end', 'dominant-baseline': 'central', style: `font-size:${fs}px` })); }
    big += `M${G.x0} ${yL(1e5)}h-9`; lab.append(text(G.x0 - 14, yL(1e5), small ? '100k' : num(1e5), { 'text-anchor': 'end', 'dominant-baseline': 'central', style: `font-size:${fs}px` }));
    for (let k = 0; k <= KMAX; k++) { big += `M${G.x1} ${yR(k)}h9`; if (k < KMAX) for (let j = 1; j < 5; j++) fine += `M${G.x1} ${yR(k + j / 5)}h5`; lab.append(text(G.x1 + 15, yR(k), String(k), { 'dominant-baseline': 'central', style: `font-size:${fs + 1}px` })); }
    const ts = small ? 15 : 17, t = (x, y, a, b, anchor = 'start') => text(x, y, [it(a, ts + 7), S('tspan', { dx: 5 }, b)], { 'text-anchor': anchor, style: `font-size:${ts}px;font-weight:600` });
    scales.replaceChildren(S('path', { class: 'ax', d: `M${G.x0} ${G.yT}V${G.yB}M${G.x1} ${G.yT}V${G.yB}` }), S('path', { class: 't1', d: big }), S('path', { class: 't2', d: fine }), lab,
      t(small ? 6 : 18, small ? 26 : 32, 'M', small ? 'looks' : 'looks at the run'), t(W - (small ? 6 : 18), small ? 26 : 32, 'K', small ? 'in a row' : 'passes in a row', 'end'), t(small ? 6 : 18, H - (small ? 12 : 15), 'α', small ? 'accepted risk' : 'false alarms you accept'), printed(small ? 18 : 25));
    show();
  }
  /* the rule, set in the empty corner under the arm */
  function printed(fs) {
    const w = fs * 5.9, x = G.x1 - (G.small ? 18 : 104) - w / 2, y = G.yB - fs * 2.2, s = `font-family:var(--text);font-size:${fs}px`, row = (x, y, a, at = {}) => text(x, y, a, { style: s, ...at });
    G.rule = [x - w / 2 - fs * 2, x + w / 2, y - fs * 1.3, y + fs * 1.3];
    return S('g', { class: 'printed' }, row(x - w / 2 - 8, y + fs * 0.32, [it('K', fs), ' ≥'], { 'text-anchor': 'end' }), S('path', { class: 'ax', d: `M${x - w / 2} ${y}h${w}` }), row(x, y - fs * 0.42, ['ln ', it('M', fs), ' − ln ', it('α', fs)], { 'text-anchor': 'middle' }), row(x, y + fs * 1.02, ['ln(1/', it('q', fs), ')'], { 'text-anchor': 'middle' }));
  }
  function drawArm() {
    const [ax, ay] = onArm(0), dx = G.x1 - ax, dy = G.yT - ay, L = Math.hypot(dx, dy), n = [-dy / L, dx / L]; let big = '', fine = ''; const lab = S('g');
    const tick = (q, len) => { const [x, y] = onArm(tq(q)); return `M${x.toFixed(2)} ${y.toFixed(2)}l${(n[0] * len).toFixed(2)} ${(n[1] * len).toFixed(2)}`; };
    for (let p = 1; p <= 95; p++) if (p % 10 && p !== 5 && p !== 1) { if (p < 10 || p % 5 === 0 || (p < 50 && !G.small) || (p < 30)) fine += tick(p / 100, p % 5 ? 4.5 : 7); }
    for (let p = 2; p < 10; p++) fine += tick(p / 1000, 4.5);
    for (const p of [90, 80, 70, 60, 50, 40, 30, 20, 10, 5, 1, 0.1]) { big += tick(p / 100, 10); const [x, y] = onArm(tq(p / 100)), o = G.small && p <= 1 ? -6 : 15; lab.append(text(x + n[0] * o, y + n[1] * o, `${p} %`, { class: 'halo', 'dominant-baseline': 'central', 'text-anchor': o < 0 ? 'end' : 'start', style: `font-size:${G.small ? 13 : 15}px` })); }
    const o = G.small ? 62 : 64, s = 0.05, [tx, ty] = onArm(s), title = text(0, 0, [it('q', G.small ? 22 : 24), S('tspan', { dx: 5 }, G.small ? 'chance per look' : 'chance that noise passes one look')], { class: 'halo', transform: `translate(${tx + n[0] * o} ${ty + n[1] * o}) rotate(${Math.atan2(dy, dx) * 180 / Math.PI})`, style: `font-size:${G.small ? 15 : 17}px;font-weight:600` });
    arm.replaceChildren(S('path', { class: 'ax', d: `M${ax} ${ay}L${G.x1} ${G.yT}` }), S('path', { class: 't1', d: big }), S('path', { class: 't2', d: fine }), lab, title);
  }
  function show(from) {
    const kx = exact(), K = whole(), yM = yL(st.M), y2 = yR(kx), [qx, qy] = onArm(tq(st.q)), up = y2 < yM, off = kx > KMAX + 0.3;
    drawArm();
    const dx = G.x1 - G.x0, dy = y2 - yM, L = Math.hypot(dx, dy), ux = dx / L, uy = dy / L, w = G.small ? 11 : 15, p = [[G.x0, yM], [G.x1, y2]];
    const poly = [[p[0][0] - uy * w, p[0][1] + ux * w], [p[1][0] - uy * w, p[1][1] + ux * w], [p[1][0] + uy * w, p[1][1] - ux * w], [p[0][0] + uy * w, p[0][1] - ux * w]].map((q) => q.map((v) => v.toFixed(1)).join()).join(' ');
    const lab = (x, y, s, c, a = 'start') => text(x, y, s, { class: 'halo ' + c, 'text-anchor': a });
    index.replaceChildren(S('g', { 'clip-path': 'url(#inside)' }, S('polygon', { class: 'ruler', points: poly }), S('path', { class: 'index', d: `M${p[0]}L${p[1]}` })),
      lab(G.x0 + 17, yM + (up ? 27 : -17), num(st.M), 'v s'), lab(G.x0 + 17, yL(st.a) + 24, `${+(st.a * 100).toFixed(2)} %`, 'v s'), lab(qx - 8, qy - 20, `${+(st.q * 100).toFixed(2)} %`, 'v s', 'end'));
    if (off) index.append(lab(G.x1 - 14, G.yB - 4, `K = ${num(K)}, below the scale`, 'v r', 'end'));
    else { if (G.small) index.append(lab(G.W - 6, G.H - 12, `exactly ${kx.toFixed(2)}`, 'v r', 'end')); else index.append(lab(G.x1 - 17, y2 + (up ? 28 : y2 + 30 < G.yB ? 30 : -24), kx.toFixed(2), 'v r', 'end')); if (K <= KMAX) index.append(S('path', { d: `M${G.x1 + 4.5} ${y2}V${yR(K)}`, class: 'index', style: 'stroke-width:4' }), S('circle', { cx: G.x1 + (G.small ? 24 : 30), cy: yR(K), r: 15, class: 'round', style: 'fill:var(--sheet)' }), text(G.x1 + (G.small ? 24 : 30), yR(K) + 0.5, String(K), { class: 'big', 'text-anchor': 'middle', 'dominant-baseline': 'central' })); }
    { const yy = (x) => yM + (x - G.x0) * dy / dx, r = G.rule, ys = [yy(r[0]), yy(r[1])]; scales.querySelector('.printed').classList.toggle('under', Math.max(...ys) > r[2] && Math.min(...ys) < r[3]); }
    const pos = { M: [G.x0, yM], a: [G.x0, yL(st.a)], q: [qx, qy], k: [G.x1, Math.min(y2, G.yB)] };
    for (const id in grips) { const g = grips[id]; g.el.setAttribute('transform', `translate(${pos[id].map((v) => v.toFixed(2))})`); g.el.setAttribute('aria-valuenow', g.get()); g.el.setAttribute('aria-valuetext', g.say()); }
    const F = { fM: st.M, fq: +(st.q * 100).toFixed(2), fa: +(st.a * 100).toFixed(2), fK: K }; for (const i in F) if (i !== from) $('#' + i).value = F[i];
    say(kx, K); noise(); bars();
  }
  const live = document.body.appendChild(Object.assign(document.createElement('p'), { className: 'hidden' })); live.setAttribute('aria-live', 'polite'); let wait;
  function say(kx, K) {
    const per = `${num(st.M)} ${st.M === 1 ? 'look' : 'looks'} and a chance of ${+(st.q * 100).toFixed(2)} % per look`, bound = Math.min(1, st.M * st.q ** K);
    const head = K === 1 ? 'One pass is enough.' : `Ask for ${num(K)} passes in a row.`;
    const body = K > st.M ? `That is longer than the run itself: with ${per}, no series can meet the rule. Take more looks or a stricter threshold.` : `With ${per}, noise then raises a false alarm in at most ${pc(bound)} of runs. The rule gives ${kx.toFixed(2)}${kx < K - 0.005 ? ', rounded up' : ''}.`;
    $('#answer').innerHTML = `<p><strong>${head}</strong> ${body}</p>`; clearTimeout(wait); wait = setTimeout(() => { live.textContent = `${head} ${body}`; }, 700);
  }
    for (const [i, id] of [['fM', 'M'], ['fq', 'q'], ['fa', 'a'], ['fK', 'k']]) { const f = $('#' + i), g = grips[id];
    f.addEventListener('input', () => { const v = parseFloat(f.value); if (v >= g.lo && v <= g.hi) { g.put(id === 'k' ? Math.round(v) : v); show(i); } }); f.addEventListener('blur', () => show()); }
  $('#print').addEventListener('click', () => print());

  /* ---- pure noise ---- */
  const ROWS = 24, MAXN = 120, ask = $('#ask'); let seed = 7, U;
  const fill = () => { let s = seed * 2654435761 >>> 0; const r = () => { s = s + 0x6D2B79F5 >>> 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; U = Array.from({ length: ROWS }, () => Float64Array.from({ length: MAXN }, r)); }; fill();
  function noise() {
    const el = $('#raster'), W = Math.max(280, el.clientWidth), n = Math.min(st.M, MAXN), K = +ask.value, h = W < 560 ? 12 : 14, w = (W - 16) / n, g = Math.min(1.5, w * 0.22); let a = '', b = '', lines = '', hits = 0, dots = '';
    for (let r = 0; r < ROWS; r++) { const y = r * h; let run = 0, hit = false; lines += `M0 ${y + h - 1.5}H${W - 16}`;
      for (let i = 0; i <= n; i++) { if (i < n && U[r][i] < st.q) { run++; continue; } if (run) { let d = ''; for (let j = i - run; j < i; j++) d += `M${(j * w).toFixed(2)} ${y + 1}h${(w - g).toFixed(2)}v${h - 4}h-${(w - g).toFixed(2)}z`; if (run >= K) { b += d; hit = true; } else a += d; } run = 0; }
      if (hit) { hits++; dots += `M${W - 10} ${y + h / 2 - 1.5}l8 -4.500v9z`; } }
    const s = S('svg', { viewBox: `0 0 ${W} ${ROWS * h}` }, S('path', { class: 'base', d: lines }), S('path', { class: 'm0', d: a }), S('path', { class: 'm1', d: b }), S('path', { class: 'm1', d: dots }));
    el.replaceChildren(s); el.setAttribute('aria-label', `${ROWS} rows of random marks, ${n} looks each. ${hits} rows hold ${K === 1 ? 'at least one pass' : `${K} passes in a row`}.`);
    $('#askOut').textContent = K; $('#count').textContent = `A false alarm in ${hits} of ${ROWS} runs.`;
    $('#rasterCap').innerHTML = `${ROWS} runs of pure noise, ${n === st.M ? `${n} looks each` : `the first ${n} of ${num(st.M)} looks`}. A red triangle marks a run with a false alarm. Random marks made by your browser with the <i>q</i> of the chart, not data from the study.`;
  }
  /* ---- chance for K = 1 to 10 ---- */
  function bars() {
    const el = $('#bars'), W = Math.max(280, el.clientWidth), small = W < 560, H = small ? 210 : 236, T = 26, B = H - 30, n = 10, w = W / n, sel = +ask.value, s = S('svg', { viewBox: `0 0 ${W} ${H}` }), yOf = (p) => B - (B - T) * p, said = [];
    s.append(S('path', { class: 'base', d: `M0 ${B}H${W}` }));
    for (let k = 1; k <= n; k++) { const p = chance(st.M, st.q, k), x = (k - 0.5) * w, y = yOf(p), v = p * 100, ly = Math.min(y - 7, B - 8) > yOf(st.a) - 4 ? yOf(st.a) - 8 : Math.min(y - 7, B - 8), l = v >= 99.95 ? '100' : v >= 10 ? v.toFixed(0) : v >= 0.95 ? v.toFixed(1) : v >= 0.1 ? v.toFixed(1) : v > 0 ? '<0.1' : '0'; said.push(`${k}: ${pc(p)}`);
      s.append(S('rect', { class: k === sel ? 'b1' : 'b0', x: x - w * 0.34, width: w * 0.68, y: Math.min(y, B - 1.5), height: Math.max(1.5, B - y) }), text(x, ly, small ? l : `${l} %`, { class: 'halo', 'text-anchor': 'middle', style: `font-size:${small ? 13 : 15}px;font-weight:600;stroke:var(--desk)${k === sel ? ';fill:var(--run)' : ''}` }), text(x, B + 21, String(k), { 'text-anchor': 'middle', style: `font-size:15px${k === sel ? ';font-weight:700;fill:var(--run)' : ''}` })); }
    const ya = yOf(st.a); s.append(S('path', { class: 'lim', d: `M0 ${ya}H${W}` }), text(W, ya - 31 > T ? ya - 31 : ya + 22, `${+(st.a * 100).toFixed(2)} % accepted`, { class: 'halo', 'text-anchor': 'end', style: 'font-size:15px;font-weight:600;fill:var(--set);stroke:var(--desk)' }));
    el.replaceChildren(s); el.setAttribute('aria-label', `Chance of a false alarm by number of passes in a row. ${said.join('; ')}.`);
  }
  ask.addEventListener('input', () => { noise(); bars(); }); $('#redraw').addEventListener('click', () => { seed++; fill(); noise(); });
  let last = 0; new ResizeObserver(() => { const w = box.clientWidth; if (w && w !== last) { last = w; layout(); } }).observe(box); layout();
  document.fonts?.ready.then(layout);
})();
