/* 展示頁互動邏輯 — 純 vanilla JS，零外部相依 */
(function () {
  const D = window.DEMO_DATA;
  const $ = (s) => document.querySelector(s);
  const el = (t, c, h) => { const e = document.createElement(t); if (c) e.className = c; if (h != null) e.innerHTML = h; return e; };
  const esc = (s) => (s == null ? "" : String(s)).replace(/[&<>]/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[m]));

  /* ---------- 標題 / KPI ---------- */
  const m = D.meta;
  $("#orgBadge").textContent = m.org;
  $("#title").textContent = m.title;
  $("#subtitle").textContent = m.subtitle;
  $("#byline").textContent = `研究生 ${m.author}　·　指導教授 ${m.advisor}`;
  $("#footAuthor").textContent = `${m.org}　·　${m.author}　·　指導教授 ${m.advisor}`;
  $("#method").textContent = m.method;

  const kpis = [
    { v: m.headline_ex + "%", l: "整體執行準確率 EX（test × header）", big: true },
    { v: m.vram, l: "消費級 GPU 記憶體預算" },
    { v: m.train_samples.toLocaleString(), l: "訓練樣本（1500/View 平衡）" },
    { v: m.train_hours + " h", l: "三階段總訓練時長" },
  ];
  const kc = $("#kpis");
  kpis.forEach((k) => { const c = el("div", "kpi"); c.appendChild(el("div", "v" + (k.big ? " big" : ""), esc(k.v))); c.appendChild(el("div", "l", esc(k.l))); kc.appendChild(c); });

  /* ---------- 顏色規則 ---------- */
  function cls(pct, isOOD) {
    if (isOOD) return "terra";
    if (pct >= 95) return "sage";
    if (pct >= 90) return "";
    if (pct >= 80) return "gray";
    return "terra";
  }
  function barRow(name, sub, pct, valText, isOOD) {
    const row = el("div", "bar-row");
    row.appendChild(el("div", "nm", esc(name) + (sub ? ` <span class="sub">${esc(sub)}</span>` : "")));
    const tr = el("div", "bar-track"); const f = el("div", "bar-fill " + cls(pct, isOOD)); f.style.width = Math.max(2, pct) + "%"; tr.appendChild(f);
    row.appendChild(tr);
    row.appendChild(el("div", "val", valText != null ? valText : pct + "%"));
    return row;
  }

  /* ---------- 五模式 EX ---------- */
  const mb = $("#modeBars");
  D.modes.forEach((md) => {
    const ood = md.stage === "OOD";
    const sub = `${md.note}　·　提示詞 ${md.prompt_tokens} tok　·　階段 ${md.stage}`;
    mb.appendChild(barRow(md.label, sub, md.ex_pct, `${md.ex_pct}%`, ood));
  });

  /* ---------- 逐檢視表 / 逐難度（含模式切換） ---------- */
  function fillModeSel(sel) { D.modes.forEach((md, i) => { const o = el("option"); o.value = md.label; o.textContent = md.label; sel.appendChild(o); }); sel.value = "test × header"; }
  fillModeSel($("#viewModeSel")); fillModeSel($("#diffModeSel"));

  function renderViews(modeLabel) {
    const box = $("#viewBars"); box.innerHTML = "";
    (D.byView[modeLabel] || []).forEach((r) => box.appendChild(barRow(r.view, `${r.ex}/${r.count}`, r.pct, `${r.pct}%`, false)));
  }
  function renderDiffs(modeLabel) {
    const box = $("#diffBars"); box.innerHTML = "";
    const order = { easy: 0, medium: 1, hard: 2, extra: 3 };
    (D.byDifficulty[modeLabel] || []).slice().sort((a, b) => (order[a.diff] ?? 9) - (order[b.diff] ?? 9))
      .forEach((r) => box.appendChild(barRow(r.diff, `${r.ex}/${r.count}`, r.pct, `${r.pct}%`, false)));
  }
  $("#viewModeSel").addEventListener("change", (e) => renderViews(e.target.value));
  $("#diffModeSel").addEventListener("change", (e) => renderDiffs(e.target.value));
  renderViews("test × header"); renderDiffs("test × header");

  /* ---------- 案例瀏覽器 ---------- */
  const cases = D.cases;
  // 篩選下拉
  const views = [...new Set(cases.map((c) => c.v))].sort();
  const diffs = ["easy", "medium", "hard", "extra"].filter((d) => cases.some((c) => c.d === d));
  const fv = $("#fView"), fd = $("#fDiff");
  fv.appendChild(new Option("全部檢視表", "all"));
  views.forEach((v) => fv.appendChild(new Option(v, v)));
  fd.appendChild(new Option("全部難度", "all"));
  diffs.forEach((d) => fd.appendChild(new Option(d, d)));

  const CAP = 200;
  function filtered() {
    const q = $("#q").value.trim().toLowerCase();
    const v = fv.value, d = fd.value, r = $("#fRes").value;
    return cases.filter((c) => {
      if (v !== "all" && c.v !== v) return false;
      if (d !== "all" && c.d !== d) return false;
      if (r === "ok" && !c.ex) return false;
      if (r === "bad" && c.ex) return false;
      if (q && !(c.q.toLowerCase().includes(q) || c.g.toLowerCase().includes(q) || c.p.toLowerCase().includes(q))) return false;
      return true;
    });
  }
  function renderRows() {
    const list = filtered();
    const rows = $("#rows"); rows.innerHTML = "";
    list.slice(0, CAP).forEach((c) => {
      const tr = el("tr"); tr.dataset.id = c.id;
      tr.innerHTML = `<td>${esc(c.id)}</td><td><span class="tag">${esc(c.v.replace("V_", ""))}</span></td>`
        + `<td>${esc(c.d)}</td><td><span class="pill ${c.ex ? "ok" : "bad"}">${c.ex ? "✓" : "✗"}</span></td>`
        + `<td class="q-cell">${esc(c.q)}</td>`;
      tr.addEventListener("click", () => showDetail(c, tr));
      rows.appendChild(tr);
    });
    $("#count").textContent = `符合 ${list.length} 題` + (list.length > CAP ? `（顯示前 ${CAP}）` : "");
  }
  // 簡易 token 級差異標記（pred 相對 gold）
  function diffMark(gold, pred) {
    const gset = new Set(gold.split(/\s+/));
    return esc(pred).split(/(\s+)/).map((tok) => {
      const raw = tok.replace(/&lt;|&gt;|&amp;/g, "");
      return (tok.trim() && !gset.has(tok)) ? `<span class="df">${tok}</span>` : tok;
    }).join("");
  }
  function showDetail(c, tr) {
    document.querySelectorAll("#rows tr.sel").forEach((x) => x.classList.remove("sel"));
    if (tr) tr.classList.add("sel");
    const d = $("#detail");
    d.innerHTML = "";
    d.appendChild(el("div", "question", `#${esc(c.id)}　${esc(c.q)}`));
    d.appendChild(el("div", "", `<span class="tag">${esc(c.v)}</span> <span class="tag">${esc(c.d)}</span>` + (c.t != null ? ` <span class="tag">推論 ${c.t}s</span>` : "")));
    const vd = el("div", "verdicts");
    vd.innerHTML = `<span class="vb ${c.ex ? "y" : "n"}">EX ${c.ex ? "✓ 通過" : "✗ 失敗"}</span>`
      + `<span class="vb ${c.es ? "y" : "n"}">EM-string ${c.es ? "✓" : "✗"}</span>`
      + `<span class="vb ${c.ec ? "y" : "n"}">EM-component ${c.ec ? "✓" : "✗"}</span>`;
    d.appendChild(vd);
    d.appendChild(el("h3", null, "標準答案 SQL"));
    d.appendChild(el("pre", "sql", esc(c.g)));
    d.appendChild(el("h3", null, "模型實際輸出" + (c.ex ? "" : "（紅底＝與標準答案相異處）")));
    d.appendChild(el("pre", "sql", c.ex ? esc(c.p) : diffMark(c.g, c.p)));
  }
  ["input", "change"].forEach((ev) => { $("#q").addEventListener(ev, renderRows); });
  [fv, fd, $("#fRes")].forEach((s) => s.addEventListener("change", renderRows));
  renderRows();
})();
