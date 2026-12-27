(() => {
  const el = id => document.getElementById(id);
  const {versions, results} = JSON.parse(el("benchmark-data").textContent);
  const params = new URLSearchParams(location.search);
  const format = value => value.toLocaleString("en-US");
  const percent = value => (100 * value).toFixed(1) + "%";
  const base = el("base-version");
  const chart = (fraction, direction) => `<span class="bar ${direction}"><i style="width:${fraction*100}%"></i></span>`;
  function choose(menu, value) {
    if ([...menu.options].some(o => o.value === value)) menu.value = value;
  }
  for (const row of versions) base.add(new Option(row.version,row.version));
  choose(base, "v0.1.1");
  let task = params.get("task") === "smoothing" ? "smoothing" : "scoring";
  choose(base, params.get("base"));
  function times() {
    const first = versions.find(v => v.version === base.value)[task].median;
    const max = Math.max(...versions.map(v => v[task].median));
    document.querySelectorAll("[data-task]").forEach(b => b.setAttribute("aria-pressed",b.dataset.task===task));
    el("times").innerHTML = versions.map(({version,[task]:r}) =>
      `<div class="time-row"><a href="https://github.com/dainakai/RA3D/releases/tag/${version}">${version}</a>
      ${chart(r.median/max,version===base.value ? "control" : "current")}
      <b>${r.median.toFixed(2)} s</b><span>${version===base.value?"基準":(first/r.median).toFixed(2)+"×"}</span></div>`).join("");
    el("time-note").textContent = (task==="scoring"
      ? "253,120 件の既存候補から 25,830 件を出力。5 回の中央値。"
      : "19,691 本の軌跡、1,222,682 観測点。自動選択を含む 3 回の中央値。")
      + " CPU 1 スレッド。短い棒ほど高速。倍率は基準版の時間を各版の時間で割った値です。";
    el("repeats").innerHTML = versions.map(v =>
      `<p><strong>${v.version}</strong>　${v[task].seconds.map(s=>s.toFixed(3)).join(" / ")} s</p>`).join("")
      + `<p>3 版共通の出力 SHA-256</p><code>${versions[0][task].output_sha256}</code>`;
  }
  const scene=el("scene"), protocol=el("protocol"), selection=el("selection");
  choose(scene,params.get("scene"));
  choose(protocol,params.get("protocol"));
  function ranges() {
    const n=results.find(r=>r.scene===scene.value).truth;
    const index=selection.selectedIndex;
    selection.replaceChildren(new Option(`上位 ${format(n)} 件`,`budget_${n}`),
      new Option(`上位 ${format(n*.9)} 件`,`budget_${n*.9}`),new Option("固定しきい値","fixed"));
    selection.selectedIndex=Math.max(index,0);
  }
  const names = {
    paper_aligned:["論文モデル＋深度補正","algorithm"], refit_projected:["再学習画像＋時刻と位置の補正","image-training"],
    trajectory_reference:["軌跡 v6＋学習時の順位","trajectory-only"], v6_original:["親子 3 粒子 v6","triplet-delays"],
    triplets:["親子 3 粒子 v6","triplet-delays"], onset_triplets:["速度と開始時刻を補正","triplet-onset"],
    onset_ranked_triplets:["3 粒子＋重複の順位補正","triplet-duplicates"], onset_ordinary:["2 検出器の併用","combined"],
    onset_alternatives:["併用＋両方の位置を保持","alternative-positions"]
  };
  const fields=["scene","method","protocol","selection","n","tp","truth","ap","threshold"];
  let rows;
  function update(sync=true) {
    times();
    const methods = Object.keys(names);
    rows=results.filter(r=>r.scene===scene.value && r.protocol===protocol.value &&
      r.selection===selection.value && methods.includes(r.method))
      .sort((a,b)=>methods.indexOf(a.method)-methods.indexOf(b.method));
    const fixed=selection.value==="fixed";
    el("tolerances").textContent = (protocol.value==="strict"
      ? "時刻差 ≤ 2 フレーム、XY ≤ 100 µm、深度差 ≤ 500 µm"
      : "時刻差 ≤ 5 フレーム、XY ≤ 350 µm、深度は不問") +
      `。正解 ${format(rows[0].truth)} 件。1 対 1 で照合。`;
    el("performance").innerHTML = `<div class="table-viewport" tabindex="0"><table>
      <thead><tr><th>検出方法</th><th>一致 / 確認数</th><th>再現率</th><th>未一致</th><th>見落とし</th><th>AP</th>${fixed?"<th>しきい値</th>":""}</tr></thead>
      <tbody>${rows.map(r=>`<tr><th scope="row"><a href="../${names[r.method][1]}/">${names[r.method][0]}</a></th>
      <td>${format(r.tp)} / ${format(r.n)}</td><td>${percent(r.tp/r.truth)} ${chart(r.tp/r.truth,"current")}</td>
      <td>${format(r.n-r.tp)}</td><td>${format(r.truth-r.tp)}</td><td>${r.ap.toFixed(5)}</td>
      ${fixed?`<td>${r.threshold.toFixed(6)}</td>`:""}</tr>`).join("")}</tbody></table></div>`;
    const query=new URLSearchParams({task,base:base.value,scene:scene.value,protocol:protocol.value,selection:selection.value});
    el("permalink").href=`?${query}#detectors`;
    if(sync) history.replaceState(null,"",`?${query}${location.hash}`);
  }
  ranges();
  choose(selection,params.get("selection"));
  update(false);
  scene.onchange=()=>{ranges();update();};
  for(const menu of [protocol,selection,base]) menu.onchange=()=>update();
  document.querySelectorAll("[data-task]").forEach(b=>b.onclick=()=>{task=b.dataset.task;update();});
  el("save").onclick=()=>{
    const text=["scene,method,protocol,selection,predicted_events,matched_events,truth_events,event_ap,threshold",
      ...rows.map(r=>fields.map(k=>r[k]).join(","))].join("\n")+"\n";
    const link=document.createElement("a");
    link.href=URL.createObjectURL(new Blob([text],{type:"text/csv;charset=utf-8"}));
    link.download=`ra3d-${scene.value}-${protocol.value}-${selection.value}.csv`;
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  };
})();
