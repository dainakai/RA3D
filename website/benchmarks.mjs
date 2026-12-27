import { resolve } from "node:path";

// The frozen numeric CSVs use unquoted fields. Fail on schema drift.
function table(text) {
  if (text.includes('"')) throw Error("Unexpected quotes in validation CSV");
  const [header, ...lines] = text.trim().split(/\r?\n/);
  const names = header.split(",");
  return lines.map(line => {
    const row = line.split(",");
    if (row.length !== names.length) throw Error("Invalid validation row");
    return Object.fromEntries(names.map((name, i) => [name, row[i]]));
  }).filter(row => row.comparison === "detectors");
}

export function comparisons(docs, read) {
  const file = name => read(resolve(docs, name));
  const timing = JSON.parse(file("release-timing.json"));
  const curves = table(file("validation-curves.csv"));
  const points = table(file("validation-points.csv"));
  const results = points.map(row => {
    const {scene, method, protocol, selection} = row;
    const matched = curves.filter(c => c.scene === scene && c.method === method && c.protocol === protocol);
    if (matched.length !== 1 || matched[0].truth_events !== row.truth_events) throw Error("Unpaired validation row");
    const record = {
      scene, method, protocol, selection,
      n: +row.predicted_events, tp: +row.matched_events, truth: +row.truth_events,
      ap: +matched[0].event_ap, threshold: +row.threshold
    };
    if (!(record.tp >= 0 && record.tp <= Math.min(record.n, record.truth)
        && record.tp + Number(row.unmatched_reviews) === record.n && record.ap >= 0 && record.ap <= 1
        && row.threshold !== "" && Number.isFinite(record.threshold))) throw Error("Invalid metrics");
    return record;
  });
  for (const scene of ["260745", "260746", "260749", "260753", "260756"]) {
    const high = scene === "260745" || scene === "260746";
    const needed = ["onset_triplets", "trajectory_reference", "onset_ranked_triplets", "onset_ordinary",
      "onset_alternatives", ...(high ? ["paper_aligned", "refit_projected", "v6_original"] : ["triplets"])];
    for (const protocol of ["strict", "projected"]) {
      for (const selection of high ? ["fixed", "budget_2000", "budget_1800"] : ["fixed", "budget_100", "budget_90"]) {
        const group = results.filter(r => r.scene === scene && r.protocol === protocol && r.selection === selection);
        if (!needed.every(method => group.filter(r => r.method === method).length === 1)) {
          throw Error("Missing or duplicate method for " + [scene, protocol, selection].join(" "));
        }
      }
    }
  }
  for (const task of ["scoring", "smoothing"]) {
    const releases = timing.versions.map(v => v[task]);
    if (releases.length < 3 || new Set(releases.map(r => r.output_sha256)).size !== 1)
      throw Error("Output parity required for the time comparison");
    for (const {seconds,median} of releases) {
      const ordered = [...seconds].sort((a,b) => a-b);
      if (ordered.length !== (task === "scoring" ? 5 : 3) || ordered.some(t => !(t>0))
          || ordered[Math.floor(ordered.length/2)] !== median) throw Error("Invalid timing series");
    }
  }
  const data = JSON.stringify({versions:timing.versions, results}).replaceAll("<","\\u003c");
  return `<div id="timing" class="study">
  <div class="strip">
    <div class="tabs" role="group" aria-label="処理の選択">
      <button data-task="scoring" aria-pressed="true">衝突候補の採点</button>
      <button data-task="smoothing" aria-pressed="false">深度の平滑化</button>
    </div>
    <label>基準版 <select id="base-version" aria-label="時間比較の基準版"></select></label>
  </div>
  <div id="times" aria-live="polite"></div>
  <p id="time-note" class="annotation"></p>
  <details><summary>各回の秒数と出力の照合</summary><div id="repeats"></div></details>
</div>
<h2 id="detectors">同じ録画で検出器を比較する</h2>
<p>下の結果は評価条件を固定した時点の RA3D で測定しました。各行は検出方法を表します。旧版のアプリケーションを実行した結果は上の時間比較で確認できます。</p>
<div class="study">
  <div class="filters">
    <label>合成録画<select id="scene">
      <option value="260746">260746　新規 / 2,000 件</option>
      <option value="260745">260745　既報 / 2,000 件</option>
      <option value="260756">260756　100 粒子 / 100 件</option>
      <option value="260749">260749　200 粒子 / 100 件</option>
      <option value="260753">260753　300 粒子 / 100 件</option>
    </select></label>
    <label>照合条件<select id="protocol"><option value="strict">3D / 時刻と XYZ</option><option value="projected">投影 / 時刻と XY</option></select></label>
    <label>確認範囲<select id="selection"></select></label>
  </div>
  <p id="tolerances" class="annotation"></p>
  <div id="performance" aria-live="polite"></div>
  <p class="annotation">横棒は全正解のうち一致した割合です。AP は全候補の順位を使います。固定しきい値は開発用の録画で検出器ごとに決めました。</p>
  <div class="strip"><button id="save">表示中の結果を CSV で保存 ↓</button><a id="permalink" href="#detectors">この条件へのリンク</a></div>
</div>
<script type="application/json" id="benchmark-data">${data}</script>`;
}
