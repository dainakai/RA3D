(() => {
  const samples = JSON.parse(document.querySelector("#demo-data").textContent);
  const block = document.querySelector(".demo");
  const colors = ["#08796f", "#c05a25", "#254781"];
  function draw(plot, data, axis) {
    const domain = data.limits[axis];
    const x = frame => 56 + (frame - data.frame + 14) * 10;
    const y = value => 157 - 132 * (value - domain[0]) / (domain[1] - domain[0]);
    const marks = [];
    for (let i = 0; i <= 4; i++) {
      const v = domain[0] + i * (domain[1] - domain[0]) / 4;
      marks.push(`<path d="M56,${y(v)}h280" stroke="#dce4e4"/><text x="46" y="${y(v)+4}" text-anchor="end">${(v/1000).toFixed(2)}</text>`);
    }
    for (const i of [-14,-7,0,7,14]) {
      const time = data.frame + i;
      marks.push(`<text x="${x(time)}" y="176" text-anchor="middle">${time}</text>`);
    }
    marks.push(`<text text-anchor="middle" x="196" y="198">Frame</text><path d="M196 15v142" stroke="#707f81" stroke-dasharray="3,4"/>`);
    data.lines.forEach((rows,k) => {
      const pts = rows.map(r => [x(r[0]),y(r[axis+1])]);
      marks.push(`<polyline stroke="${colors[k]}" stroke-width="2" points="${pts.map(p => p.join(",")).join(" ")}" fill="none" ${k===1?'stroke-dasharray="5,5"':''}/>`);
      pts.forEach(([a,b],j) => {
        if (axis===1 && data.event && k<2 && j%2!==k) return;
        marks.push(`<circle cx="${a}" cy="${b}" r="2.9" fill="${colors[k]}"><title>${rows[j][0]} f · ${(rows[j][axis+1]/1000).toFixed(3)} mm</title></circle>`);
      });
    });
    if (data.event) {
      marks.push(`<circle cx="196" cy="${y(data.event[axis])}" r="6" stroke="#10262f" stroke-width="2.2" fill="white"/>`);
    }
    plot.innerHTML = marks.join("");
  }
  function select(frame) {
    const data = samples[frame];
    block.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b.dataset.frame === frame));
    block.querySelectorAll("svg").forEach((plot,i) => draw(plot,data,i));
    block.querySelectorAll(".legend span").forEach((s,i) => s.hidden = i>=2 && !data.event);
    block.querySelector("figcaption").textContent = data.event
      ? `フレーム ${frame} で合体。親の深度は重なり、子の軌跡は 1 本です。推定した接触点の深度は ${(data.event[1]/1000).toFixed(3)} mm です。`
      : "フレーム 64 で画像上の位置は重なりますが、深度は 6 mm 離れています。どちらの軌跡も続き、合体候補には入りません。";
  }
  block.querySelectorAll("button").forEach(b => b.onclick = () => select(b.dataset.frame));
  select("36");
})();
