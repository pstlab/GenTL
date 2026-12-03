"""Standalone plan and search visualizations."""
import json
from html import escape

from .model import decode_plan


PALETTE = ("#0072b2", "#e69f00", "#009e73", "#cc79a7", "#d55e00", "#56b4e9", "#64748b")


def gantt_svg(path, result, problem):
    plan = decode_plan(result.chromosome, problem)
    colors = {value: PALETTE[i % len(PALETTE)]
              for i, value in enumerate(dict.fromkeys(t.value for tokens in plan.values() for t in tokens))}
    left = max(180, 30 + 8 * max(map(len, plan), default=0))
    width = left + 900
    axis = 60 + 38 * len(plan)
    height = axis + 65 + 24 * len(colors)
    horizon = max(problem.horizon, max((t.end for tokens in plan.values() for t in tokens), default=0))
    scale = 860 / horizon
    title = "Scheduled plan" if result.valid else "Best candidate (constraint violations)"
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#172533">',
        f'<text x="15" y="27" font-size="18">{title}</text>',
    ]
    step = max(1, (horizon + 9) // 10)
    for tick in sorted(set(range(0, horizon, step)) | {horizon}):
        x = left + tick * scale
        svg.append(f'<path d="M{x} 42V{axis}" stroke="#d7dee6"/>')
        svg.append(f'<text x="{x}" y="{axis + 18}" text-anchor="middle">{tick}</text>')
    svg.append(f'<text x="{left + 430}" y="{axis + 40}" text-anchor="middle">Time</text>')
    for row, (name, tokens) in enumerate(plan.items()):
        y = 52 + 38 * row
        svg.append(f'<text x="15" y="{y + 17}">{escape(name)}</text>')
        for token in tokens:
            value = escape(token.value)
            x, duration = left + token.start * scale, token.duration * scale
            svg.append(f'<rect x="{x}" y="{y}" width="{duration}" height="25" '
                       f'fill="{colors[token.value]}" stroke="white" stroke-width=".6">'
                       f'<title>{value} [{token.start}, {token.end})</title></rect>')
            if duration > 7 * len(token.value) + 10:
                svg.append(f'<text x="{x + duration / 2}" y="{y + 17}" '
                           'text-anchor="middle" fill="#111" stroke="#fff" stroke-width="2" '
                           f'paint-order="stroke">{value}</text>')
    for i, (value, color) in enumerate(colors.items()):
        y = axis + 53 + i * 24
        svg.append(f'<rect x="{left}" y="{y}" width="15" height="15" fill="{color}"/>'
                   f'<text x="{left + 22}" y="{y + 12}">{escape(value)}</text>')
    path.write_text("\n".join(svg + ["</g></svg>"]), encoding="utf-8")


def lineage_html(path, log_path):
    generations = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    data = json.dumps(generations).replace("<", "\\u003c")
    path.write_text(LINEAGE_HTML.replace("/* GENERATIONS */", data), encoding="utf-8")


LINEAGE_HTML = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>GenTL search lineage</title>
<style>
body { font: 16px system-ui, sans-serif; color: #172533; margin: 2rem; }
label { display: block; margin: 1rem 0; }
input { width: min(40rem, 80%); }
#graph { overflow: auto; border: 1px solid #d7dee6; max-height: 65vh; }
canvas { display: block; }
</style>
<h1>Search lineage</h1>
<label>Generation <input id="generation" type="range" min="0" value="0">
<output id="current"></output></label>
<button id="play">Play</button>
<p id="details" aria-live="polite">Select a candidate for its score and parents.</p>
<div id="graph"><canvas id="canvas" aria-label="Candidate lineage across generations"></canvas></div>
<script>
(() => {
const data = /* GENERATIONS */;
const slider = document.querySelector('#generation');
const current = document.querySelector('#current');
const canvas = document.querySelector('#canvas');
const details = document.querySelector('#details');
const button = document.querySelector('#play');
const ctx = canvas.getContext('2d');
const spacing = 105, row = 28, left = 55, topMargin = 65;
let timer, start;
let selected;
slider.max = data.length - 1;
function render() {
  const end = Number(slider.value);
  start = Math.max(0, end - 7);
  const x = g => left + (g - start) * spacing;
  const y = i => topMargin + i * row;
  canvas.width = Math.max(250, x(end) + left);
  canvas.height = topMargin + row * data[end].scores.length;
  current.value = end + ' / ' + slider.max;
  ctx.font = '13px system-ui';
  ctx.textAlign = 'center';
  ctx.strokeStyle = '#b2bdca';
  for (let g = start + 1; g <= end; g++) {
    data[g].parents.forEach((parents, i) => parents.forEach(parent => {
      ctx.beginPath();
      ctx.moveTo(x(g - 1), y(parent));
      ctx.lineTo(x(g), y(i));
      ctx.stroke();
    }));
  }
  for (let g = start; g <= end; g++) {
    ctx.fillStyle = '#172533';
    ctx.fillText('Gen ' + g, x(g), 26);
    data[g].scores.forEach((score, i) => {
      ctx.fillStyle = data[g].valid[i] ? '#007a5c' : '#405775';
      ctx.beginPath();
      ctx.arc(x(g), y(i), selected?.[0] === g && selected?.[1] === i ? 11 : 9, 0, Math.PI * 2);
      ctx.fill();
    });
  }
}
slider.oninput = render;
canvas.onclick = event => {
  const g = start + Math.round((event.offsetX - left) / spacing);
  const i = Math.round((event.offsetY - topMargin) / row);
  const info = data[g];
  if (!info || g > Number(slider.value) || i < 0 || i >= info.scores.length) return;
  selected = [g, i];
  const parents = info.parents[i].map(p => (g - 1) + ':' + p).join(', ');
  details.textContent = 'Candidate ' + g + ':' + i + ', score ' + info.scores[i]
      + ', ' + (info.valid[i] ? 'valid' : 'invalid') + ', operation ' + info.operators[i]
      + (parents ? ', parents ' + parents : '');
  render();
};
button.onclick = () => {
  if (timer) { clearInterval(timer); timer = null; button.textContent = 'Play'; return; }
  if (slider.value === slider.max) slider.value = 0;
  render();
  button.textContent = 'Pause';
  timer = setInterval(() => {
    if (slider.value === slider.max) { button.click(); return; }
    slider.value = Number(slider.value) + 1;
    render();
  }, 450);
};
render();
})();
</script>
</html>
"""
