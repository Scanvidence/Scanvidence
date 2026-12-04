"use strict";

const get = (selector) => document.querySelector(selector);
const all = (selector) => [...document.querySelectorAll(selector)];
const tabs = all("[data-view]");
const rows = scanvidenceRun.map(([epoch, ET, TC, WT]) => ({epoch, ET, TC, WT, Mean:(ET+TC+WT)/3}));
const series = { ET:"#ff827f", TC:"#c3a8f5", WT:"#75d8c7", Mean:"#f5da99" };
const visibleSeries = new Set(Object.keys(series));
const plot = get("#plot");
const epochInput = get("#epoch");
epochInput.max = rows.length - 1;
epochInput.value = rows.findIndex((row) => row.epoch === 143);
const chartWidth = 730;
const chartHeight = 315;
const chart = { left:42, right:706, top:19, bottom:275 };
const x = (epoch) => chart.left + ((epoch - rows[0].epoch)/(rows.at(-1).epoch - rows[0].epoch))*(chart.right-chart.left);
const y = (dice) => chart.bottom - dice*(chart.bottom-chart.top);

function drawEvidence() {
  const current = rows[Number(epochInput.value)];
  const grid = [0,.2,.4,.6,.8,1].map(v =>
    '<text x="31" y="'+(y(v)+4)+'" text-anchor="end">'+v.toFixed(1)+'</text>'+
    '<line x1="'+chart.left+'" y1="'+y(v)+'" x2="'+chart.right+'" y2="'+y(v)+'" stroke="#354b47"/>'
  ).join("");
  const ticks = [1,30,60,90,120,150].map(v => '<text x="'+x(v)+'" y="295" text-anchor="middle">'+v+'</text>').join("");
  const lines = [...visibleSeries].map(key => {
    const points = rows.map(row => x(row.epoch).toFixed(1)+","+y(row[key]).toFixed(1)).join(" ");
    return '<polyline points="'+points+'" fill="none" stroke="'+series[key]+'" stroke-width="2" stroke-linejoin="round"/>'+
      '<circle cx="'+x(current.epoch)+'" cy="'+y(current[key])+'" r="4.5" fill="'+series[key]+'" stroke="#172829" stroke-width="1.5"/>';
  }).join("");
  plot.innerHTML = '<g fill="#a6bbb2" font-family="monospace" font-size="12">'+grid+ticks+
    '<text x="374" y="312" text-anchor="middle">Epoch</text></g>'+
    '<line x1="'+x(current.epoch)+'" x2="'+x(current.epoch)+'" y1="'+chart.top+'" y2="'+chart.bottom+'" stroke="#809a90" stroke-dasharray="4 4"/>'+lines;
  get("#epoch-value").textContent = current.epoch;
  epochInput.setAttribute("aria-valuetext", "Epoch " + current.epoch);
  for (const [i, key] of Object.keys(series).entries()) {
    get("#epoch-scores").cells[i].textContent = current[key].toFixed(4);
  }
}

const modalityButtons = all("[data-modality]");
const layerInputs = all("[data-layer]");
const opacityInput = get("#opacity");
const views = all("[data-plane]").map((frame) => {
  const canvas = frame.querySelector("canvas");
  const context = canvas.getContext("2d");
  return {plane:frame.dataset.plane, slider:frame.querySelector("input"),
    output:frame.querySelector("output"), canvas, context,
    buffer:context.createImageData(canvas.width,canvas.height)};
});
let modality = "T1n";
let requestedFrame = 0;

function drawViewer() {
  const opacity = Number(opacityInput.value);
  get("#opacity-value").textContent = opacity + "%";
  const layers = Object.fromEntries(layerInputs.map(input => [input.dataset.layer,input.checked]));
  for (const view of views) {
    const { buffer, canvas, context, plane, slider, output } = view;
    phantom.paint(buffer.data, canvas.width, canvas.height, plane, Number(slider.value), modality, layers, opacity/100);
    context.putImageData(buffer,0,0);
    output.textContent = phantom.zAxis[plane] + " " + slider.value;
    canvas.setAttribute("aria-label", modality + " synthetic " + plane + " slice " + slider.value);
  }
}
function updateViewer() {
  cancelAnimationFrame(requestedFrame);
  requestedFrame = requestAnimationFrame(drawViewer);
}
function setModality(next) {
  modality = next;
  modalityButtons.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.modality === next)));
  updateViewer();
}
modalityButtons.forEach(button => button.addEventListener("click", () => setModality(button.dataset.modality)));
layerInputs.forEach(input => input.addEventListener("change", updateViewer));
views.forEach(({slider}) => slider.addEventListener("input", updateViewer));
opacityInput.addEventListener("input", updateViewer);
get("#reset").addEventListener("click", () => {
  for (const view of views) view.slider.value = view.slider.defaultValue;
  layerInputs.forEach(input => { input.checked = true; });
  opacityInput.value = opacityInput.defaultValue;
  setModality("T1n");
});
function showView() {
  const active = location.hash === "#evidence" ? "evidence" : "viewer";
  for (const tab of tabs) {
    const selected = tab.dataset.view === active;
    if (selected) tab.setAttribute("aria-current","page"); else tab.removeAttribute("aria-current");
    document.getElementById(tab.dataset.view).hidden = !selected;
  }
  if (active === "viewer") updateViewer();
}
window.addEventListener("hashchange", showView);
epochInput.addEventListener("input", drawEvidence);
all("[data-series]").forEach(button => button.addEventListener("click", () => {
  const key = button.dataset.series;
  if (visibleSeries.has(key)) visibleSeries.delete(key); else visibleSeries.add(key);
  button.setAttribute("aria-pressed", String(visibleSeries.has(key)));
  drawEvidence();
}));
plot.addEventListener("click", (event) => {
  const rect = plot.getBoundingClientRect();
  const px = (event.clientX-rect.left)*chartWidth/rect.width;
  const py = (event.clientY-rect.top)*chartHeight/rect.height;
  if (px < chart.left || px > chart.right || py < chart.top || py > chart.bottom) return;
  const epoch = rows[0].epoch + ((px-chart.left)/(chart.right-chart.left))*(rows.at(-1).epoch-rows[0].epoch);
  const index = rows.reduce((best,row,i) => Math.abs(row.epoch-epoch) < Math.abs(rows[best].epoch-epoch) ? i : best,0);
  epochInput.value = index;
  drawEvidence();
});
get("#download-metrics").addEventListener("click", () => {
  const csv = "epoch,ET,TC,WT,mean\n"+rows.map(row => [row.epoch,row.ET,row.TC,row.WT,row.Mean].join(",")).join("\n")+"\n";
  const url = URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = "scanvidence-full-b0-seed17.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
showView();
drawEvidence();
