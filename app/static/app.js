import WaveSurfer from "./vendor/wavesurfer-7.12.12/wavesurfer.esm.js";
import RecordPlugin from "./vendor/wavesurfer-7.12.12/record.esm.js";

const $ = (id) => document.getElementById(id);
let blob = null;
const SECTIONS = ["quality", "result", "profile", "error"];
const hideResults = () => { SECTIONS.forEach((id) => { $(id).hidden = true; }); pauses.innerHTML = ""; };

fetch("/health").then(r => r.json()).then(h => { $("stub").hidden = !h.stub; }).catch(() => {});

// Un solo WaveSurfer: muestra la onda en vivo al grabar y la onda del audio cargado al reproducir.
const css = getComputedStyle(document.documentElement);
const ws = WaveSurfer.create({
  container: "#wave", height: 56, barWidth: 2, barGap: 1, barRadius: 2, cursorWidth: 1,
  waveColor: css.getPropertyValue("--wave").trim(), progressColor: css.getPropertyValue("--acc").trim(),
  cursorColor: css.getPropertyValue("--fg").trim(),
});
const rec = ws.registerPlugin(RecordPlugin.create({ renderRecordedAudio: false, continuousWaveform: true }));

// La capa de pausas va dentro de la onda (no encima del contenedor) para que ocupe todo su ancho y
// acompañe el scroll horizontal. WaveSurfer usa shadow DOM: los estilos llegan con ::part (style.css).
const pauses = document.createElement("div");
pauses.setAttribute("part", "pauses"); pauses.ariaHidden = "true";
ws.getWrapper().append(pauses);

const fmt = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const showTime = () => { $("time").textContent = `${fmt(ws.getCurrentTime())} / ${fmt(ws.getDuration())}`; };
ws.on("ready", showTime);
ws.on("timeupdate", showTime);
ws.on("play", () => { $("play").textContent = "❚❚"; $("play").ariaLabel = "Pausar"; });
ws.on("pause", () => { $("play").textContent = "▶"; $("play").ariaLabel = "Reproducir"; });
ws.on("error", () => showError("El navegador no pudo mostrar este audio; igual se puede analizar."));
$("play").onclick = () => ws.playPause();

function setBlob(b, name) {
  blob = b; blob.fname = name;
  ws.loadBlob(b);
  $("play").disabled = false; $("send").disabled = false;
  hideResults();
}

$("file").onchange = (e) => { const f = e.target.files[0]; if (f) setBlob(f, f.name); };

rec.on("record-progress", (ms) => { $("time").textContent = fmt(ms / 1000); });
rec.on("record-end", (b) => {
  keepAwake(false);
  $("rec").textContent = "● Grabar"; $("rec").classList.remove("recording"); $("file").disabled = false;
  const ext = b.type.includes("mp4") ? ".mp4" : b.type.includes("ogg") ? ".ogg" : ".webm";
  setBlob(b, "grabacion" + ext);
});

// En el celular la pantalla se apaga sola durante la lectura y puede cortar la grabación.
let wakeLock = null;
async function keepAwake(on) {
  try {
    if (on) wakeLock = await navigator.wakeLock?.request("screen");
    else { const w = wakeLock; wakeLock = null; await w?.release(); }
  } catch { /* sin soporte o denegado: se graba igual */ }
}

$("rec").onclick = async () => {
  if (rec.isRecording()) { rec.stopRecording(); return; }
  if (!navigator.mediaDevices?.getUserMedia) {        // el navegador solo da micrófono en HTTPS o localhost
    showError("Para grabar hay que abrir la página con HTTPS. También se puede subir un archivo de audio."); return;
  }
  ws.pause(); ws.empty();
  $("play").disabled = true; $("send").disabled = true; hideResults();
  try {
    await rec.startRecording();
    await keepAwake(true);
    $("rec").textContent = "■ Detener"; $("rec").classList.add("recording"); $("file").disabled = true;
  } catch (err) { showError("No se pudo acceder al micrófono: " + err.message); }
};

const NEAR = 0.05;   // |puntaje - umbral| por debajo de esto se marca "cerca del umbral"

// Una sola escala con el puntaje del modelo (salida sigmoid, no una probabilidad calibrada) y el
// umbral marcado: la etiqueta depende de en que lado del umbral cae el puntaje, no de si supera 0.5.
function renderResult(j) {
  const [neg, pos] = Object.keys(j.probabilities);          // ["HC", "AD"]: indice 1 = clase positiva
  const s = j.probabilities[pos], thr = j.threshold, d = s - thr;
  const pct = (x) => (x * 100).toFixed(1) + "%";
  const near = Math.abs(d) < NEAR;
  const side = d >= 0 ? "por encima" : "por debajo";
  return `<strong>Resultado del modelo: ${j.label}</strong>${near ? ' <span class="near">cerca del umbral</span>' : ""}
    <div class="scale" role="img" aria-label="Puntaje ${s.toFixed(2)}, umbral ${thr.toFixed(2)}">
      <div class="zone neg" style="width:${pct(thr)}">${neg}</div><div class="zone pos">${pos}</div>
      <div class="thr" style="left:${pct(thr)}"></div>
      <div class="score" style="left:${pct(s)}"></div>
    </div>
    <div class="ticks"><span>0</span><span class="thr-label" style="left:${pct(thr)}">umbral ${thr.toFixed(2)}</span><span>1</span></div>
    <p>Puntaje del modelo: <b>${s.toFixed(2)}</b>, ${Math.abs(d).toFixed(2)} ${side} del umbral → ${j.label}.</p>
    <small>El puntaje es la salida del modelo entre 0 y 1; no es la probabilidad de tener Alzheimer. El umbral
      (${thr.toFixed(2)}) se eligió durante el entrenamiento junto con este modelo: un puntaje de ${pos} se informa
      solo si llega a ese valor.</small>`;
}

// ---- Calidad de la grabación y perfil de lectura: mediciones de la señal, independientes del modelo ----

function renderQuality(q) {
  const bad = q.checks.filter((c) => !c.ok);
  const item = (c) => `<li><span class="${c.ok ? "good" : ""}" aria-label="${c.ok ? "Correcto" : "Aviso"}">${c.ok ? "✓" : "⚠"}</span>
    <span>${c.label}</span><span>${c.value}</span>${c.ok ? "" : `<span class="msg">${c.message}</span>`}</li>`;
  const head = q.ok
    ? `<p>No se detectaron problemas. La grabación es comparable con las del corpus en los aspectos medidos.</p>`
    : `<p class="warnbox"><b>Interpretar con cautela.</b> ${bad.length === 1 ? "Un aspecto" : bad.length + " aspectos"} de la
        grabación se ${bad.length === 1 ? "aparta" : "apartan"} de los datos con los que se entrenó el modelo.</p>`;
  return `<h3>Calidad de la grabación</h3>${head}
    <ul class="checks">${bad.map(item).join("")}</ul>
    <details><summary class="note">Ver los aspectos sin avisos</summary>
      <ul class="checks">${q.checks.filter((c) => c.ok).map(item).join("")}</ul></details>`;
}

function fmtMetric(m, v) {
  const x = m.unit === "%" ? v * 100 : v;
  return x.toFixed(m.digits) + (m.unit ? " " + m.unit : "");
}

function renderMetric(m) {
  const max = Math.max(m.value, m.ref.HC.p95, m.ref.AD.p95) * 1.03;
  const pos = (v) => (v / max * 100).toFixed(2) + "%";
  const lane = (g) => {
    const r = m.ref[g];
    return `<div class="lane ${g.toLowerCase()}"><span>${g}</span>
      <i style="left:${pos(r.p5)};width:${pos(r.p95 - r.p5)}"></i>
      <i class="iqr" style="left:${pos(r.p25)};width:${pos(r.p75 - r.p25)}"></i>
      <i class="med" style="left:${pos(r.p50)}"></i></div>`;
  };
  // La tabla de referencia solo guarda los percentiles 5 a 95: en las colas se informa la cota.
  const p = m.pct_hc;
  const cmp = p <= 5 ? "Entre el 5% más bajo de los controles" : p >= 95 ? "Entre el 5% más alto de los controles"
    : `Percentil ${p} de los controles`;
  const tip = ["HC", "AD"].map((g) => `${g}: mediana ${fmtMetric(m, m.ref[g].p50)}`).join(" · ");
  return `<div class="metric"><div>${m.label}<br><b>${fmtMetric(m, m.value)}</b><small>${cmp}</small></div>
    <div class="strip" tabindex="0" aria-label="${m.label}: ${fmtMetric(m, m.value)}. ${tip}"><div class="tip">${tip}</div>
      <div class="lanes">${lane("HC")}${lane("AD")}<div class="you-line" style="left:${pos(m.value)}"></div></div></div></div>`;
}

function renderProfile(p) {
  const row = (m) => `<tr><td>${m.label}</td><td>${fmtMetric(m, m.value)}</td>${["HC", "AD"].map((g) =>
    `<td>${fmtMetric(m, m.ref[g].p50)}</td><td>${fmtMetric(m, m.ref[g].p5)} a ${fmtMetric(m, m.ref[g].p95)}</td>`).join("")}</tr>`;
  const longest = [...p.pauses].sort((a, b) => (b.end - b.start) - (a.end - a.start)).slice(0, 3);
  return `<h3>Perfil de lectura</h3>
    <p class="note">Mediciones directas de la señal. Son independientes del modelo y no explican su resultado. Tampoco indican
      por sí solas la presencia de la enfermedad, porque los dos grupos se superponen.</p>
    ${longest.length ? `<div class="row"><span class="note">Escuchar las pausas más largas</span>${longest.map((x) =>
      `<button class="chip" data-t="${x.start}">${fmt(x.start)} (${(x.end - x.start).toFixed(1)} s)</button>`).join("")}</div>` : ""}
    <div class="legend"><span><i class="you"></i>Esta grabación</span>
      <span><i style="background:var(--hc)"></i>Controles sanos (HC, n=${p.n_ref.HC})</span>
      <span><i style="background:var(--ad)"></i>Pacientes (AD, n=${p.n_ref.AD})</span></div>
    ${p.metrics.map(renderMetric).join("")}
    <p class="note">La barra gruesa abarca la mitad central de cada grupo, la fina del percentil 5 al 95 y el corte marca la
      mediana. Se cuentan como pausas los silencios de al menos 0.15 s entre dos tramos de habla. Los valores no están
      ajustados por edad, y los pacientes del corpus son en promedio unos cuatro años mayores que los controles.</p>
    <details><summary class="note">Ver como tabla</summary><div class="tablewrap"><table>
      <thead><tr><th>Medida</th><th>Grabación</th><th>HC mediana</th><th>HC P5 a P95</th><th>AD mediana</th><th>AD P5 a P95</th></tr></thead>
      <tbody>${p.metrics.map(row).join("")}</tbody></table></div></details>`;
}

function markPauses(p, total) {
  const cut = [...p.pauses].map((x) => x.end - x.start).sort((a, b) => b - a)[2] ?? 0;
  pauses.innerHTML = p.pauses.map((x) => `<i part="pause${x.end - x.start >= cut ? " pause-top" : ""}"
    style="left:${x.start / total * 100}%;width:${(x.end - x.start) / total * 100}%"></i>`).join("");
}

$("profile").onclick = (e) => {
  const b = e.target.closest("[data-t]");
  if (b) { ws.setTime(Math.max(0, b.dataset.t - 1)); ws.play(); }      // desde 1 s antes de la pausa
};

function showError(msg) { $("error").textContent = msg; $("error").hidden = false; }

$("send").onclick = async () => {
  $("send").disabled = true; $("send").textContent = "Analizando… (puede tardar)"; hideResults();
  try {
    const fd = new FormData(); fd.append("file", blob, blob.fname);
    const r = await fetch("/predict", { method: "POST", body: fd });
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || r.statusText);
    $("result").innerHTML = renderResult(j);
    $("result").hidden = false;
    const a = j.analysis;
    if (a) { $("quality").innerHTML = renderQuality(a.quality); $("quality").hidden = false; }
    if (a?.profile) {
      $("profile").innerHTML = renderProfile(a.profile); $("profile").hidden = false;
      markPauses(a.profile, j.duration_s);
    }
  } catch (e) { showError(e.message); }
  finally { $("send").disabled = false; $("send").textContent = "Analizar"; }
};
