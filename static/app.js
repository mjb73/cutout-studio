/* Cutout Studio — UI.  One canvas, three views (original / overlay / cutout). */
'use strict';

const $ = (s) => document.querySelector(s);
const el = {
  canvas: $('#canvas'),
  stage: $('#stage'),
  empty: $('#empty'),
  phrase: $('#phrase'),
  chips: $('#chips'),
  threshold: $('#threshold'),
  thv: $('#thv'),
  refine: $('#refine'),
  rfv: $('#rfv'),
  invert: $('#invert'),
  find: $('#findbtn'),
  feather: $('#feather'),
  ftv: $('#ftv'),
  bgtype: $('#bgtype'),
  bgc1: $('#bgc1'),
  bgc2: $('#bgc2'),
  bgtwo: $('#bgtwo'),
  pcfile: $('#pcfile'),
  previewbtn: $('#previewbtn'),
  settingsbtn: $('#settingsbtn'),
  clearbtn: $('#clearbtn'),
  qe: $('#quickexportbtn'),
  pcline: $('#pcline'),
  pinline: $('#pinline'),
  pcfbtn: $('#pcfbtn'),
  applyas: $('#applyas'),
  hairrefine: $('#hairrefine'),
  hairradius: $('#hairradius'),
  hrv: $('#hrv'),
  hairfield: $('#hairfield'),
  hairdge: $('#hairdge'),
  hairlabel: $('#hairlabel'),
  reflabel: $('#reflabel'),
  hrlabel: $('#hrlabel'),
  advinfobtn: $('#advinfoBtn'),
  advinfobackdrop: $('#advinfoBackdrop'),
  advinfoclose: $('#advinfoClose'),
  hairedgefield: $('#hairedgefield'),
  tightness: $('#tightness'),
  tgv: $('#tgv'),
  tightfield: $('#tightfield'),
  refinerow: $('#refinerow'),
  status: $('#status'),
  logdock: $('#logdock'),
  logbar: $('#logbar'),
  loglast: $('#loglast'),
  btnlog: $('#btnLog'),
  srcname: $('#srcname'),
  metasize: $('#meta-size'),
  metasel: $('#meta-sel'),
  brandsub: $('#brandsub'),
  winname: $('#winname'),
  winclose: $('#winclose'),
  tabs: [...document.querySelectorAll('#tabs .tab')],
  genframe: $('#genframe'),
  genline: $('#genline'),
  aimode: $('#aimode'),
  tabcutout: $('#tab-cutout'),
  tabgenerate: $('#tab-generate'),
  tabupscale: $('#tab-upscale'),
  upscalebtn: $('#upscalebtn'),
  upcline: $('#upcline'),
  upscaleseg: [...document.querySelectorAll('#upscaleseg button')],
  upscalemodel: [...document.querySelectorAll('#upscalemodel button')],
  upscalefix: [...document.querySelectorAll('#upscalefix button')],
  upscaleorig: [...document.querySelectorAll('#upscaleorig button')],
  upcreativity: $('#upcreativity'),
  upcolormatch: $('#upcolormatch'),
  upoverlap: $('#upoverlap'),
  upseed: $('#upseed'),
  upkandinsky: $('#upkandinsky'),
  upseedvr: $('#upseedvr'),
  ucrv: $('#ucrv'),
  ucmv: $('#ucmv'),
  uovv: $('#uovv'),
};

const state = {
  src: null,        // {id,url,width,height,name}
  img: null,        // HTMLImageElement of the source
  mask: null,       // {mask_id,url,coverage,bbox,...}
  maskImg: null,
  cutout: null,     // {url,width,height}
  cutoutImg: null,
  pin: null,        // the PhotoCraft document the source was pulled from
  logOpen: true,    // the log pane's folded state (remembered separately)
  logExplicit: false, // true once the user pressed Log this session
  liveDoc: null,    // the document PhotoCraft is showing right now
  view: 'original',
  zoom: 'fit',
  busy: false,
  scale: 'x2',      // upscale factor for the Upscale tab (x2 | x4)
  engine: 'kandinsky', // upscale model: kandinsky | seedvr2
  artifactFix: true,    // Clarity's automatic finishing pass (de-halo + grain)
  origcopy: 'off',      // Clarity's Original-size Copy: off | also | only
  creativity: 4,        // Kandinsky 0..8
  colormatch: 1.0,      // Kandinsky 0..1
  overlap: 0.05,        // Kandinsky 0..0.5
  seed: -1,             // SeedVR2 seed (-1 = random)
  upbusy: false,
};

/* ------------------------------------------------------------------ helpers */

/* localStorage can throw (storage disabled / opaque origin): never let a preference read abort boot. */
const safeStore = {
  get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* private mode */ } },
  remove(k) { try { localStorage.removeItem(k); } catch (e) { /* private mode */ } },
};

function isBusy() { return state.busy || state.upbusy; }

// The log is the record of the session, not a ticker: nothing is dropped. It is a scrolling pane.
const MAX_LOG_LINES = Infinity;

/* The bar always carries the newest message, so a folded log never hides a failure; the log itself
   keeps the history behind the Log button. */
/* Sanitize log markup: only the handful of inline tags this file writes survive, with a tiny
   class allowlist; everything else becomes text. Server/document/filename strings interpolated into
   status() calls can therefore never inject HTML/script. */
const SAFE_TAGS = new Set(['SPAN', 'B', 'STRONG', 'I', 'EM', 'BR']);
const SAFE_CLASSES = new Set(['meta', 'warn', 'ok', 'bad']);
function sanitizeHtml(html) {
  const tpl = document.createElement('template');
  tpl.innerHTML = String(html == null ? '' : html);
  const out = document.createElement('span');
  const walk = (node, dest) => {
    node.childNodes.forEach((n) => {
      if (n.nodeType === Node.TEXT_NODE) {
        dest.appendChild(document.createTextNode(n.nodeValue));
      } else if (n.nodeType === Node.ELEMENT_NODE) {
        if (!SAFE_TAGS.has(n.tagName)) { walk(n, dest); return; }
        const clean = document.createElement(n.tagName.toLowerCase());
        const cls = (n.getAttribute('class') || '').split(/\s+/).filter((c) => SAFE_CLASSES.has(c));
        if (cls.length) clean.className = cls.join(' ');
        walk(n, clean);
        dest.appendChild(clean);
      }
    });
  };
  walk(tpl.content, out);
  return out.innerHTML;
}

function status(html, cls) {
  const line = document.createElement('div');
  line.className = 'line ' + (cls || '');
  html = sanitizeHtml(html);
  line.innerHTML = html;
  el.status.prepend(line);
  while (el.status.children.length > MAX_LOG_LINES) el.status.lastChild.remove();
  if (el.loglast) {
    el.loglast.className = 'line ' + (cls || '');
    el.loglast.innerHTML = html;
  }
  if (el.btnlog) el.btnlog.classList.toggle('flagged', cls === 'bad');
  syncLogDock();
}

const LOG_KEY = 'cutout-log-open';

/* The bar is always there (it carries the newest line), and the Log button is always visible so
   the history is findable. The scrolling pane under it stays out of the way while the log holds
   only the initial "Ready." — a fresh session is one line, not the same line twice. */
function syncLogDock() {
  const has = el.status.children.length > 1;
  el.status.hidden = !state.logOpen || (!has && !state.logExplicit);
}

/* One owner for the folded state: the attribute, aria-pressed, the title and the saved choice. */
function setLogOpen(open, remember) {
  state.logOpen = !!open;
  syncLogDock();
  if (el.btnlog) {
    el.btnlog.setAttribute('aria-pressed', state.logOpen ? 'true' : 'false');
    el.btnlog.classList.toggle('on', state.logOpen);
    el.btnlog.title = state.logOpen ? 'The generation log is showing — click to hide it'
                           : 'The generation log is hidden — click to show it';
  }
  if (remember) {
    safeStore.set(LOG_KEY, state.logOpen ? '1' : '0')
  }
}

function accent() {
  return getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#8df574';
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = () => reject(new Error('could not load ' + url));
    im.src = url;
  });
}

function setBusy(on, label) {
  state.busy = on;
  const busy = isBusy();
  el.srcname.textContent = state.src ? `${state.pin ? state.pin.doc + ' · ' : ''}${state.src.width}×${state.src.height}`
    : 'no picture pulled yet — press Execute Cutout';
  el.find.disabled = busy;
  el.pcfile.disabled = busy || !state.mask;
  if (el.qe) el.qe.disabled = busy;
  if (el.clearbtn) el.clearbtn.disabled = busy;
  if (el.pcfbtn) el.pcfbtn.disabled = busy;
  if (el.upscalebtn) el.upscalebtn.disabled = busy;
  el.find.textContent = on ? (label || 'Working…') : 'Execute Cutout';
}

async function post(url, body) {
  const r = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || ('HTTP ' + r.status));
  return data;
}

/* ------------------------------------------------------------------ drawing */

// The mask PNG is opaque grayscale (white = selected), so it must be turned into an alpha
// channel before it can mask anything - drawing it with destination-in does nothing on its
// own. Luminance becomes alpha here once, and both the tint and the cut-out build on that.
function maskAlphaCanvas(w, h) {
  const off = document.createElement('canvas');
  off.width = w; off.height = h;
  const o = off.getContext('2d');
  o.drawImage(state.maskImg, 0, 0, w, h);
  const d = o.getImageData(0, 0, w, h);
  const px = d.data;
  for (let i = 0; i < px.length; i += 4) {
    px[i + 3] = Math.round(px[i] * (px[i + 3] / 255));
  }
  o.putImageData(d, 0, 0);
  return off;
}

function tinted(maskCanvas, w, h, color) {
  const off = document.createElement('canvas');
  off.width = w; off.height = h;
  const o = off.getContext('2d');
  o.drawImage(maskCanvas, 0, 0);
  o.globalCompositeOperation = 'source-in';
  o.fillStyle = color;
  o.fillRect(0, 0, w, h);
  return off;
}

function draw() {
  const c = el.canvas;
  const im = state.img;
  if (!im) return;
  if (document.body.classList.contains('compact')) return;   // the stage is hidden; nothing to paint
  const box = el.stage.getBoundingClientRect();
  const pad = 18;
  let scale = 1;
  if (state.zoom === 'fit') {
    scale = Math.min((box.width - pad) / im.naturalWidth,
                     (box.height - pad) / im.naturalHeight, 1);
  }
  const w = Math.max(1, Math.round(im.naturalWidth * scale));
  const h = Math.max(1, Math.round(im.naturalHeight * scale));
  c.width = w;
  c.height = h;
  c.style.width = w + 'px';
  c.style.height = h + 'px';
  c.classList.toggle('actual', state.zoom === '1');
  el.stage.classList.toggle('actual', state.zoom === '1');

  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, w, h);

  if (state.view === 'cutout') {
    if (state.cutoutImg) {
      ctx.drawImage(state.cutoutImg, 0, 0, w, h);
    } else if (state.maskImg) {
      // Local composite, so Cutout works before pressing Make cutout.
      const m = maskAlphaCanvas(w, h);
      const off = document.createElement('canvas');
      off.width = w; off.height = h;
      const o = off.getContext('2d');
      o.drawImage(im, 0, 0, w, h);
      o.globalCompositeOperation = 'destination-in';
      o.drawImage(m, 0, 0);
      ctx.drawImage(off, 0, 0);
    } else {
      ctx.drawImage(im, 0, 0, w, h);
    }
  } else if (state.view === 'overlay' && state.maskImg) {
    // Dim everything, then paint the selection back at full strength, then tint it.
    const m = maskAlphaCanvas(w, h);
    const lit = document.createElement('canvas');
    lit.width = w; lit.height = h;
    const lc = lit.getContext('2d');
    lc.drawImage(im, 0, 0, w, h);
    lc.globalCompositeOperation = 'destination-in';
    lc.drawImage(m, 0, 0);

    ctx.drawImage(im, 0, 0, w, h);
    ctx.save();
    ctx.globalAlpha = 0.62;
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, w, h);
    ctx.restore();
    ctx.drawImage(lit, 0, 0);

    const t = tinted(m, w, h, accent());
    ctx.save();
    ctx.globalAlpha = 0.34;
    ctx.drawImage(t, 0, 0);
    ctx.restore();

    const bbox = state.mask && state.mask.bbox;
    if (bbox) {
      ctx.save();
      ctx.strokeStyle = accent();
      ctx.lineWidth = 1;
      ctx.setLineDash([5, 4]);
      ctx.strokeRect(bbox[0] * scale + 0.5, bbox[1] * scale + 0.5,
                     bbox[2] * scale, bbox[3] * scale);
      ctx.restore();
    }
  } else {
    ctx.drawImage(im, 0, 0, w, h);
  }

  el.stage.classList.toggle('cutout', state.view === 'cutout');
  el.empty.style.display = 'none';
  el.metasize.textContent = `${im.naturalWidth} × ${im.naturalHeight}`;
  el.metasel.textContent = state.mask ? `${state.mask.coverage.toFixed(1)}% selected` : '';
}

/* ------------------------------------------------------------------ actions */

async function adoptSource(info) {
  state.src = info;
  state.mask = null; state.maskImg = null;
  state.cutout = null; state.cutoutImg = null;
  state.view = 'original';
  setView('original');
  el.srcname.textContent = (state.pin ? state.pin.doc + ' · ' : '') +
    `${info.width}×${info.height}`;
  state.img = await loadImage(info.url + '?t=' + Date.now());
  el.find.disabled = false;
  setBusy(false);
  draw();
  status(`Loaded <span class="meta">${info.width}×${info.height}</span>. Type what to select, then Execute Cutout.`, 'ok');
}

function updatePinUi() {
  el.pinline.textContent = '';   // only the "different document open" warning belongs here
}

el.pcfbtn?.addEventListener('click', () => pullFromPc());

async function pullFromPc() {
  if (isBusy()) return;
  setBusy(true, 'Reading PhotoCraft…');
  try {
    const res = await post('/api/photocraft/pull', {});
    state.pin = res.pin;
    await adoptSource(res.source);
    updatePinUi();
    const d = res.doc || {};
    status(`Pulled <span class="meta">${d.name}</span> (${d.width}×${d.height}) out of PhotoCraft`
      + ` — ${res.how}. The result goes back into that document.`, 'ok');
  } catch (e) {
    // "no image open" is a state, not a failure: say it evenly instead of as a red error.
    status(e.message, /has no image open|not reachable/i.test(e.message) ? '' : 'bad');
  } finally {
    setBusy(false);
    refreshPc();
  }
}

async function find() {
  if (isBusy()) return;
  const phrase = el.phrase.value.trim();
  if (!phrase) { status('Type what to select first — "hair", "the dress", "mountain".', 'bad'); el.phrase.focus(); return; }
  // The picture is PhotoCraft's: with nothing pulled — or with a different document open there
  // now — Find pulls it first instead of asking for a file.
  if (!state.src || (state.pin && (state.liveDoc === null || state.liveDoc !== state.pin.doc))) {
    await pullFromPc();
    if (!state.src) return;   // pullFromPc already explained why
  }
  let show = false;
  setBusy(true, 'Segmenting…');
  try {
    const res = await post('/api/segment', {
      id: state.src.id,
      phrase,
      threshold: parseFloat(el.threshold.value),
      refine: parseInt(el.refine.value, 10),
      invert: el.invert.checked,
    });
    state.mask = res;
    state.cutout = null; state.cutoutImg = null;
    state.maskImg = await loadImage(res.mask_url + '?t=' + Date.now());
    setView('overlay');
    draw();
    status(`<span class="meta">${res.coverage.toFixed(1)}%</span> selected in ${res.elapsed}s`
      + (res.inverted ? ' (inverted)' : '') + ` · ${res.backend}`, 'ok');
    (res.warnings || []).forEach((w) => status(w, 'warn'));
    // The work happens here and the result belongs in PhotoCraft: one press, one outcome, and the
    // mode select decides whether that outcome is ants, a cut-out, a mask or a layer.
    show = true;
  } catch (e) {
    status(e.message, 'bad');
  } finally {
    setBusy(false);
    draw();
  }
  if (show) await sendToPc('selection', el.applyas.value === 'matte'
    ? (el.hairdge.checked ? 'Cutting out — PixelMatte hair edge, about a minute…'
                          : 'Cutting out — real alpha, about ten seconds…') : undefined);
}

function bgPayload() {
  const t = el.bgtype.value;
  if (t === 'solid') return { type: 'solid', color: el.bgc1.value };
  if (t === 'gradient') return { type: 'gradient', color: el.bgc1.value, color2: el.bgc2.value, angle: 90 };
  return { type: 'transparent' };
}

async function makeCutout() {
  if (!state.mask || isBusy()) return;
  setBusy(true, 'Cutting…');
  try {
    const res = await post('/api/cutout', {
      id: state.src.id,
      mask_id: state.mask.mask_id,
      feather: parseFloat(el.feather.value),
      bg: bgPayload(),
      hair_edge: el.hairdge.checked && el.applyas.value === 'matte',
      tightness: parseFloat(el.tightness.value),
    });
    state.cutout = res;
    state.cutoutImg = await loadImage(res.url + '?t=' + Date.now());
    setView('cutout');
    draw();
    status(`Cutout ready — ${res.width}×${res.height}${res.solid ? ' on background' : ' with alpha'}.`, 'ok');
  } catch (e) {
    status(e.message, 'bad');
  } finally {
    setBusy(false);
  }
}

async function sendToPc(mode, busyText) {
  if (!state.mask || isBusy()) return;
  const apply = mode === 'selection' ? el.applyas.value : 'selection';
  const busyLabel = busyText || (mode === 'cutout' ? 'Exporting…'
    : apply === 'matte' ? (el.hairdge.checked ? 'Cutting out — PixelMatte hair edge, about a minute…'
                                              : 'Cutting out — real alpha, about ten seconds…')
    : (apply === 'selection' ? 'Selecting in PhotoCraft…' : 'Applying in PhotoCraft…'));
  setBusy(true, busyLabel);
  try {
    const res = await post('/api/export', {
      id: state.src.id,
      mask_id: state.mask.mask_id,
      phrase: el.phrase.value.trim(),
      feather: parseFloat(el.feather.value),
      bg: bgPayload(),
      mode,
      apply,
      // Refine Edge is a Layer-mask tool: never send it for a plain selection, even if the box
      // was left ticked from mask mode (PhotoCraft's refineEdge replaces the layer).
      refine: (el.applyas.value === 'mask' && el.hairrefine.checked) ? 'smart' : 'off',
      refine_radius: parseFloat(el.hairradius.value),
      hair_edge: el.hairdge.checked && el.applyas.value === 'matte',
      tightness: parseFloat(el.tightness.value),
    });
    status((res.ok ? '<span class="ok">' : '<span class="bad">') + res.message + '</span>');
    if (res.matte_error) status('Matte failed, fell back to a selection: ' + res.matte_error, 'warn');
    if (res.doc) status('Document: <span class="meta">' + res.doc + '</span>');
    refreshPc();
    if (res.folder) status('Folder: <span class="meta">' + res.folder + '</span>');
  } catch (e) {
    status(e.message, 'bad');
  } finally {
    setBusy(false);
  }
}

/* The split column runs without a window decoration — the wrapper clears that window's border — so
   the panel's own strip is the top of the window: same colour, same edge, as the editor beside it,
   which is the whole point of stripping it. A frameless window has no title bar at all, so the strip
   takes over the two things a title bar did that a page can supply: something to drag the window by
   (the CSS app-region) and a close control. Both switch on only when the window really is frameless;
   in a browser tab outerHeight − innerHeight is the tab strip plus toolbar, tens of pixels. */
function initWindowChrome() {
  // A --app window is the only thing that reports standalone; a tab reports "browser". The size test
  // is the fallback for a build that answers differently — a decorated window is ~27 px taller than
  // its page and a few px wider, a frameless one within a pixel (measured: 430x1200 page in a
  // 435x1201 window).
  const frameless = window.matchMedia('(display-mode: standalone)').matches
    || ((window.outerHeight - window.innerHeight) < 40
        && (window.outerWidth - window.innerWidth) < 12);
  if (!frameless) return;
  document.body.classList.add('frameless');
  if (!el.winclose) return;
  el.winclose.addEventListener('click', () => {
    window.close();   // allowed for a window the browser opened, which this is
    // If it is refused, end the process that carries the --app= argument instead — its own window,
    // matched exactly as the split wrapper matches it, so the user's browser is never touched.
    setTimeout(() => { if (!window.closed) post('/api/window/close', {}).catch(() => {}); }, 300);
  });
}

function setPreview(on, remember) {
  const compact = !on;
  document.body.classList.toggle('compact', compact);
  // compact = the log is the window footer, so it is always in view and never covers a control;
  // with the preview it belongs back at the bottom of the sidebar
  // the log dock (bar + foldable log) moves as one piece
  const log = document.querySelector('#logdock');
  const app = document.querySelector('#app');
  const side = document.querySelector('#side');
  if (compact && log.parentElement !== app) app.appendChild(log);
  else if (!compact && log.parentElement !== side) side.appendChild(log);
  el.previewbtn.classList.toggle('on', on);
  if (remember) safeStore.set('cutout-preview', on ? '1' : '0');
  if (on) draw();
}

async function clearAll() {
  if (isBusy()) { status('A job is still running — wait for it to finish before clearing.', 'warn'); return; }
  try { await post('/api/reset', {}); } catch (e) { /* the UI is reset regardless */ }
  state.src = null; state.img = null;
  state.mask = null; state.maskImg = null;
  state.cutout = null; state.cutoutImg = null;
  state.pin = null;
  state.liveDoc = null;
  state.view = 'original'; state.zoom = 'fit';
  el.phrase.value = '';
  document.querySelectorAll('#chips .chip').forEach((c) => c.classList.remove('on'));
  el.srcname.textContent = 'no picture pulled yet — press Execute Cutout';
  el.pinline.textContent = '';
  el.pinline.style.color = '';
  el.metasize.textContent = '';
  el.metasel.textContent = '';
  el.empty.style.display = '';
  const ctx = el.canvas.getContext('2d');
  ctx.clearRect(0, 0, el.canvas.width, el.canvas.height);
  el.canvas.width = 10; el.canvas.height = 10;
  updatePinUi();
  document.querySelectorAll('#viewseg button').forEach((b) => b.classList.toggle('active', b.dataset.view === 'original'));
  document.querySelectorAll('#zoomseg button').forEach((b) => b.classList.toggle('active', b.dataset.zoom === 'fit'));
  el.status.innerHTML = '';
  state.logExplicit = false;
  status('Ready.', '');
  setBusy(false);
  refreshPc();
}

/* One press, no parameters. Whatever PhotoCraft has open goes back beside the picture it came
   from — a picture the engine made goes back into ComfyUI's output folder, next to its render —
   with the next free version number on the end (name_v1.png, name_v2.png, …). */
async function quickExport() {
  if (isBusy()) return;
  el.qe.disabled = true;
  el.qe.textContent = 'Exporting…';
  try {
    const res = await post('/api/quick-export', {});
    const where = res.origin === 'comfy' ? ' beside its ComfyUI render' : '';
    status(`<span class="meta">Quick export</span> ${res.doc} → <b>${res.path}</b>` +
           ` (v${res.version}${where})`, 'ok');
  } catch (e) {
    status('Quick export failed: ' + e.message, 'bad');
  } finally {
    el.qe.textContent = 'Quick Export';
    el.qe.disabled = state.busy;
  }
}

// Polled wrapper: only one status read in flight, so an occluded PhotoCraft (slow answer) cannot
// pile up requests when a document tab is switched there.
async function refreshPc() {
  if (state.pcRefreshing) return;
  state.pcRefreshing = true;
  try {
    return await refreshPcInner();
  } finally {
    state.pcRefreshing = false;
  }
}

async function refreshPcInner() {
  if (!el.pcline) return;
  const setPcLine = (text, color) => {
    [el.pcline, el.upcline].forEach((n) => {
      if (!n) return;
      n.textContent = text;
      n.style.color = color || '';
    });
  };
  try {
    const s = await (await fetch('/api/photocraft/doc', { signal: AbortSignal.timeout(15000) })).json();
    if (!s.control_up) {
      state.liveDoc = null;
      setPcLine(s.running
        ? 'PhotoCraft: open, but without its control server — quit it (Ctrl+Q) to let this app drive it'
        : 'PhotoCraft: closed — a press starts it', s.running ? 'var(--pink)' : '');
      return;
    }
    const d = s.doc;
    if (!d || !d.name) {
      state.liveDoc = null;
      setPcLine('PhotoCraft: empty document — open a picture there');
      postLayersToEngine([]);
      return;
    }
    const sel = d.hasSelection ? ' · has a selection' : '';
    state.liveDoc = d.name;
    setPcLine(`PhotoCraft: ${d.name} · ${d.width}×${d.height}${sel}`);
    postLayersToEngine(d.layers || []);
    const switched = !!(state.pin && state.pin.doc !== d.name);
    // The button stays visible in every state: it switches to whatever document tab is active in
    // PhotoCraft, and is highlighted when that differs from the pinned source.
    if (el.pcfbtn) {
      el.pcfbtn.hidden = false;
      el.pcfbtn.classList.toggle('attn', switched);
    }
    if (switched) {
      el.pinline.textContent = `PhotoCraft now shows ${d.name} — press From PhotoCraft to switch`;
      el.pinline.style.color = 'var(--pink)';
    } else if (state.pin) {
      updatePinUi();
      el.pinline.style.color = '';
    }
    return s;
  } catch (e) {
    state.liveDoc = null;
    setPcLine('PhotoCraft: status unavailable');
  }
  return null;
}

// The picture already open in PhotoCraft is the picture this app works on: pick it up at boot
// instead of asking for it a second time. /api/state only asks whether the control port is up —
// reading the document itself goes through the bridge, which raises the window first.
async function autoPull() {
  if (state.src) return;
  let st;
  try { st = await (await fetch('/api/state')).json(); } catch (e) { return; }
  if (!st || !st.photocraft || !st.photocraft.control_up) { refreshPc(); return; }
  // Pull only when PhotoCraft actually has a picture open: an empty document is a normal state,
  // not a failure — asking the bridge for it used to land a red "no image open" error in the log.
  let live = null;
  try { live = await (await fetch('/api/photocraft/doc', { signal: AbortSignal.timeout(15000) })).json(); }
  catch (e) { live = null; }
  if (!live || !live.doc || !live.doc.name) { refreshPc(); return; }
  status('PhotoCraft is drivable — pulling the picture it has open.');
  await pullFromPc();
}

/* ------------------------------------------------------------------ wiring */

/* A setting that changes the composite makes any cached cut-out preview stale. */
function invalidateCutout() {
  if (!state.cutout && !state.cutoutImg) return;
  state.cutout = null; state.cutoutImg = null;
  if (state.view === 'cutout' && !document.body.classList.contains('compact')) setView('cutout');
}

function setView(v) {
  state.view = v;
  document.querySelectorAll('#viewseg button').forEach((b) => b.classList.toggle('active', b.dataset.view === v));
  // The cut-out picture is only needed by the preview, so it is made when that view is asked for
  // rather than by a button of its own.
  if (v === 'cutout' && state.mask && !state.cutout && !isBusy()) {
    makeCutout();
    return;
  }
  draw();
}

function initTheme() {
  // One look, no picker: the app is a pane of PhotoCraft, so it wears the editor's graphite theme.
  // (The four neon themes and the localStorage key they used are gone with the picker.)
  document.documentElement.setAttribute('data-theme', 'photocraft');
  safeStore.remove('cutout-theme');
}

function initPanels() {
  document.querySelectorAll('.panel-head').forEach((h) => {
    if (!h.hasAttribute('role')) h.setAttribute('role', 'button');
    if (!h.hasAttribute('tabindex')) h.setAttribute('tabindex', '0');
    const toggle = () => {
      const panel = h.parentElement;
      panel.classList.toggle('closed');
      h.setAttribute('aria-expanded', panel.classList.contains('closed') ? 'false' : 'true');
    };
    h.addEventListener('click', toggle);
    h.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); }
    });
  });
}

async function initState() {
  try {
    const st = await (await fetch('/api/state')).json();
    if (st.pin && st.pin.doc) {
      el.pinline.textContent = `PhotoCraft has ${st.pin.doc} open — press Execute Cutout to pull it`;
    }
    // The stack the panel is driving used to sit in the strip as a badge; the strip is now the app's
    // name and its buttons, so only a real problem is reported — in the log bar, which keeps the
    // newest message (a failure is what needs the room, not the name of a working engine).
    if (!st.ok) {
      status('No usable ComfyUI stack: ' + (st.backends || []).map((b) => b.name + ': ' + b.reason).join(' | '), 'bad');
    }
    el.chips.innerHTML = '';
    (st.chips || []).forEach((c) => {
      const b = document.createElement('button');
      b.className = 'chip';
      b.textContent = c;
      b.addEventListener('click', () => {
        const parts = el.phrase.value.split(',').map((s) => s.trim()).filter(Boolean);
        const at = parts.indexOf(c);
        if (at >= 0) parts.splice(at, 1); else parts.push(c);
        el.phrase.value = parts.join(', ');
        b.classList.toggle('on', at < 0);
      });
      el.chips.appendChild(b);
    });
  } catch (e) {
    status('Cannot read /api/state: ' + e.message, 'bad');
  }
}

el.phrase.addEventListener('keydown', (e) => { if (e.key === 'Enter') find(); });
el.find.addEventListener('click', find);

el.pcfile.addEventListener('click', () => sendToPc('cutout'));
el.previewbtn.addEventListener('click', () => {
  setPreview(document.body.classList.contains('compact'), true);
});
el.clearbtn.addEventListener('click', clearAll);
if (el.qe) el.qe.addEventListener('click', quickExport);

if (el.btnlog) {
  el.btnlog.addEventListener('click', () => {
    state.logExplicit = true;
    setLogOpen(el.status.hidden, true);
  });
  let savedLog = null;
  try { savedLog = safeStore.get(LOG_KEY); } catch (e) { /* private mode */ }
  // absent key = never touched = folded; present = the user's own decision
  // Shown by default: the sequence of what happened is part of the app, not a hidden drawer.
  setLogOpen(savedLog === null ? true : savedLog === '1', false);
}

el.threshold.addEventListener('input', () => { el.thv.textContent = parseFloat(el.threshold.value).toFixed(2); });
el.refine.addEventListener('input', () => { el.rfv.textContent = el.refine.value; });
el.feather.addEventListener('input', () => { el.ftv.textContent = parseFloat(el.feather.value).toFixed(1) + ' px'; });
el.hairradius.addEventListener('input', () => { el.hrv.textContent = el.hairradius.value + ' px'; });
el.hairrefine.addEventListener('change', () => { updateRefineRows(); });
el.tightness.addEventListener('input', () => { el.tgv.textContent = parseFloat(el.tightness.value).toFixed(1); });
el.hairdge.addEventListener('change', () => { updateRefineRows(); });
if (el.advinfobtn && el.advinfobackdrop) {
  const closeInfo = () => {
    el.advinfobackdrop.hidden = true;
    el.advinfobtn.setAttribute('aria-expanded', 'false');
  };
  // Inside <summary>, so the click must not bubble: the i opens the notes dialog, not the details row.
  el.advinfobtn.addEventListener('click', (e) => {
    e.preventDefault();
    e.stopPropagation();
    const open = el.advinfobackdrop.hidden;
    el.advinfobackdrop.hidden = !open;
    el.advinfobtn.setAttribute('aria-expanded', open ? 'true' : 'false');
    if (open) el.advinfobackdrop.querySelector('#advinfoClose')?.focus();
  });
  el.advinfobackdrop.addEventListener('click', (e) => {
    if (e.target === el.advinfobackdrop) closeInfo();
  });
  el.advinfoclose?.addEventListener('click', closeInfo);
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !el.advinfobackdrop.hidden) closeInfo();
  });
}

// Edge controls stay in the list in every mode so they are findable: a row the current
// "PhotoCraft gets" mode cannot use is greyed out and its label names the mode that enables it.
function updateRefineRows() {
  const mode = el.applyas.value;
  const isMask = mode === 'mask';
  const isMatte = mode === 'matte';
  el.hairdge.disabled = !isMatte;
  el.tightness.disabled = !isMatte || !el.hairdge.checked;
  el.hairlabel.textContent = isMatte ? 'Hair edge — PixelMatte (~1 min)'
    : 'Hair edge — PixelMatte · needs Cut out mode';
  el.hairedgefield.style.opacity = isMatte ? '' : '0.55';
  el.hairrefine.disabled = !isMask;
  // Radius is usable whenever the mode is Layer mask (ticking Refine Edge only turns it on).
  el.hairradius.disabled = !isMask;
  el.reflabel.textContent = isMask ? 'PhotoCraft Refine Edge'
    : 'PhotoCraft Refine Edge · needs Layer mask mode';
  el.hrlabel.textContent = isMask ? 'Hair radius' : 'Hair radius · needs Layer mask mode';
  el.refinerow.style.opacity = isMask ? '' : '0.55';
  el.hairfield.style.opacity = isMask ? '' : '0.55';
}
el.applyas.addEventListener('change', () => { updateRefineRows(); invalidateCutout(); });
el.bgtype.addEventListener('change', () => {
  el.bgtwo.style.display = el.bgtype.value === 'transparent' ? 'none' : 'flex';
  invalidateCutout();
});
[el.feather, el.hairdge, el.tightness, el.bgc1, el.bgc2].forEach((n) => {
  if (n) n.addEventListener('input', invalidateCutout);
});

document.querySelectorAll('#viewseg button').forEach((b) => {
  b.addEventListener('click', () => setView(b.dataset.view));
});
document.querySelectorAll('#zoomseg button').forEach((b) => {
  b.addEventListener('click', () => {
    state.zoom = b.dataset.zoom;
    document.querySelectorAll('#zoomseg button').forEach((x) => x.classList.toggle('active', x === b));
    draw();
  });
});

window.addEventListener('resize', () => draw());


// ---------------------------------------------------------------------------------------------
// Tabs: Cutout (the panel above) and Generate (the image engine, embedded). The engine is its own
// process on its own port — same as ComfyUI behind it — so this page starts it when its tab is
// first opened and then embeds it. Finished renders postMessage up and are opened in PhotoCraft.
// ---------------------------------------------------------------------------------------------
// The engine's port is the server's business (config.json ai_engine.port / PHOTOCRAFT_AI_ENGINE_PORT);
// /api/ai/status reports it, so this page never hardcodes one.
let ENGINE_PORT = 7957;
let ENGINE_TOKEN = "";   // shared secret from /api/ai/status, needed when the panel is opened remotely

/* The embedded engine is the only window that may talk to these handlers. */
function engineOrigin() { return `http://${location.hostname}:${ENGINE_PORT}`; }
function fromEngine(ev) {
  const w = el.genframe && el.genframe.contentWindow;
  return !!(w && ev.source === w && ev.origin === engineOrigin());
}

function engineUrl() {
  // same host the panel was served from, so this works over the tailnet too.
  // The v= stamp makes every panel load fetch the engine's HTML/JS afresh: an engine page that was
  // already open kept running pre-fix JavaScript and silently dropped checkbox ticks.
  const tok = ENGINE_TOKEN ? `&token=${encodeURIComponent(ENGINE_TOKEN)}` : "";
  return `http://${location.hostname}:${ENGINE_PORT}/?theme=photocraft&embed=1&v=${Date.now()}${tok}`;
}

/* The engine state line sits in the destination row, so the running message (the normal case) is
   kept out of the way — it shows only while the engine is not usable. */
function setGenline(text, ok) {
  if (!el.genline) return;
  el.genline.textContent = text;
  el.genline.hidden = !!ok;
}

async function engineStatus() {
  try {
    const r = await fetch('/api/ai/status');
    const st = await r.json();
    if (st.port) ENGINE_PORT = st.port;
    if (st.token) {
      const changed = st.token !== ENGINE_TOKEN;
      ENGINE_TOKEN = st.token;
      // iframe already loaded without the token (remote panel): reload it with the token
      if (changed && el.genframe && el.genframe.src && !el.genframe.src.includes("token=")) el.genframe.src = engineUrl();
    }
    if (st.mode && ['document', 'layer'].includes(st.mode)) el.aimode.value = st.mode;
    setGenline(st.up
      ? 'engine: running on ' + st.port + ' — finished images open in PhotoCraft'
      : 'engine: not running — opening the Generate tab starts it', !!st.up);
    return st;
  } catch (e) {
    setGenline('engine: this panel cannot reach its own server', false);
    return { up: false };
  }
}

async function startEngine() {
  setGenline('engine: starting…', false);
  try {
    const r = await fetch('/api/ai/start', { method: 'POST' });
    const st = await r.json().catch(() => ({}));
    if (!r.ok) {
      setGenline('engine: did not start — ' + (st.detail || ('HTTP ' + r.status)), false);
      return false;
    }
    setGenline(st.up
      ? 'engine: ' + (st.started ? 'started' : 'already running') + ' — finished images open in PhotoCraft'
      : 'engine: did not start', !!st.up);
    return st.up;
  } catch (e) {
    setGenline('engine: ' + e.message, false);
    return false;
  }
}

async function loadEngineFrame() {
  if (el.genframe.src) return;
  const up = (await engineStatus()).up || (await startEngine());
  if (!up) return;
  el.genframe.src = engineUrl();
}

function switchTab(name, remember = true) {
  const tab = ['generate', 'cutout', 'upscale'].includes(name) ? name : 'cutout';
  document.body.dataset.tab = tab;
  el.tabcutout.hidden = tab !== 'cutout';
  el.tabgenerate.hidden = tab !== 'generate';
  if (el.tabupscale) el.tabupscale.hidden = tab !== 'upscale';
  el.tabs.forEach((b) => { b.classList.toggle('active', b.dataset.tab === tab); b.setAttribute('aria-selected', b.dataset.tab === tab ? 'true' : 'false'); });
  const subs = {
    generate: 'generate · send to PhotoCraft',
    cutout: 'make · cut out',
    upscale: 'upscale · new PhotoCraft tab',
  };
  el.brandsub.textContent = subs[tab];
  if (remember) { safeStore.set('cutout-tab', tab) }
  if (tab === 'generate') loadEngineFrame();
  else if (tab === 'upscale') { refreshPc(); draw(); }
  else draw();
  if (el.upscalebtn) el.upscalebtn.disabled = state.upbusy || state.busy;
  // leaving Generate folds the engine's settings sheet, so coming back lands on the prompt
  if (tab !== 'generate' && el.genframe && el.genframe.dataset.loaded === '1') {
    postEngineSettings('close');
  }
}

// ---- Engine settings sheet (the gear in the topbar) -------------------------------------------
// The engine's own Defaults and Models tabs are hidden inside the panel; the gear asks the engine
// (different origin, so postMessage) to open them as a sheet over its column. Pressed before the
// frame has loaded, the open is sent on the frame's load event instead.
let pendingSettings = false;
function postEngineSettings(action) {
  const w = el.genframe && el.genframe.contentWindow;
  if (!w || !el.genframe.src) return false;
  try { w.postMessage({ type: 'photocraft-ai-settings', action }, engineOrigin()); return true; }
  catch (e) { return false; }
}
if (el.settingsbtn) {
  el.settingsbtn.addEventListener('click', async () => {
    if (document.body.dataset.tab !== 'generate') switchTab('generate');
    pendingSettings = true;
    await loadEngineFrame();
    if (el.genframe && el.genframe.dataset.loaded === '1') {
      pendingSettings = false;
      postEngineSettings('open');
    }
  });
}
if (el.genframe) {
  el.genframe.addEventListener('load', () => {
    el.genframe.dataset.loaded = '1';
    if (pendingSettings) { pendingSettings = false; postEngineSettings('open'); }
  });
}
// The engine's Post-processing section reports into this log instead of a toast over the panel.
window.addEventListener('message', (ev) => {
  const d = ev.data;
  if (!d || d.type !== 'photocraft-ai-log' || !fromEngine(ev) || !d.text) return;
  status(`<span class="meta">POST</span> ${d.text}`, d.cls === 'bad' ? 'bad' : 'ok');
});

// The engine says when its settings sheet is up, so the panel can fold its bottom bar under it.
window.addEventListener('message', (ev) => {
  const d = ev.data;
  if (!d || d.type !== 'photocraft-ai-settings-state' || !fromEngine(ev)) return;
  document.body.classList.toggle('settings-open', !!d.open);
});

/* ---- AI upscale (Clarity Upscaler app: Kandinsky ImageSR or SeedVR2) ------------------------
 * One press: the server exports what PhotoCraft has open as a flattened composite (every visible
 * layer and adjustment), the Clarity Upscaler runs the chosen workflow at 2x or 4x, and the
 * finished PNG is opened in PhotoCraft as a new document beside the original. The request stays
 * open until the render lands, so the button carries the busy state. */
function setUpBusy(on, label) {
  state.upbusy = on;
  const busy = isBusy();
  if (el.upscalebtn) {
    el.upscalebtn.disabled = busy;
    el.upscalebtn.textContent = on ? (label || 'Upscaling…') : 'Upscale';
  }
  [...el.upscaleseg, ...el.upscalemodel, ...(el.upscalefix || []), ...(el.upscaleorig || [])]
    .forEach((b) => { b.disabled = busy; });
  [el.upcreativity, el.upcolormatch, el.upoverlap, el.upseed].forEach((i) => { if (i) i.disabled = busy; });
  // The cut-out actions touch the same PhotoCraft document — none of them runs during an upscale.
  el.find.disabled = busy;
  if (el.qe) el.qe.disabled = busy;
  if (el.clearbtn) el.clearbtn.disabled = busy;
  if (el.pcfbtn) el.pcfbtn.disabled = busy;
}

async function upscaleNow() {
  if (state.upbusy || state.busy) return;
  const scale = state.scale === 'x4' ? 'x4' : 'x2';
  const engine = state.engine === 'seedvr2' ? 'seedvr2' : 'kandinsky';
  const engineName = engine === 'seedvr2' ? 'SeedVR2' : 'Kandinsky';
  const scaleName = scale === 'x4' ? '4×' : '2×';
  setUpBusy(true, `Upscaling ${scaleName}…`);
  status(`<span class="meta">Upscale</span> consolidating the PhotoCraft image and running ${engineName} ${scaleName}…`, 'warn');
  try {
    const body = { scale, engine, artifact_fix: state.artifactFix !== false,
                   origcopy: state.origcopy || 'off' };
    if (engine === 'seedvr2') body.seed = Number.isFinite(state.seed) ? state.seed : -1;
    else { body.creativity = state.creativity; body.colormatch = state.colormatch; body.overlap = state.overlap; }
    const res = await post('/api/upscale', body);
    const size = Array.isArray(res.size) ? ` (${res.size[0]}×${res.size[1]})` : '';
    const src = res.source && res.source.name ? res.source.name : 'image';
    const secs = res.seconds ? ` in ${res.seconds} s` : '';
    const orig = res.original ? ' <span class="meta">+ original-size copy</span>' : '';
    status(`<span class="meta">Upscale</span> ${engineName} ${scaleName}: ${src} → opened in PhotoCraft as <b>${res.doc}</b>${size}${secs}.${orig}`, 'ok');
    state.liveDoc = res.doc;
    refreshPc();
  } catch (e) {
    status('<span class="meta">Upscale</span> ' + e.message, 'bad');
    refreshPc();
  } finally {
    setUpBusy(false);
  }
}

// A finished render announces itself; open it in PhotoCraft the way the user chose.
window.addEventListener('message', async (ev) => {
  const d = ev.data;
  if (!d || d.type !== 'photocraft-ai-render' || !d.filename || !fromEngine(ev)) return;
  // A render made from the picture open in PhotoCraft goes back into that same document as a new
  // layer above it, so the original stays intact underneath instead of a second document opening.
  const mode = d.from_photocraft ? 'layer' : el.aimode.value;
  status(`<span class="meta">AI</span> ${d.filename} — sending to PhotoCraft${mode === 'layer' ? ' as a new layer' : ''}…`, 'warn');
  try {
    const r = await fetch('/api/ai/deliver', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ filename: d.filename, subfolder: d.subfolder || '',
                             prompt: d.prompt || '', mode }),
    });
    const res = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(res.detail || res.message || ('HTTP ' + r.status));
    if (!res.doc) throw new Error('PhotoCraft did not report a document — press Generate again.');
    if (res.mode === 'layer') {
      const over = res.above ? ` above “${res.above}”` : '';
      status(`<span class="meta">AI</span> added as a new layer “${res.layer_name}”${over} in <b>${res.doc}</b> — the original layer is untouched.`, 'ok');
    } else {
      const size = Array.isArray(res.size) && res.size[0] ? ` (${res.size[0]}×${res.size[1]})` : '';
      status(`<span class="meta">AI</span> opened in PhotoCraft as <b>${res.doc}</b>${size}.`, 'ok');
    }
    state.liveDoc = res.doc;
    updatePinUi();
    refreshPc();
    // The Post-processing section sits in the engine's frame and its summary describes the document:
    // tell it a new picture landed (and whether the ticked adjustments came with it).
    try {
      el.genframe.contentWindow.postMessage({
        type: 'photocraft-ai-delivered', doc: res.doc, adjustments: res.adjustments || [],
      }, engineOrigin());
    } catch (e) { /* the frame is gone */ }
  } catch (e) {
    status(`<span class="meta">AI</span> could not deliver that image: ${e.message}`, 'bad');
  }
});

// Diagnostic drag log for the panel page (the window around the engine frame).
window.__dragLog = window.__dragLog || [];
const postDiag = (source, ev, types, target, detail) => {
  try {
    fetch('/api/diag/drag', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ source, ev, types, target, detail: detail || '' }) }).catch(() => {});
  } catch (e) { /* logging only */ }
};
let lastPanelDiag = 0;
["dragenter", "dragover", "drop"].forEach((name) => {
  window.addEventListener(name, (e) => {
    const dt = e.dataTransfer;
    try {
      const types = Array.from((dt && dt.types) || []);
      const target = (e.target && (e.target.id || e.target.tagName)) || "";
      window.__dragLog.push({ t: name, types, target, ts: Date.now() });
      if (window.__dragLog.length > 300) window.__dragLog.shift();
      const now = Date.now();
      if (name !== 'dragover' || now - lastPanelDiag > 500) {
        lastPanelDiag = now;
        postDiag('panel', name, types, target, JSON.stringify({ x: e.clientX, y: e.clientY }));
      }
    } catch (err) { /* logging only */ }
  }, true);
});
// The engine frame cannot reach the panel's server directly on another origin: it sends its drag
// events up to this page, which writes them to the same log.
window.addEventListener('message', (ev) => {
  const d = ev.data;
  if (!d || d.type !== 'photocraft-ai-dragdiag' || !fromEngine(ev)) return;
  // The drag is over the embedded engine's frame now, which draws its own drop overlay: the
  // panel's overlay must come off or it stays over the whole window after a drop in the frame
  // (the frame takes the drop, so this document's drop handler never runs).
  if (d.ev === 'dragenter' || d.ev === 'dragover' || d.ev === 'drop') {
    document.body.classList.remove('image-drop', 'pose-drop');
  }
  postDiag('engine', d.ev || '', d.types || [], d.target || '', d.detail || '');
});

// A layer dragged from PhotoCraft anywhere onto the panel (the tab strip, the header, the area
// round the engine frame) is taken here too: the engine frame only receives drops inside its own
// box, and the drop must not die on the panel chrome around it.
function overEngineFrame(e) {
  const f = el.genframe;
  if (!f) return false;
  const r = f.getBoundingClientRect();
  return e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom;
}
function panelDragAccepted(e) {
  if (!state.liveDoc || overEngineFrame(e)) return false;   // the engine handles its own drops
  const types = Array.from((e.dataTransfer && e.dataTransfer.types) || []);
  return types.length > 0 || e.dataTransfer;
}
window.addEventListener("dragover", (e) => {
  if (!panelDragAccepted(e)) return;
  e.preventDefault();
  if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
});
window.addEventListener("drop", async (e) => {
  if (!panelDragAccepted(e)) return;   // the engine's own drop handler takes drops over its frame
  e.preventDefault();
  let layer = { id: '@active', name: 'active layer' };
  try {
    const raw = e.dataTransfer.getData('application/x-photocraft-layer');
    if (raw) layer = JSON.parse(raw);
    else {
      const txt = (e.dataTransfer.getData('text/plain') || '').trim();
      if (txt && !txt.startsWith('photocraft-layer:')) layer = { id: txt, name: txt };
      else if (txt.startsWith('photocraft-layer:')) {
        const nm = txt.slice('photocraft-layer:'.length);
        layer = { id: nm, name: nm };
      }
    }
  } catch (err) { /* fall through to the active layer */ }
  await handLayerToEngine(layer);
});

async function handLayerToEngine(layer) {
  const w = el.genframe && el.genframe.contentWindow;
  if (!w) return;
  status(`<span class="meta">AI</span> exporting layer “${layer.name || layer.id}” from PhotoCraft…`, 'warn');
  try {
    const r = await fetch('/api/photocraft/layer', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ layer: String(layer.id || '@active') }),
    });
    const res = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(res.detail || res.message || ('HTTP ' + r.status));
    const src = res.source || {};
    if (!src.id) throw new Error('PhotoCraft gave nothing back');
    const got = await fetch(`/files/sources/${src.id}.png?t=${Date.now()}`);
    if (!got.ok) throw new Error('the exported layer could not be read back');
    const buf = await got.arrayBuffer();
    w.postMessage({ type: 'photocraft-ai-layer-push', buffer: buf, mime: 'image/png',
      name: `${(res.layer && res.layer.name) || 'layer'}.png`, doc: (res.doc || {}).name || '',
      width: src.width, height: src.height }, engineOrigin(), [buf]);
    status(`<span class="meta">AI</span> layer <b>${(res.layer && res.layer.name) || layer.name}</b> from ${(res.doc || {}).name || 'PhotoCraft'} dropped on the panel → engine.`, 'ok');
  } catch (err) {
    status(`<span class="meta">AI</span> could not export that layer: ${err.message}`, 'bad');
  }
}

// The layers of the document open in PhotoCraft, offered to the embedded engine as drag sources:
// the user drags a layer into the image area and it becomes image 1 (or image 2, 3 … when image 1
// is already set). The panel is the only side that can talk to PhotoCraft's control port, so the
// engine asks and the panel answers with the layer list and with a single layer exported as PNG.
let pcLayersSeen = "";
function postLayersToEngine(layers) {
  const w = el.genframe && el.genframe.contentWindow;
  if (!w) return;
  const list = (layers || []).map(l => ({ id: l.id, name: l.name || '', kind: l.kind || '', visible: !!l.visible }));
  const key = JSON.stringify(list.map(l => [l.id, l.name, l.kind, l.visible]));
  if (key === pcLayersSeen) return;
  pcLayersSeen = key;
  try { w.postMessage({ type: 'photocraft-ai-layers', layers: list }, engineOrigin()); } catch (e) { /* frame gone */ }
}

window.addEventListener('message', async (ev) => {
  const d = ev.data;
  if (!d || !fromEngine(ev)) return;
  if (d.type === 'photocraft-ai-want-layers') {
    try {
      const s = await (await fetch('/api/photocraft/doc', { signal: AbortSignal.timeout(15000) })).json();
      const layers = (s.doc && s.doc.layers) || [];
      postLayersToEngine(layers);
      try { ev.source.postMessage({ type: 'photocraft-ai-layers', id: d.id, layers }, ev.origin); } catch (e) { /* gone */ }
    } catch (e) {
      try { ev.source.postMessage({ type: 'photocraft-ai-layers', id: d.id, layers: [] }, ev.origin); } catch (_) { /* gone */ }
    }
    return;
  }
  if (d.type === 'photocraft-ai-want-layer') {
    const reply = (payload, transfer) => {
      try { ev.source.postMessage({ type: 'photocraft-ai-layer', id: d.id, ...payload }, ev.origin, transfer || []); }
      catch (e) { /* the engine window went away */ }
    };
    status(`<span class="meta">AI</span> exporting layer “${d.name || d.layer}” from PhotoCraft…`, 'warn');
    try {
      const r = await fetch('/api/photocraft/layer', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ layer: String(d.layer) }),
      });
      const res = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(res.detail || res.message || ('HTTP ' + r.status));
      const src = res.source || {};
      if (!src.id) throw new Error('PhotoCraft gave nothing back');
      const got = await fetch(`/files/sources/${src.id}.png?t=${Date.now()}`);
      if (!got.ok) throw new Error('the exported layer could not be read back');
      const buf = await got.arrayBuffer();
      const lname = (res.layer && res.layer.name) || d.name || 'layer';
      const docName = (res.doc || {}).name || '';
      reply({ buffer: buf, mime: 'image/png', name: `${lname}.png`, width: src.width, height: src.height,
              doc: docName, layer: res.layer || null }, [buf]);
      state.liveDoc = docName || state.liveDoc;
      status(`<span class="meta">AI</span> layer <b>${lname}</b> from ${docName || 'PhotoCraft'} handed to the engine.`, 'ok');
    } catch (e) {
      reply({ error: e.message });
      status(`<span class="meta">AI</span> could not export that layer: ${e.message}`, 'bad');
    }
  }
});

// The embedded engine asks for the picture open in PhotoCraft (I2I with "use PhotoCraft"):
// it is a different origin, so the panel reads the document here and posts the PNG back.
window.addEventListener('message', async (ev) => {
  const d = ev.data;
  if (!d || d.type !== 'photocraft-ai-want-source' || !fromEngine(ev)) return;
  const reply = (payload, transfer) => {
    try { ev.source.postMessage({ type: 'photocraft-ai-source', id: d.id, ...payload }, ev.origin, transfer || []); }
    catch (e) { /* the engine window went away */ }
  };
  try {
    const r = await fetch('/api/photocraft/pull', { method: 'POST' });
    const res = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(res.detail || res.message || ('HTTP ' + r.status));
    let src = res.source || {};
    if (!src.id) throw new Error('PhotoCraft gave nothing back');
    const docName = (res.doc || {}).name || 'the open document';

    // Layer references. A layer named "image 2" / "image 3" is the workflow's image_N, so the
    // prompt's "image 2" means exactly that layer. When a reference layer exists the composite is
    // no longer the picture being edited: the document's own image-1 export is, with the reference
    // layers left out of it — they are material, not something drawn on the canvas.
    //
    // Only the Qwen-Image 2.1 encoder has image_2 … image_16, and the engine says so with
    // `references: false`, which keeps every other model on a single image. Those layers are then
    // named back to the engine (from the pull's own layer list, so nothing is exported for nothing)
    // so the strip can say they are not being sent.
    const refLayerRe = /^\s*(?:image|img|picture|ref|input)\s*[_\-–]?\s*(\d{1,2})\b/i;
    const namedRefs = (res.layers || [])
      .map(l => (l && l.name) || '')
      .filter(n => {
        const m = n && n.match(refLayerRe);
        // image 1 is the picture itself, which IS handed over — only image_2 upward is left out.
        return m && parseInt(m[1], 10) > 1;
      });
    let refs = [];
    let refNote = '';
    let ignoredRefs = [];
    if (d.references === false) {
      ignoredRefs = namedRefs;
    } else {
      try {
        const rr = await fetch('/api/photocraft/refs', { method: 'POST' });
        const rj = await rr.json().catch(() => ({}));
        if (!rr.ok) throw new Error(rj.detail || rj.message || ('HTTP ' + rr.status));
        if (rj.base && rj.base.source && rj.base.source.id) src = rj.base.source;
        for (const ref of (rj.refs || [])) {
          if (!ref.source || !ref.source.id) continue;
          const got = await fetch(`/files/sources/${ref.source.id}.png?t=${Date.now()}`);
          if (!got.ok) continue;
          refs.push({ slot: ref.slot, name: ref.name, buffer: await got.arrayBuffer(), mime: 'image/png' });
        }
        if (refs.length) refNote = ' + ' + refs.map(rf => `image ${rf.slot}`).join(', ');
      } catch (e) {
        status(`<span class="meta">AI</span> could not read the reference layers: ${e.message}`, 'warn');
      }
    }

    const img = await fetch(`/files/sources/${src.id}.png?t=${Date.now()}`);
    if (!img.ok) throw new Error('the pulled picture could not be read back');
    const buf = await img.arrayBuffer();
    reply({ buffer: buf, mime: 'image/png', name: `photocraft-${src.id}.png`,
            width: src.width, height: src.height, doc: docName, refs, ignoredRefs },
          [buf, ...refs.map(rf => rf.buffer)]);
    // The result will be layered on top of that picture, so show that in the delivery choice
    // and persist it server-side so a reload agrees with the select.
    el.aimode.value = 'layer';
    try { await fetch('/api/ai/mode', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode: 'layer' }) }); } catch (e) { /* non-fatal */ }
    status(`<span class="meta">AI</span> handed <b>${docName}</b> (${src.width}×${src.height})${refNote} to the engine as image 1${ignoredRefs.length ? ` — ${ignoredRefs.join(', ')} left out (this model takes one image)` : ''}; the render comes back as a new layer above it.`, 'ok');
    state.liveDoc = docName;
    updatePinUi();
  } catch (e) {
    reply({ error: e.message });
    status(`<span class="meta">AI</span> could not read the picture out of PhotoCraft: ${e.message}`, 'bad');
  }
});

// The embedded engine's Post-processing section adds finishing layers to the document open in
// PhotoCraft — Vibrance and Curves, above its active layer. Same request/reply shape as the source
// pull above: the engine asks, this side owns the bridge to PhotoCraft.
window.addEventListener('message', async (ev) => {
  const d = ev.data;
  if (!d || d.type !== 'photocraft-ai-postprocess' || !fromEngine(ev)) return;
  const reply = (payload) => {
    try { ev.source.postMessage({ type: 'photocraft-ai-postprocess', id: d.id, ...payload }, ev.origin); }
    catch (e) { /* the engine window went away */ }
  };
  const kind = (d.kind || '').toLowerCase();
  try {
    const r = await fetch('/api/photocraft/adjustment', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: d.action || 'add', kind, enabled: d.enabled }),
    });
    const res = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(res.detail || res.message || ('HTTP ' + r.status));
    reply(res);
    if (res.message) status(`<span class="meta">POST</span> ${res.message}`, 'ok');
    refreshPc();
  } catch (e) {
    reply({ error: e.message });
    status(`<span class="meta">POST</span> ${e.message}`, 'bad');
    refreshPc();
  }
});

el.tabs.forEach((b) => b.addEventListener('click', () => switchTab(b.dataset.tab)));
el.upscaleseg.forEach((b) => b.addEventListener('click', () => {
  state.scale = b.dataset.scale === 'x4' ? 'x4' : 'x2';
  el.upscaleseg.forEach((x) => x.classList.toggle('active', x === b));
  safeStore.set('cutout-upscale-scale', state.scale)
}));
el.upscalemodel.forEach((b) => b.addEventListener('click', () => {
  state.engine = b.dataset.engine === 'seedvr2' ? 'seedvr2' : 'kandinsky';
  el.upscalemodel.forEach((x) => x.classList.toggle('active', x === b));
  syncUpscaleEngine();
  safeStore.set('cutout-upscale-engine', state.engine)
}));
el.upscalefix.forEach((b) => b.addEventListener('click', () => {
  state.artifactFix = b.dataset.fix !== 'off';
  el.upscalefix.forEach((x) => x.classList.toggle('active', x === b));
  safeStore.set('cutout-upscale-fix', state.artifactFix ? 'on' : 'off')
}));
el.upscaleorig.forEach((b) => b.addEventListener('click', () => {
  state.origcopy = ['also', 'only'].includes(b.dataset.orig) ? b.dataset.orig : 'off';
  el.upscaleorig.forEach((x) => x.classList.toggle('active', x === b));
  safeStore.set('cutout-upscale-orig', state.origcopy)
}));
function syncUpscaleEngine() {
  const seedvr = state.engine === 'seedvr2';
  if (el.upkandinsky) el.upkandinsky.hidden = seedvr;
  if (el.upseedvr) el.upseedvr.hidden = !seedvr;
}
el.upcreativity.addEventListener('input', () => {
  state.creativity = parseInt(el.upcreativity.value, 10) || 0;
  el.ucrv.textContent = String(state.creativity);
  safeStore.set('cutout-upscale-creativity', state.creativity)
});
el.upcolormatch.addEventListener('input', () => {
  state.colormatch = parseFloat(el.upcolormatch.value);
  el.ucmv.textContent = state.colormatch.toFixed(2);
  safeStore.set('cutout-upscale-colormatch', state.colormatch)
});
el.upoverlap.addEventListener('input', () => {
  state.overlap = parseFloat(el.upoverlap.value);
  el.uovv.textContent = state.overlap.toFixed(2);
  safeStore.set('cutout-upscale-overlap', state.overlap)
});
el.upseed.addEventListener('change', () => {
  const n = parseInt(String(el.upseed.value || '').trim(), 10);
  state.seed = Number.isFinite(n) ? n : -1;
  el.upseed.value = state.seed === -1 ? '' : String(state.seed);
  safeStore.set('cutout-upscale-seed', state.seed)
});
if (el.upscalebtn) el.upscalebtn.addEventListener('click', upscaleNow);
el.aimode.addEventListener('change', async () => {
  try {
    const r = await fetch('/api/ai/mode', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode: el.aimode.value }),
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.detail || ('HTTP ' + r.status));
    status('Generated images now go to PhotoCraft as a ' +
           (el.aimode.value === 'layer' ? 'new layer' : 'new document') + '.', 'ok');
  } catch (e) {
    status('Could not save that choice: ' + e.message, 'bad');
    engineStatus();
  }
});


/* ---- dropping an image file on the panel -------------------------------------------
 *
 * A picture dragged from the file manager is uploaded straight into this app: the server stores it
 * as the source (POST /api/upload -> data/sources) and the stage adopts it, the same source state
 * a PhotoCraft pull produces. Drops over the embedded engine are the engine's own job — it uploads
 * the file as Image 1 there.
 */
function droppedImageFile(dt) {
  const files = Array.from((dt && dt.files) || []);
  if (!files.length) return null;
  return files.find(f => /^image\//.test(f.type))
    || files.find(f => /\.(png|jpe?g|webp|gif|bmp|tiff?)$/i.test(f.name)) || null;
}

async function openDroppedImage(file) {
  if (isBusy()) return;
  setBusy(true, 'Uploading…');
  try {
    const fd = new FormData();
    fd.append('file', file, file.name);
    const r = await fetch('/api/upload', { method: 'POST', body: fd });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || ('HTTP ' + r.status));
    // A locally uploaded picture has no PhotoCraft document behind it: drop any old pin so the
    // result is not written back into some other picture's document.
    state.pin = null;
    await adoptSource(data);
    status(`Uploaded <span class="meta">${file.name}</span> — ` +
           `${data.width}×${data.height}. Type what to select, then Execute Cutout.`, 'ok');
  } catch (e) {
    status('Could not upload that image: ' + e.message, 'bad');
  } finally {
    setBusy(false);
  }
}

/* ---- dropping a pose from the Pose Library (:7888) -------------------------------
 *
 * The library's cards carry a `text/uri-list`: the pose first, the source second when the
 * entry is a pair. That is all this needs — the server fetches the URLs (loopback only) and
 * puts the pose in the slot that makes the engine copy it: the document (image 1), with the
 * source as the `image 2` layer.
 */
function poseDropUrls(dt) {
  const raw = dt.getData("text/uri-list") || dt.getData("text/plain") || "";
  return raw.split(/\r?\n/).map(s => s.trim())
            .filter(u => /^http:\/\/(127\.0\.0\.1|localhost):\d+\//.test(u));
}

async function dropPose(ev) {
  const urls = poseDropUrls(ev.dataTransfer);
  if (!urls.length) {
    const raw = ev.dataTransfer?.getData('text/uri-list') || ev.dataTransfer?.getData('text/plain') || '';
    if (raw.trim()) status('Drop a pose card or image link from a local app (http://127.0.0.1:…).', 'warn');
    return;
  }
  ev.preventDefault();
  ev.stopPropagation();
  const [poseUrl, sourceUrl] = urls;
  const mode = sourceUrl ? "pair" : "image1";
  // the library's URL ends with its item id, which makes a useful document name
  const name = decodeURIComponent(poseUrl.replace(/\/+$/, "").split("/").pop() || "pose");
  status(mode === "pair" ? "Taking the pose and its source…" : "Taking the pose…");
  try {
    const r = await fetch("/api/pose/handoff", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pose_url: poseUrl, source_url: sourceUrl || null,
                             name, mode }),
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`);
    status(`Pose opened in PhotoCraft: <span class="meta">${data.doc || "document"}</span>` +
           (data.layer_name ? ` + <span class="meta">${data.layer_name}</span>` : ""), "ok");
  } catch (e) {
    status(String(e.message || e), "bad");
  }
}

document.addEventListener("dragover", ev => {
  const types = [...(ev.dataTransfer?.types || [])];
  if (types.includes("Files")) {
    ev.preventDefault();
    ev.dataTransfer.dropEffect = "copy";
    document.body.classList.add("image-drop");
    // tell the engine to drop its own overlay if the drag just left its frame
    try {
      const w = el.genframe && el.genframe.contentWindow;
      if (w && el.genframe.src) w.postMessage({ type: 'photocraft-ai-panel-drag' }, engineOrigin());
    } catch (e) { /* frame gone */ }
    return;
  }
  if (!types.includes("text/uri-list")) return;
  ev.preventDefault();
  ev.dataTransfer.dropEffect = "copy";
  document.body.classList.add("pose-drop");
});
document.addEventListener("dragleave", ev => {
  // Moving onto the embedded engine's frame is leaving this document (it takes its own drags);
  // Chromium reports the frame as relatedTarget, so treat it as outside.
  const rt = ev.relatedTarget;
  if (rt && rt !== el.genframe && document.documentElement.contains(rt)) return;
  document.body.classList.remove("pose-drop");
  document.body.classList.remove("image-drop");
});
document.addEventListener("dragend", () => {
  document.body.classList.remove("pose-drop");
  document.body.classList.remove("image-drop");
});
document.addEventListener("drop", ev => {
  document.body.classList.remove("pose-drop");
  document.body.classList.remove("image-drop");
  const file = droppedImageFile(ev.dataTransfer);
  if (file) {
    ev.preventDefault();
    // On the Generate tab the picture belongs to the engine (it switches to I2I and uploads it
    // as Image 1); forward it when the drop lands on the panel's own chrome outside the iframe.
    const w = el.genframe && el.genframe.contentWindow;
    if (document.body.dataset.tab === 'generate' && w && el.genframe.src) {
      try { w.postMessage({ type: 'photocraft-ai-image-file', file }, engineOrigin()); return; }
      catch (e) {}
    }
    openDroppedImage(file); return;
  }
  dropPose(ev);
});

initTheme();
initWindowChrome();
initPanels();
updateRefineRows();
setPreview(safeStore.get('cutout-preview') === '1', false);
// Generate is the first tab now, so that is where a fresh profile lands; a remembered choice wins.
if (safeStore.get('cutout-upscale-scale') === 'x4') {
  state.scale = 'x4';
  el.upscaleseg.forEach((b) => b.classList.toggle('active', b.dataset.scale === 'x4'));
}
if (safeStore.get('cutout-upscale-engine') === 'seedvr2') {
  state.engine = 'seedvr2';
  el.upscalemodel.forEach((b) => b.classList.toggle('active', b.dataset.engine === 'seedvr2'));
}
if (safeStore.get('cutout-upscale-fix') === 'off') {
  state.artifactFix = false;
  el.upscalefix.forEach((b) => b.classList.toggle('active', b.dataset.fix === 'off'));
}
{ // Original-size copy, Kandinsky dials and the SeedVR2 seed: remembered like the rest
  const o = safeStore.get('cutout-upscale-orig');
  if (o === 'also' || o === 'only') {
    state.origcopy = o;
    el.upscaleorig.forEach((b) => b.classList.toggle('active', b.dataset.orig === o));
  }
  const cr = parseInt(safeStore.get('cutout-upscale-creativity') ?? '', 10);
  if (Number.isFinite(cr)) {
    state.creativity = Math.max(0, Math.min(8, cr));
    el.upcreativity.value = String(state.creativity);
    el.ucrv.textContent = String(state.creativity);
  }
  const cm = parseFloat(safeStore.get('cutout-upscale-colormatch') ?? '');
  if (Number.isFinite(cm)) {
    state.colormatch = Math.max(0, Math.min(1, cm));
    el.upcolormatch.value = String(state.colormatch);
    el.ucmv.textContent = state.colormatch.toFixed(2);
  }
  const ov = parseFloat(safeStore.get('cutout-upscale-overlap') ?? '');
  if (Number.isFinite(ov)) {
    state.overlap = Math.max(0, Math.min(0.5, ov));
    el.upoverlap.value = String(state.overlap);
    el.uovv.textContent = state.overlap.toFixed(2);
  }
  const sd = parseInt(safeStore.get('cutout-upscale-seed') ?? '', 10);
  if (Number.isFinite(sd)) {
    state.seed = sd;
    el.upseed.value = sd === -1 ? '' : String(sd);
  }
  syncUpscaleEngine();
}
const savedTab = safeStore.get('cutout-tab');
switchTab(['generate', 'cutout', 'upscale'].includes(savedTab) ? savedTab : 'generate', false);
engineStatus();
initState();
autoPull();
// Watch for a document-tab switch in PhotoCraft so the banner and From PhotoCraft update on their own.
setInterval(() => { if (!document.hidden) refreshPc(); }, 3000);
draw();
