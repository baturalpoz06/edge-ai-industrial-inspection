'use strict';

const $ = id => document.getElementById(id);
const views = ['original', 'heatmap', 'overlay', 'mask', 'truth', 'native', 'error-map'];
const optionalAssets = {native: 'source-rgb.png', 'error-map': 'error-map.png'};
const labels = {
  IDLE: 'Ready', LOADING: 'Loading model', RUNNING: 'Running', PAUSED: 'Paused',
  STOPPING: 'Stopping', STOPPED: 'Complete', ERROR: 'Error',
};
const browserData = {
  token: null, server: null, categories: {}, uploadLimit: 0, current: null,
  polling: false, busy: false, commandVersion: 0, paintVersion: 0,
  hiddenSession: undefined, painted: null, layers: null, errorKind: null, historyKey: null,
};
const present = value => typeof value === 'number' && Number.isFinite(value);
const number = (value, digits = 2) => present(value) ? value.toFixed(digits) : '—';
const ms = value => present(value) ? number(value) + ' ms' : '—';
const mib = value => number(value / 1048576, 1) + ' MiB';
const grid = value => present(value) ? value + ' × ' + value : '—';
const titleCase = value => value ? value[0].toUpperCase() + value.slice(1) : '—';
const set = (id, value) => { $(id).textContent = value ?? '—'; };

function showError(message, kind = 'transport') {
  browserData.errorKind = message ? kind : null;
  set('error', message);
  $('error').hidden = !message;
}

function serverTiming(value) {
  const fields = {};
  for (const item of (value || '').split(',')) {
    const match = item.trim().match(/^(handler|json);dur=([0-9.]+)$/);
    if (match) fields[match[1]] = Number(match[2]);
  }
  return fields;
}

async function request(path, options = {}) {
  const begin = performance.now();
  const response = await fetch(path, {cache: 'no-store', ...options});
  const text = await response.text();
  let data;
  try { data = JSON.parse(text); }
  catch { throw new Error('Local server returned HTTP ' + response.status); }
  if (!response.ok) throw new Error(data.error || ('HTTP ' + response.status));
  return {data, http: performance.now() - begin, timing: serverTiming(response.headers.get('Server-Timing'))};
}

function checked(id) { return $(id).checked; }
function selectedRows() {
  return browserData.categories[$('category').value]?.sources?.[$('source').value] || [];
}

function populateSamples() {
  const upload = $('source').value === 'upload';
  const entries = selectedRows().map(({name}, index) => {
    const option = document.createElement('option');
    option.value = String(index);
    option.textContent = name.split('/').slice(2).join(' / ');
    return option;
  });
  $('sample').replaceChildren(...entries);
  $('sample-label').hidden = upload;
  $('file-label').hidden = !upload;
  $('evaluation-label').hidden = upload;
  $('fps-label').hidden = upload;
}

function updateControls(s) {
  if (!s) return;
  const idle = s.can_start && !browserData.busy;
  const upload = $('source').value === 'upload';
  const readyReplay = !browserData.busy && !s.single && ['RUNNING', 'PAUSED'].includes(s.state);
  $('start').disabled = !idle || upload || selectedRows().length === 0;
  $('inspect').disabled = !idle || (upload ? !$('file').files.length : selectedRows().length === 0);
  $('pause').disabled = !readyReplay || s.state !== 'RUNNING';
  $('resume').disabled = !readyReplay || s.state !== 'PAUSED';
  $('step').disabled = !readyReplay || s.in_flight;
  $('stop').disabled = browserData.busy || !['LOADING', 'RUNNING', 'PAUSED'].includes(s.state);
  for (const id of ['category', 'source', 'sample', 'file', 'quality-enabled', 'evaluation']) $(id).disabled = !idle;
  $('fps').disabled = !(idle || readyReplay);
}

function quality(info, enabled) {
  const states = {WOULD_REJECT: 'Advisory alert', WOULD_ACCEPT: 'No advisory alert', INVALID: 'Measurement unavailable'};
  set('quality-status', info ? states[info.status] || 'Measurement unavailable' : enabled ? 'Awaiting measurements' : 'Disabled');
  const presentQuality = Boolean(info);
  $('quality-details').hidden = !presentQuality;
  $('quality-measures').hidden = !presentQuality || !info?.measurements;
  set('quality-score', number(info?.score, 3));
  set('quality-threshold', number(info?.threshold, 3));
  set('quality-reasons', info?.reason_codes?.join(', ') || '—');
  const fields = [];
  for (const [name, value] of Object.entries(info?.measurements || {})) {
    const term = document.createElement('dt');
    const desc = document.createElement('dd');
    term.textContent = titleCase(name.replaceAll('_', ' '));
    desc.textContent = number(value, 4);
    fields.push(term, desc);
  }
  $('quality-measures').replaceChildren(...fields);
}

function memory(value, allocated, reserved) {
  return present(value?.[allocated]) && present(value?.[reserved])
    ? mib(value[allocated]) + ' / ' + mib(value[reserved]) : 'Unavailable';
}

function displayEvaluation(evaluation) {
  $('image-evaluation').hidden = !evaluation;
  if (!evaluation) return;
  for (const key of ['iou', 'precision', 'recall', 'dice']) {
    set('eval-' + key, present(evaluation[key]) ? number(evaluation[key], 4) : 'N/A');
  }
  for (const key of ['tp', 'fp', 'fn', 'tn']) set('eval-' + key, evaluation[key].toLocaleString('en-US'));
  for (const key of ['ground_truth', 'predicted']) {
    set('eval-' + key + '_pixels', evaluation[key + '_pixels'].toLocaleString('en-US')
      + ' (' + number(evaluation[key + '_percent']) + '%)');
  }
}

function displayFrame(record, identity, options = {}) {
  const t = record?.timing || {};
  set('decision', record?.decision || 'Awaiting inspection');
  $('decision').className = 'decision ' + (record?.decision?.toLowerCase() || '');
  set('visual-source', record?.image_id || 'Select an image to inspect.');
  set('score', number(record?.score, 6));
  set('image-threshold', number(record?.image_threshold, 6));
  set('pixel-threshold', number(record?.pixel_threshold, 6));
  set('mask-pixels', record ? record.localized_pixels.toLocaleString('en-US') + ' / 65,536' : '—');
  set('mask-area', record ? number(record.area_percent) + '%' : '—');
  set('result-category', record ? titleCase(record.category) : '—');
  const stamp = record ? new Date(record.timestamp_utc) : null;
  set('timestamp', stamp ? stamp.toLocaleString() : '—');
  $('timestamp').title = record?.timestamp_utc || '';
  set('result-backend', record?.backend);
  quality(record?.quality, options.diagnostics);
  set('latest-latency', ms(t.frame_processing_ms));
  set('runtime-call', ms(t.runtime_call_ms));
  const stages = {
    admission: 'admission_ms', decode: 'decode_ms', preprocess: 'preprocessing_ms',
    h2d: 'h2d_cuda_ms', scoring: 'patchcore_scoring_cuda_ms', 'common-map': 'common_map_cuda_ms',
    render: 'render_encode_ms', 'worker-time': 'dashboard_work_ms',
  };
  for (const [id, value] of Object.entries(stages)) set(id, ms(t[value]));
  set('output', present(t.output_transfer_materialization_ms) && present(t.thresholding_validation_ms)
    ? ms(t.output_transfer_materialization_ms + t.thresholding_validation_ms) : '—');
  set('scoring-fps', t.patchcore_scoring_cuda_ms > 0 ? number(1000 / t.patchcore_scoring_cuda_ms) + ' FPS' : '—');
  set('model-name', identity?.model);
  set('device', identity?.gpu_name ? identity.gpu_name + ' (' + identity.device + ')' : identity?.device);
  set('precision', identity?.backbone_precision ? identity.backbone_precision.toUpperCase() : '—');
  set('input-size', grid(identity?.input_size));
  set('grid-size', grid(identity?.map_size));
  const sourceSize = record ? record.source_width + ' × ' + record.source_height : '—';
  set('source-size', sourceSize);
  set('native-resolution', sourceSize + ' · source pixels, no segmentation');
  set('loaded-backend', identity?.backend);
  displayEvaluation(record?.evaluation);
  set('checkpoint', identity?.model_sha256);
  set('bank', identity?.memory_bank_sha256);
  set('memory', memory(record?.memory, 'allocated_bytes', 'reserved_bytes'));
  set('peak-memory', memory(record?.memory, 'peak_allocated_bytes', 'peak_reserved_bytes'));
}

function displayHistory(s) {
  const key = s.session_id + ':' + s.frames;
  if (key === browserData.historyKey) return;
  browserData.historyKey = key;
  const rows = [];
  for (const item of [...s.history].reverse()) {
    const row = document.createElement('tr');
    const cells = [item.sequence, item.image_id, item.decision, number(item.score, 5),
      number(item.area_percent) + '%', ms(item.timing.frame_processing_ms)];
    for (let i = 0; i < cells.length; i++) {
      const cell = document.createElement('td');
      cell.textContent = cells[i];
      if (i === 2) cell.className = 'is-' + item.decision.toLowerCase();
      row.append(cell);
    }
    rows.push(row);
  }
  $('history-rows').replaceChildren(...rows);
  $('history-empty').hidden = rows.length > 0;
}

function displayStatus(s) {
  set('state', labels[s.state] || s.state);
  $('state').dataset.state = s.state;
  set('progress', s.total_frames ? s.frames + ' / ' + s.total_frames + ' processed' : '');
  let info = s.reason || 'Choose a category and an input source.';
  if (s.state === 'LOADING') info = 'Verifying and loading the selected CUDA runtime.';
  if (s.in_flight) info = s.operation === 'warmup' ? 'Warming up the selected runtime.' : 'Inspecting the current image.';
  if (s.state === 'STOPPING') info = 'Waiting for the in-flight frame and model release.';
  if (s.state === 'ERROR') info = 'Inspect the error below and try again.';
  if (s.state === 'STOPPED' && !s.reason) info = 'Inspection finished. Model resources released.';
  set('operation', info);
  set('rolling-median', ms(s.rolling_inspection?.median_ms));
  set('rolling-p95', ms(s.rolling_inspection?.p95_ms));
  set('rolling-count', s.rolling_inspection?.count ? s.rolling_inspection.count + ' inspected frames' : 'Up to 60 inspections');
  set('observed-fps', present(s.observed_replay_fps) ? number(s.observed_replay_fps) + ' FPS' : '—');
  set('worker-fps', present(s.processing_fps) ? number(s.processing_fps) + ' FPS' : '—');
  set('initialization', ms(s.model_initialization_ms) + ' / ' + s.warmup_calls + ' of ' + s.warmup_target);
  displayHistory(s);
  updateControls(s);
  if (s.error) showError(s.error, 'runtime');
  else if (['transport', 'runtime'].includes(browserData.errorKind)) showError('');
}

function applyView() {
  const mode = $('view-mode').value;
  const layers = browserData.layers;
  const pictureGrid = $('image-grid');
  pictureGrid.classList.toggle('solo', mode !== 'all');
  pictureGrid.classList.toggle('evaluation', Boolean(layers?.record.ground_truth));
  for (const figure of pictureGrid.querySelectorAll('figure')) {
    const name = figure.dataset.view;
    figure.hidden = mode === 'all' ? name in optionalAssets || (name === 'truth' && !layers?.record.ground_truth)
      : name !== mode;
  }
  if (layers && mode in optionalAssets) showOptionalAsset(layers, mode);
}

async function showOptionalAsset(layers, mode) {
  if (layers.images[mode] || layers.pending.has(mode)) return;
  const node = $(mode);
  node.nextElementSibling.textContent = 'Loading image';
  layers.pending.add(mode);
  try {
    const asset = await loadAsset(layers.base + optionalAssets[mode]);
    if (browserData.layers !== layers) {
      URL.revokeObjectURL(asset.url);
      return;
    }
    layers.images[mode] = asset;
    node.src = asset.url;
    node.hidden = false;
    node.nextElementSibling.hidden = true;
  } catch (error) {
    if (browserData.layers === layers) node.nextElementSibling.textContent = error.message;
  } finally {
    layers.pending.delete(mode);
  }
}

function drawOpacity() {
  const amount = Number($('opacity').value);
  set('opacity-value', amount + '%');
  if (!browserData.layers) return;
  const {original, overlay} = browserData.layers.images;
  const ctx = $('overlay').getContext('2d');
  ctx.globalAlpha = 1;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(original.image, 0, 0);
  ctx.globalAlpha = amount / 100;
  ctx.drawImage(overlay.image, 0, 0);
  ctx.globalAlpha = 1;
}

function releaseLayers(layers) {
  if (layers) for (const entry of Object.values(layers.images)) URL.revokeObjectURL(entry.url);
}

function clearFrame() {
  browserData.paintVersion++;
  browserData.painted = null;
  releaseLayers(browserData.layers);
  browserData.layers = null;
  for (const key of views) {
    const element = $(key);
    element.hidden = true;
    element.removeAttribute('src');
    element.nextElementSibling.hidden = false;
  }
  $('truth-option').hidden = $('truth-option').disabled = true;
  $('error-map-option').hidden = $('error-map-option').disabled = true;
  $('native-option').disabled = true;
  if (['truth', 'error-map', 'native'].includes($('view-mode').value)) $('view-mode').value = 'all';
  set('paint-latency', '—');
  displayFrame(null, null, {diagnostics: checked('quality-enabled')});
  applyView();
}

async function loadAsset(path) {
  const response = await fetch(path, {cache: 'no-store'});
  if (!response.ok) throw new Error('Frame unavailable (' + response.status + '). Waiting for the newest result.');
  const url = URL.createObjectURL(await response.blob());
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    return {url, image};
  } catch (error) {
    URL.revokeObjectURL(url);
    throw error;
  }
}

async function paint(s, began) {
  const frame = s.latest;
  const key = s.session_id + ':' + frame.sequence;
  if (key === browserData.painted) return;
  const version = ++browserData.paintVersion;
  const base = '/api/frame/' + s.session_id + '/' + frame.sequence + '/';
  const names = views.slice(0, 4);
  if (frame.ground_truth === 'AVAILABLE') names.push('truth');
  const results = await Promise.allSettled(names.map(name => loadAsset(base + (name === 'truth' ? 'ground-truth' : name) + '.png')));
  const images = {};
  for (let i = 0; i < results.length; i++) {
    if (results[i].status === 'fulfilled') images[names[i]] = results[i].value;
  }
  const failed = results.find(item => item.status === 'rejected');
  if (version !== browserData.paintVersion || browserData.current?.session_id !== s.session_id || failed) {
    releaseLayers({images});
    if (version === browserData.paintVersion && failed) throw failed.reason;
    return;
  }

  const old = browserData.layers;
  browserData.layers = {images, record: frame, base, pending: new Set()};
  for (const name of views) {
    const element = $(name);
    if (name !== 'overlay') {
      if (images[name]) element.src = images[name].url;
      else element.removeAttribute('src');
    }
    element.hidden = !images[name];
    element.nextElementSibling.hidden = Boolean(images[name]);
  }
  const evalMode = Boolean(frame.ground_truth);
  $('truth-option').hidden = $('truth-option').disabled = !evalMode;
  $('native-option').disabled = false;
  $('error-map-option').hidden = $('error-map-option').disabled = !frame.evaluation;
  if ((!evalMode && $('view-mode').value === 'truth') || (!frame.evaluation && $('view-mode').value === 'error-map')) {
    $('view-mode').value = 'all';
  }
  set('truth-message', frame.ground_truth === 'UNAVAILABLE' ? 'Annotation unavailable' : 'No defect annotation for this image');
  drawOpacity();
  displayFrame(frame, s.identity, s);
  applyView();
  releaseLayers(old);
  browserData.painted = key;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    if (version === browserData.paintVersion) set('paint-latency', ms(performance.now() - began));
  }));
}

function adopt(s, ownCommand = false) {
  if (browserData.server !== s.server_id) throw new Error('Local server restarted. Refresh to reconnect.');
  const changed = browserData.current?.session_id !== s.session_id;
  browserData.current = s;
  if (changed) {
    browserData.hiddenSession = undefined;
    if (s.session_id && !ownCommand) {
      $('category').value = s.category;
      $('source').value = s.source;
      $('fps').value = s.requested_fps;
      $('quality-enabled').checked = s.diagnostics;
      $('evaluation').checked = s.evaluation;
      populateSamples();
    }
    clearFrame();
  }
  displayStatus(s);
  if (!s.latest && browserData.hiddenSession !== s.session_id) displayFrame(null, s.identity, s);
}

async function poll() {
  if (browserData.polling || browserData.busy || !browserData.token) return;
  browserData.polling = true;
  const version = browserData.commandVersion;
  const begin = performance.now();
  try {
    const response = await request('/api/status');
    if (version !== browserData.commandVersion) return;
    const s = response.data;
    adopt(s);
    set('status-http', ms(response.http));
    set('handler', ms(response.timing.handler));
    set('serialize', ms(response.timing.json));
    if (s.latest && browserData.hiddenSession !== s.session_id) await paint(s, begin);
  } catch (error) {
    if (version === browserData.commandVersion) showError(error.message);
  } finally {
    browserData.polling = false;
  }
}

async function control(action) {
  const s = browserData.current;
  if (!s || browserData.busy) return;
  browserData.busy = true;
  browserData.commandVersion++;
  browserData.paintVersion++;
  updateControls(s);
  showError('');
  try {
    const source = $('source').value;
    const token = {'X-Session-Token': browserData.token};
    let response;
    if (action === 'inspect' && source === 'upload') {
      const file = $('file').files[0];
      if (!file || !file.size || file.size > browserData.uploadLimit) {
        throw new Error('Select a nonempty image file up to 16 MiB.');
      }
      response = await request('/api/upload', {method: 'POST', body: file, headers: {
        ...token, 'Content-Type': 'application/octet-stream', 'X-Category': $('category').value,
        'X-Session-Id': s.session_id || 'none', 'X-Quality-Diagnostics': checked('quality-enabled') ? '1' : '0',
      }});
    } else {
      const data = {action, session_id: s.session_id};
      if (['start', 'inspect'].includes(action)) {
        Object.assign(data, {category: $('category').value, source,
          evaluation: checked('evaluation'), diagnostics: checked('quality-enabled')});
      }
      if (action === 'inspect') data.sample = Number($('sample').value);
      if (['start', 'rate'].includes(action)) data.fps = Number($('fps').value);
      response = await request('/api/control', {method: 'POST',
        headers: {...token, 'Content-Type': 'application/json'}, body: JSON.stringify(data)});
    }
    adopt(response.data, true);
  } catch (error) {
    showError(error.message, 'control');
  } finally {
    browserData.busy = false;
    updateControls(browserData.current);
    await poll();
  }
}

function inputChanged(repopulate = false) {
  if (repopulate) populateSamples();
  browserData.hiddenSession = browserData.current?.session_id;
  clearFrame();
  showError('');
  updateControls(browserData.current);
}

function showProject(project, categories) {
  if (!project) return;
  const bench = project.historical_benchmark;
  set('historical-scope', Object.keys(categories).map(titleCase).join(', ') + ' · '
    + project.historical_images + ' evaluation images · ' + project.calibration_normals + ' reserved calibration normals');
  set('historical-device', bench.device + ' · ' + project.backend);
  for (const [key, value] of Object.entries(project.metrics)) set('hist-' + key.replaceAll('_', '-'), number(value, 8));
  set('hist-median', ms(bench.median_ms));
  set('hist-p95', ms(bench.p95_ms));
  set('hist-allocated', mib(bench.peak_allocated_bytes));
  set('hist-reserved', mib(bench.peak_reserved_bytes));
}

for (const action of ['inspect', 'start', 'pause', 'resume', 'step', 'stop']) {
  $(action).addEventListener('click', () => control(action));
}
$('category').addEventListener('change', () => inputChanged(true));
$('source').addEventListener('change', () => inputChanged(true));
$('sample').addEventListener('change', () => inputChanged());
$('file').addEventListener('change', () => inputChanged());
$('evaluation').addEventListener('change', () => inputChanged());
$('quality-enabled').addEventListener('change', () => inputChanged());
$('fps').addEventListener('change', () => {
  if (['RUNNING', 'PAUSED'].includes(browserData.current?.state) && !browserData.current.single) control('rate');
});
$('opacity').addEventListener('input', drawOpacity);
$('view-mode').addEventListener('change', applyView);

async function bootstrap() {
  try {
    const {data} = await request('/api/bootstrap');
    browserData.token = data.token;
    browserData.server = data.server_id;
    browserData.categories = data.categories;
    browserData.uploadLimit = data.upload_limit_bytes;
    for (const [key, info] of Object.entries(data.categories)) {
      const option = document.createElement('option');
      option.value = key;
      option.textContent = titleCase(key);
      option.disabled = !info.available;
      $('category').append(option);
    }
    populateSamples();
    showProject(data.project, data.categories);
    await poll();
    setInterval(poll, 250);
  } catch (error) {
    showError('Cannot connect to the local backend. ' + error.message);
  }
}
bootstrap();
