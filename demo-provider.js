'use strict';
/*
 * Static recorded-data provider for the Interactive Recorded Inspection Demo.
 *
 * The dashboard frontend (app.js) is used unchanged. It talks to a local
 * Python server through /api/* requests. On static hosting, this provider
 * answers those requests in the browser. It replays genuine model outputs that
 * were recorded with the frozen PatchCore 512 FP32 runtime through the
 * unmodified local dashboard worker. No model inference runs in the browser,
 * and no request leaves the page for /api/* paths.
 */
(() => {
  const realFetch = window.fetch.bind(window);
  const base = new URL('.', document.baseURI);
  const dataUrl = path => new URL('data/' + path, base).href;
  const manifest = realFetch(dataUrl('manifest.json'), {cache: 'no-cache'}).then(response => {
    if (!response.ok) throw new Error('Recorded demo data unavailable (HTTP ' + response.status + ')');
    return response.json();
  }).then(data => {
    if (data.schema !== 'edge-ai-inspection/recorded-demo/v1') throw new Error('Unsupported demo data schema');
    return data;
  });

  const SERVER_ID = 'static-recorded-demo';
  const ACTIVE = ['LOADING', 'RUNNING', 'PAUSED', 'STOPPING'];
  const GT_ASSETS = new Set(['ground-truth.png', 'error-map.png']);
  const ASSETS = new Set(['original.png', 'heatmap.png', 'mask.png', 'overlay.png', 'source-rgb.png', ...GT_ASSETS]);
  const state = {
    sid: null, state: 'IDLE', category: null, source: null, fps: 5, single: false, evaluation: false,
    diagnostics: false, rows: [], index: 0, count: 0, latest: null, history: [], frames: new Map(),
    started: null, ended: null, reason: null, timer: null, session: null, warmups: 0,
  };

  const json = (body, status = 200) => new Response(JSON.stringify(body), {
    status, headers: {'Content-Type': 'application/json'},
  });
  const fail = (message, status = 409) => json({error: message}, status);
  const now = () => performance.now() / 1000;
  const newSid = () => Array.from(crypto.getRandomValues(new Uint8Array(16)),
    byte => byte.toString(16).padStart(2, '0')).join('');

  function summary(values) {
    if (!values.length) return {count: 0, median_ms: null, p95_ms: null};
    const sorted = [...values].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    const median = sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
    const index = 0.95 * (sorted.length - 1);
    const lower = Math.floor(index), upper = Math.ceil(index);
    return {count: sorted.length, median_ms: median,
      p95_ms: sorted[lower] + (index - lower) * (sorted[upper] - sorted[lower])};
  }

  function snapshot() {
    const end = state.ended ?? now();
    const duration = state.started === null ? null : Math.max(0, end - state.started);
    const work = state.history.map(r => r.timing.dashboard_work_ms);
    const active = work.reduce((a, b) => a + b, 0);
    const session = state.session;
    return {
      server_id: SERVER_ID, session_id: state.sid, state: state.state, in_flight: false, operation: null,
      can_start: !ACTIVE.includes(state.state), category: state.category, source: state.source,
      requested_fps: state.fps, single: state.single, evaluation: state.evaluation,
      diagnostics: state.diagnostics, frames: state.count, total_frames: state.rows.length,
      error: null, reason: state.reason,
      model_initialization_ms: session ? session.model_initialization_ms : null,
      identity: session ? structuredClone(session.identity) : null,
      first_frame_processing_ms: state.history[0]?.timing.frame_processing_ms ?? null,
      warmup_calls: state.warmups, warmup_target: state.single || !session ? 0 : session.warmup_target,
      rolling_inspection: summary(state.history.map(r => r.timing.frame_processing_ms)),
      processing_fps: active ? 1000 * work.length / active : null,
      observed_replay_fps: !state.single && duration ? state.count / duration : null,
      replay_elapsed_seconds: state.single ? null : duration,
      latest: state.latest ? structuredClone(state.latest) : null,
      history: structuredClone(state.history), cleanup: null,
      limits: {frame_cache: 'all recorded frames', history: 60, paths: 1000, client_lease_seconds: null},
    };
  }

  function emit() {
    const sample = state.rows[state.index];
    const source = state.diagnostics ? sample.record_diagnostics : sample.record;
    const record = structuredClone(source);
    record.session_id = state.sid;
    if (!state.evaluation) {
      record.ground_truth = null;
      record.evaluation = null;
    }
    state.frames.set(state.sid + ':' + record.sequence, sample);
    state.latest = record;
    state.history.push(record);
    if (state.history.length > 60) state.history.shift();
    state.count += 1;
    state.index += 1;
    if (!state.single && state.count > 1) state.warmups = state.session.warmup_calls;
    if (state.index >= state.rows.length) finish(state.single ? 'Recorded inspection displayed.'
      : 'Recorded replay complete.');
  }

  function finish(reason) {
    clearTimeout(state.timer);
    state.timer = null;
    state.state = 'STOPPED';
    state.reason = reason;
    state.ended = now();
  }

  function schedule() {
    clearTimeout(state.timer);
    if (state.state !== 'RUNNING') return;
    state.timer = setTimeout(() => {
      if (state.state !== 'RUNNING') return;
      emit();
      schedule();
    }, 1000 / state.fps);
  }

  function checkFps(value) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0.1 || value > 30) {
      throw Object.assign(new Error('Requested FPS must be finite and within 0.1..30'), {status: 400});
    }
    return value;
  }

  async function control(body, data) {
    const action = body.action;
    if (action === 'start' || action === 'inspect') {
      if (ACTIVE.includes(state.state)) return fail('Stop the current inspection first.');
      const category = data.categories[body.category];
      if (!category || body.source !== 'demo') return fail('Select a validated category and recorded sequence', 400);
      let rows = category.samples;
      if (action === 'inspect') {
        if (!Number.isInteger(body.sample) || body.sample < 0 || body.sample >= rows.length) {
          return fail('Choose an approved sample', 400);
        }
        rows = [rows[body.sample]];
      }
      const fps = action === 'start' ? checkFps(body.fps) : state.fps;
      clearTimeout(state.timer);
      Object.assign(state, {
        sid: newSid(), state: 'RUNNING', category: body.category, source: 'demo', fps,
        single: action === 'inspect', evaluation: Boolean(body.evaluation), diagnostics: Boolean(body.diagnostics),
        rows, index: 0, count: 0, latest: null, history: [], frames: new Map(), started: now(), ended: null,
        reason: null, warmups: 0,
        session: category.sessions[body.diagnostics ? 'diagnostics' : 'default'],
      });
      emit();
      if (state.state === 'RUNNING') schedule();
      return json(snapshot());
    }
    if (!['pause', 'resume', 'step', 'stop', 'rate'].includes(action)) return fail('Unknown control action', 400);
    if (body.session_id !== state.sid || !state.sid) return fail('Stale session; refresh the status.');
    if (action === 'stop') {
      if (ACTIVE.includes(state.state)) finish('User requested stop');
    } else if (state.single) {
      return fail('This control is available during replay');
    } else if (action === 'pause') {
      if (state.state !== 'RUNNING') return fail('Pause requires RUNNING');
      clearTimeout(state.timer);
      state.state = 'PAUSED';
    } else if (action === 'resume') {
      if (state.state !== 'PAUSED') return fail('Resume requires PAUSED');
      state.state = 'RUNNING';
      schedule();
    } else if (action === 'step') {
      if (!['RUNNING', 'PAUSED'].includes(state.state)) return fail('A loaded replay must be ready for a frame');
      clearTimeout(state.timer);
      state.state = 'PAUSED';
      emit();
    } else if (action === 'rate') {
      state.fps = checkFps(body.fps);
      schedule();
    }
    return json(snapshot());
  }

  async function asset(path) {
    const [, , , sid, sequence, name] = path.split('/');
    const sample = state.frames.get(sid + ':' + sequence);
    if (sid !== state.sid || !sample) return fail('Stale image session', 410);
    if (!ASSETS.has(name) || (GT_ASSETS.has(name) && !state.evaluation)) return fail('Unknown frame asset', 404);
    return realFetch(dataUrl('mvtec-ad/' + state.category + '/' + sample.folder + '/' + name));
  }

  async function handle(path, options) {
    const data = await manifest;
    const method = (options.method || 'GET').toUpperCase();
    if (path === '/api/bootstrap') {
      const categories = {};
      for (const [key, info] of Object.entries(data.categories)) {
        categories[key] = {available: true, memory_bank_sha256: info.memory_bank_sha256,
          sources: {demo: info.samples.map(sample => ({name: sample.name}))}};
      }
      return json({token: 'static-demo', server_id: SERVER_ID, categories, project: data.project,
        upload_limit_bytes: 0});
    }
    if (path === '/api/status') return json(snapshot());
    if (path === '/api/control' && method === 'POST') {
      try { return await control(JSON.parse(options.body), data); }
      catch (error) { return fail(error.message, error.status || 400); }
    }
    if (path === '/api/upload') return fail('Image upload requires the local CUDA application.', 405);
    if (path.startsWith('/api/frame/')) return asset(path);
    return fail('Not available in the recorded demo', 404);
  }

  window.fetch = (input, options = {}) => {
    const path = typeof input === 'string' ? input : null;
    if (path && path.startsWith('/api/')) {
      return handle(path, options).catch(error => fail(error.message, 503));
    }
    return realFetch(input, options);
  };
})();
