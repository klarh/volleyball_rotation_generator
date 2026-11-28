'use strict';

// ---------------------------------------------------------------------------
// Static configuration
// ---------------------------------------------------------------------------

// Ratings are stored as the same 0..1 values the optimizers always took; the
// UI just presents them as five discrete levels.
// Mode for a bare link. The root address used to be the 4-2 page, so it stays
// 4-2; the old 6-2 address (advanced/) redirects here with mode=62.
const DEFAULT_MODE = '42';

const LEVEL_VALUES = [0, 0.25, 0.5, 0.75, 1];
const levelOf = (v) => Math.max(0, Math.min(4, Math.round(Number(v) * 4)));

const AFFINITY_WORDS = ['Never', 'If needed', 'OK', 'Good', 'Best'];
const FIELDS = {
  setter: { label: 'Setting', cls: 'setter', words: AFFINITY_WORDS },
  middle: { label: 'Middle', cls: 'middle', words: AFFINITY_WORDS },
  hitting: { label: 'Hitting', cls: 'hitting', words: AFFINITY_WORDS },
  pin: {
    label: 'Hits from',
    cls: 'pin',
    diverging: true,
    ends: ['Left', 'Right'],
    words: [
      'Left only',
      'Prefer left',
      'Either side',
      'Prefer right',
      'Right only',
    ],
  },
  back_set: {
    label: 'Back-row setter',
    cls: 'backset',
    words: ['No', 'Reluctant', 'OK', 'Fine', 'Happy'],
  },
};
// Order of values in the URL (matches the 6-2 project's query format)
const FIELD_ORDER = ['setter', 'middle', 'hitting', 'pin', 'back_set'];

const SETTINGS = {
  population: { label: 'Population', min: 8, max: 2048, step: 1 },
  iterations: { label: 'Iterations', min: 64, max: 16384, step: 1 },
  rows: { label: 'Result rows', min: 1, max: 128, step: 1 },
  swap_cost: { label: 'Swap cost', min: 0, max: 10, step: 0.01 },
  flex_power: { label: 'Flex power', min: 0, max: 1, step: 0.01 },
  off_right: { label: 'Off on right', min: 0, max: 20, step: 1 },
  back_bonus: { label: 'Back row bonus', min: 0, max: 1, step: 0.01 },
};

const MODES = {
  42: {
    name: '4-2',
    fields: ['setter', 'middle', 'hitting'],
    hint: 'Two setters; whoever is in the front row sets. Only the front row is optimized; back-row trios switch as they would in the front row.',
    settings: ['population', 'iterations', 'rows', 'swap_cost'],
    defaults: { population: 64, iterations: 1024, rows: 8, swap_cost: 0.01 },
    minPlayers: 3,
  },
  62: {
    name: '6-2 / 5-1',
    fields: ['setter', 'middle', 'hitting', 'pin', 'back_set'],
    hint: 'Each rotation picks a front-row setter or a back-row setter (the front-row setter then hits opposite). All six court positions are assigned.',
    settings: [
      'population',
      'iterations',
      'rows',
      'swap_cost',
      'flex_power',
      'off_right',
      'back_bonus',
    ],
    defaults: {
      population: 512,
      iterations: 4096,
      rows: 8,
      swap_cost: 0.01,
      flex_power: 0.5,
      off_right: 0,
      back_bonus: 0.1,
    },
    minPlayers: 6,
  },
};

// Roles as produced by the optimizers. `home` is the slot index (see
// SLOT_XY) where that role plays after switching.
const ROLES = {
  s: { label: 'S', name: 'Setter', cls: 'setter', home: 0 },
  p: { label: 'P', name: 'Opposite', cls: 'pin', home: 0 },
  m: { label: 'M', name: 'Middle', cls: 'middle', home: 1 },
  o: { label: 'O', name: 'Outside', cls: 'hitting', home: 2 },
  l: { label: 'L', name: 'Left back', cls: 'hitting', home: 3 },
  d: { label: 'D', name: 'Deep middle back', cls: 'middle', home: 4 },
  r: { label: 'R', name: 'Right back', cls: 'pin', home: 5 },
  S: { label: 'B', name: 'Setter (back row)', cls: 'setter', home: 5 },
};
// 4-2 back row: a trio plays outside - middle - setter in 5 - 6 - 1, mirroring
// the left - middle - right spots it holds in the front row.
const BACK_HOME_42 = { o: 3, m: 4, s: 5 };
const SUMMARY_ORDER = { 42: 'smo', 62: 'smopSldr' };

// Court geometry (SVG user units). Slot index i within a rotation follows the
// optimizers: 0..2 = front row right->left (positions 2, 3, 4), 3..5 = back
// row left->right (positions 5, 6, 1).
const COURT = { x: 60, y: 22, w: 280, h: 280 };
const SLOT_XY = [
  [272, 78], // position 2, right front
  [200, 78], // position 3, middle front
  [128, 78], // position 4, left front
  [118, 200], // position 5, left back
  [200, 255], // position 6, middle back
  [282, 200], // position 1, right back
];
const SLOT_NUMBERS = [2, 3, 4, 5, 6, 1];
const TOKEN_R = 19;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const $ = (sel) => document.querySelector(sel);

function h(tag, attrs = {}, children = []) {
  const el = document.createElement(tag);
  setAttrs(el, attrs);
  appendChildren(el, children);
  return el;
}

const SVGNS = 'http://www.w3.org/2000/svg';
function sv(tag, attrs = {}, children = []) {
  const el = document.createElementNS(SVGNS, tag);
  setAttrs(el, attrs);
  appendChildren(el, children);
  return el;
}

function setAttrs(el, attrs) {
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'class') el.setAttribute('class', v);
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'value') el.value = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
}

function appendChildren(el, children) {
  for (const c of [].concat(children)) {
    if (c == null || c === false) continue;
    el.append(c instanceof Node ? c : String(c));
  }
}

const fmt = (v) => Number(Number(v).toFixed(3)).toString();
const clip = (s, n) => (s.length > n ? s.slice(0, n - 1) + '…' : s);
const displayName = (name, i) => name.trim() || `Player ${i + 1}`;

function debounce(fn, ms) {
  let t = null;
  return (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
}

let toastTimer = null;
function toast(content, ms = 4000) {
  const el = $('#toast');
  el.replaceChildren(...[].concat(content));
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.hidden = true), ms);
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

const state = {
  mode: '62',
  players: [],
  settings: {
    42: { ...MODES[42].defaults },
    62: { ...MODES[62].defaults },
  },
  ready: false,
  busy: false,
  calc: null, // last calculation: { mode, players, out, selected, step, switched }
  progress: null, // running or last optimization, for the progress bar
  stale: false,
};

function newPlayer(name, values = {}) {
  return {
    name,
    setter: 1,
    middle: 1,
    hitting: 1,
    pin: 0.5,
    back_set: 1,
    ...values,
  };
}

function examplePlayers() {
  const pick = (lo, hi) =>
    LEVEL_VALUES[lo + Math.floor(Math.random() * (hi - lo + 1))];
  return Array.from({ length: 7 }, (_, i) =>
    newPlayer(`Player ${String.fromCharCode(65 + i)}`, {
      setter: pick(0, 4),
      middle: pick(0, 4),
      hitting: pick(1, 4),
      pin: pick(0, 4),
      back_set: pick(2, 4),
    }),
  );
}

// ---------------------------------------------------------------------------
// URL persistence (reads links from both older versions too)
// ---------------------------------------------------------------------------

function loadFromUrl() {
  const q = new URLSearchParams(location.search);
  const isV2 = q.get('v') === '2';
  let mode = q.get('mode');
  if (!MODES[mode]) {
    // Legacy links: only the 6-2 page saved these settings. (The old 6-2
    // page's address, advanced/, redirects here with mode=62 added.)
    const legacy62 = ['flex_power', 'off_right'].some((k) => q.has(k));
    mode = legacy62 ? '62' : DEFAULT_MODE;
  }
  state.mode = mode;

  for (const key of Object.keys(SETTINGS)) {
    const v = Number(q.get(key));
    if (q.has(key) && Number.isFinite(v)) state.settings[mode][key] = v;
  }

  const raw = q.get('players');
  if (raw) {
    const stride = isV2 || mode === '62' ? 6 : 4;
    const parts = raw.split(',');
    const nVals = stride - 1;
    for (let i = 0; i + stride <= parts.length; i += stride) {
      const vals = parts.slice(i + 1, i + stride).map((x) => {
        const v = parseFloat(x);
        return Number.isFinite(v) ? v : 1.0;
      });
      const values = {};
      FIELD_ORDER.slice(0, nVals).forEach((f, j) => (values[f] = vals[j]));
      state.players.push(newPlayer(parts[i], values));
    }
  }
  if (!state.players.length) state.players = examplePlayers();
}

function saveToUrl() {
  const enc = (s) => encodeURIComponent(s.replace(/,/g, ' '));
  const parts = [];
  for (const p of state.players) {
    parts.push(enc(p.name), ...FIELD_ORDER.map((f) => fmt(p[f])));
  }
  const q = [`v=2`, `mode=${state.mode}`];
  for (const k of MODES[state.mode].settings)
    q.push(`${k}=${fmt(state.settings[state.mode][k])}`);
  q.push(`players=${parts.join(',')}`);
  history.replaceState(null, '', `${location.pathname}?${q.join('&')}`);
}
const saveSoon = debounce(saveToUrl, 400);

function changed() {
  saveSoon();
  if (state.calc && !state.stale) {
    state.stale = true;
    $('#stale_hint').hidden = false;
  }
  updateCalcButton();
}

// ---------------------------------------------------------------------------
// Inputs: mode, players, settings
// ---------------------------------------------------------------------------

function renderMode() {
  for (const btn of document.querySelectorAll('.mode_btn')) {
    const on = btn.dataset.mode === state.mode;
    btn.classList.toggle('on', on);
    btn.setAttribute('aria-checked', on);
  }
  $('#mode_hint').textContent = MODES[state.mode].hint;
  document.body.dataset.mode = state.mode;
}

function setMode(mode) {
  if (mode === state.mode) return;
  state.mode = mode;
  renderMode();
  renderPlayers();
  renderSettings();
  changed();
}

function renderPlayers() {
  const list = $('#player_list');
  list.replaceChildren(...state.players.map((p, i) => playerCard(p, i)));
}

function playerCard(p, i) {
  const name = h('input', {
    class: 'player_name',
    value: p.name,
    placeholder: `Player ${i + 1}`,
    'aria-label': `Name of player ${i + 1}`,
    spellcheck: 'false',
  });
  name.addEventListener('input', () => {
    p.name = name.value;
    changed();
  });

  // "Hits from" doesn't matter for someone who never hits
  const updateMuted = () =>
    fields
      .querySelector('.f_pin')
      ?.classList.toggle('muted', Number(p.hitting) === 0);
  const fields = h(
    'div',
    { class: 'card_fields' },
    MODES[state.mode].fields.map((f) => levelControl(p, f, updateMuted)),
  );
  updateMuted();

  return h('div', { class: 'player_card' }, [
    h('div', { class: 'card_head' }, [
      h(
        'span',
        { class: 'order_badge', title: 'Position in your list' },
        i + 1,
      ),
      name,
      i === 0
        ? h(
            'span',
            {
              class: 'first_tag',
              title:
                'Results are listed starting from this player, who serves first',
            },
            'serves first',
          )
        : null,
      h(
        'button',
        {
          type: 'button',
          class: 'remove_btn',
          title: `Remove ${displayName(p.name, i)}`,
          'aria-label': `Remove ${displayName(p.name, i)}`,
          onclick: () => removePlayer(i),
        },
        '×',
      ),
    ]),
    fields,
  ]);
}

// Ratings are sliders over 0..1. A click (or tap) snaps to one of the five
// levels; dragging sets any value in steps of DRAG_STEP. For the rating
// fields 0 is the special "Never" and is only reachable with its button, so
// dragging stops at DRAG_STEP. "Hits from" is a plain left..right slider.
const DRAG_STEP = 0.05;
const snapStep = (v) => Math.round(v / DRAG_STEP) * DRAG_STEP;

// Word for a value: the nearest level, except that any positive rating is
// never called "Never".
function levelWord(meta, v) {
  let lvl = levelOf(v);
  if (!meta.diverging && v > 0) lvl = Math.max(1, lvl);
  return meta.words[lvl];
}

function levelControl(p, field, onChange) {
  const meta = FIELDS[field];
  const lo = meta.diverging ? 0 : DRAG_STEP;
  const value = h('span', { class: 'field_value' });

  let never = null;
  let bars = [];
  let knob = null;
  const track = h('div', {
    class: 'track',
    role: 'slider',
    tabindex: 0,
    'aria-label': meta.label,
    'aria-valuemin': 0,
    'aria-valuemax': 1,
  });
  if (meta.diverging) {
    track.append(
      h('span', { class: 'rail' }),
      ...LEVEL_VALUES.map((v) =>
        h('span', { class: 'tick', style: `left: ${v * 100}%` }),
      ),
      (knob = h('span', { class: 'knob' })),
    );
  } else {
    bars = [1, 2, 3, 4].map((k) => h('i', { class: `bar bar${k}` }));
    track.append(...bars);
    never = h(
      'button',
      {
        type: 'button',
        class: 'never',
        title: meta.words[0],
        'aria-label': meta.words[0],
        onclick: () => set(0),
      },
      '✕',
    );
  }

  function update() {
    const v = Number(p[field]);
    const exact = LEVEL_VALUES.includes(v);
    const word = levelWord(meta, v);
    const pct = exact ? null : `${Math.round(v * 100)}%`;
    value.replaceChildren(
      h('span', { class: 'word' }, word),
      ...(pct ? [h('span', { class: 'pct' }, pct)] : []),
    );
    value.title = pct ? `${word}, ${pct}` : word;
    track.setAttribute('aria-valuenow', fmt(v));
    track.setAttribute('aria-valuetext', pct ? `${word}, ${pct}` : word);
    if (knob) knob.style.left = `${v * 100}%`;
    else {
      bars.forEach((b, k) =>
        b.style.setProperty(
          '--fill',
          Math.max(0, Math.min(1, v * 4 - k)).toFixed(3),
        ),
      );
      never.classList.toggle('on', v === 0);
      never.setAttribute('aria-pressed', v === 0);
      track.classList.toggle('zero', v === 0);
    }
  }

  function set(v) {
    v = Number(Math.max(0, Math.min(1, v)).toFixed(3));
    if (v === Number(p[field])) return;
    p[field] = v;
    update();
    onChange();
    changed();
  }

  // Fraction of the way across the track, 0..1.
  const frac = (e) => {
    const r = track.getBoundingClientRect();
    return Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
  };
  // Click: the level under the pointer (bar k covers (k-1)/4..k/4; for the
  // diverging slider, the nearest tick).
  const snapLevel = (f) =>
    meta.diverging ? Math.round(f * 4) / 4 : Math.max(1, Math.ceil(f * 4)) / 4;
  const dragValue = (f) => Math.max(lo, snapStep(f));

  let drag = null;
  track.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    drag = { id: e.pointerId, x: e.clientX, moved: false };
    track.setPointerCapture(e.pointerId);
    track.classList.add('dragging');
  });
  track.addEventListener('pointermove', (e) => {
    if (!drag || e.pointerId !== drag.id) return;
    if (!drag.moved && Math.abs(e.clientX - drag.x) < 4) return;
    drag.moved = true;
    set(dragValue(frac(e)));
  });
  const end = (e, commit) => {
    if (!drag || e.pointerId !== drag.id) return;
    if (commit && !drag.moved) set(snapLevel(frac(e)));
    drag = null;
    track.classList.remove('dragging');
  };
  track.addEventListener('pointerup', (e) => end(e, true));
  track.addEventListener('pointercancel', (e) => end(e, false));

  track.addEventListener('keydown', (e) => {
    const v = Number(p[field]);
    const keys = {
      ArrowLeft: v - DRAG_STEP,
      ArrowDown: v - DRAG_STEP,
      ArrowRight: v + DRAG_STEP,
      ArrowUp: v + DRAG_STEP,
      PageDown: Math.ceil(v * 4 - 1.001) / 4,
      PageUp: Math.floor(v * 4 + 1.001) / 4,
      Home: lo,
      End: 1,
    };
    if (!(e.key in keys)) return;
    e.preventDefault();
    e.stopPropagation(); // keep the rotation viewer's arrow keys out of it
    set(Math.max(lo, snapStep(keys[e.key])));
  });

  const el = h(
    'div',
    {
      class: `field f_${meta.cls}` + (meta.diverging ? ' diverging' : ''),
    },
    [
      h('div', { class: 'field_label' }, [h('span', {}, meta.label), value]),
      h('div', { class: 'levels' }, [
        meta.diverging ? h('span', { class: 'end' }, meta.ends[0]) : never,
        track,
        meta.diverging ? h('span', { class: 'end' }, meta.ends[1]) : null,
      ]),
    ],
  );
  update();
  return el;
}

function addPlayer() {
  state.players.push(newPlayer(`Player ${state.players.length + 1}`));
  renderPlayers();
  changed();
  const inputs = document.querySelectorAll('.player_name');
  const last = inputs[inputs.length - 1];
  last.focus();
  last.select();
}

function removePlayer(i) {
  const [removed] = state.players.splice(i, 1);
  renderPlayers();
  changed();
  toast(
    [
      `Removed ${displayName(removed.name, i)}. `,
      h(
        'button',
        {
          type: 'button',
          class: 'link_btn',
          onclick: () => {
            state.players.splice(i, 0, removed);
            renderPlayers();
            changed();
            $('#toast').hidden = true;
          },
        },
        'Undo',
      ),
    ],
    6000,
  );
}

function renderSettings() {
  const box = $('#settings_fields');
  const values = state.settings[state.mode];
  box.replaceChildren(
    ...MODES[state.mode].settings.map((key) => {
      const meta = SETTINGS[key];
      const input = h('input', {
        type: 'number',
        id: `setting_${key}`,
        min: meta.min,
        max: meta.max,
        step: meta.step,
        value: values[key],
      });
      input.addEventListener('change', () => {
        const v = Number(input.value);
        if (input.value !== '' && Number.isFinite(v)) values[key] = v;
        else input.value = values[key];
        changed();
      });
      return h('label', { class: 'setting', for: `setting_${key}` }, [
        h('span', {}, meta.label),
        input,
      ]);
    }),
    h(
      'button',
      {
        type: 'button',
        class: 'link_btn',
        onclick: () => {
          state.settings[state.mode] = { ...MODES[state.mode].defaults };
          renderSettings();
          changed();
        },
      },
      'Reset to defaults',
    ),
  );
}

// ---------------------------------------------------------------------------
// Calculation
// ---------------------------------------------------------------------------

function validationProblem() {
  const cfg = MODES[state.mode];
  if (state.players.length < cfg.minPlayers)
    return `${cfg.name} needs at least ${cfg.minPlayers} players.`;
  const stuck = state.players
    .map((p, i) =>
      ['setter', 'middle', 'hitting'].every((f) => Number(p[f]) <= 0)
        ? displayName(p.name, i)
        : null,
    )
    .filter(Boolean);
  if (stuck.length)
    return `${stuck.join(', ')} ${stuck.length > 1 ? 'are' : 'is'} rated "Never" at every position.`;
  return null;
}

function updateCalcButton() {
  const btn = $('#calculate_button');
  const msg = $('#calc_message');
  const problem = validationProblem();
  btn.disabled = !state.ready || state.busy || !!problem;
  btn.textContent = !state.ready
    ? 'Loading optimizer…'
    : state.busy
      ? state.progress && state.progress.vals.length
        ? `Calculating… ${Math.floor((100 * state.progress.vals.length) / state.progress.total)}%`
        : 'Calculating…'
      : 'Find rotations';
  msg.hidden = !problem;
  msg.textContent = problem || '';
}

function calculate() {
  if (validationProblem() || !state.ready || state.busy) return;
  state.busy = true;
  updateCalcButton();
  const mode = state.mode;
  const players = state.players.map((p, i) => ({
    name: displayName(p.name, i),
    setter: Number(p.setter),
    middle: Number(p.middle),
    hitting: Number(p.hitting),
    pin: Number(p.pin),
    back_set: Number(p.back_set),
  }));
  const settings = { ...state.settings[mode] };
  const request = JSON.stringify({ mode, players, settings });

  const done = (out) => {
    const prev = state.calc;
    state.calc = {
      mode,
      players,
      settings,
      out,
      selected: 0,
      step: 0,
      switched: prev ? prev.switched : false,
    };
    state.stale = false;
    state.busy = false;
    renderResults();
    updateCalcButton();
  };
  const fail = (err) => {
    console.error(err);
    const msg = $('#calc_message');
    msg.hidden = false;
    msg.textContent = `Something went wrong while calculating: ${err.message || err}`;
    state.busy = false;
    state.progress = null;
    $('#opt_progress').hidden = true;
    updateCalcButton();
  };

  if (typeof window.rotationOptimizerStart === 'function') {
    runStepwise(request, done, fail);
    return;
  }
  // Let the browser paint the "Calculating" state before Python blocks.
  setTimeout(() => {
    try {
      done(JSON.parse(window.rotationOptimizerRun(request)));
    } catch (err) {
      fail(err);
    }
  }, 40);
}

// ---------------------------------------------------------------------------
// Optimization progress bar
// ---------------------------------------------------------------------------

// The optimizer runs on the page's thread, so it runs in chunks of about
// CHUNK_MS, with a repaint in between. Each step reports the best score so
// far as one number (higher is better).
const CHUNK_MS = 25;
const reducedMotion = () =>
  window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

function runStepwise(request, done, fail) {
  let total;
  try {
    total = JSON.parse(window.rotationOptimizerStart(request)).total;
  } catch (err) {
    fail(err);
    return;
  }
  const prog = {
    total,
    vals: [],
    firstScores: null,
    scores: null,
    t0: performance.now(),
    elapsed: null,
    shown: 0, // steps drawn so far; eases toward vals.length
    scale: 0, // improvement the full bar height stands for; eases too
  };
  state.progress = prog;
  $('#opt_progress').hidden = false;
  $('#calc_message').hidden = true;

  let chunk = 4;
  const tick = () => {
    try {
      const t = performance.now();
      const o = JSON.parse(window.rotationOptimizerAdvance(chunk));
      const dt = performance.now() - t;
      chunk = Math.max(
        1,
        Math.min(20000, Math.round((chunk * CHUNK_MS) / Math.max(dt, 1))),
      );
      prog.vals.push(...o.values);
      prog.scores = o.scores;
      prog.firstScores ??= o.scores;
      updateCalcButton();
      if (o.done) {
        prog.elapsed = performance.now() - prog.t0;
        done(JSON.parse(window.rotationOptimizerFinish()));
      } else requestAnimationFrame(tick);
    } catch (err) {
      fail(err);
    }
  };
  requestAnimationFrame(tick);
  requestAnimationFrame(() => drawProgressBar(prog));
}

// Cubehelix (D. A. Green 2011): lightness runs from black to white along
// lam in 0..1 while the hue turns `rot` times around the colour wheel, with
// `amp` (0 = greys) setting how colourful it is.
function cubehelix(lam, amp, start = 0.5, rot = -1.5, gamma = 1) {
  const l = lam ** gamma;
  const a = (amp * l * (1 - l)) / 2;
  const phi = 2 * Math.PI * (start / 3 + 1 + rot * lam);
  const c = Math.cos(phi),
    s = Math.sin(phi);
  const ch = (v) => Math.round(255 * Math.max(0, Math.min(1, v)));
  return `rgb(${ch(l + a * (-0.14861 * c + 1.78277 * s))},${ch(
    l + a * (-0.29227 * c - 0.90649 * s),
  )},${ch(l + a * 1.97294 * c)})`;
}

// Format a number with enough decimals to show a change of size `delta`.
function fmtFor(v, delta) {
  const d =
    Math.abs(delta) > 0 ? Math.ceil(-Math.log10(Math.abs(delta))) + 1 : 3;
  return v.toFixed(Math.max(2, Math.min(6, d)));
}

// One column per device pixel, drawn in whole device pixels (columns at
// fractional positions overlap and leave stripes); each covers a run of
// steps.
//   width:  iterations (the bar fills up as the search runs)
//   height: improvement so far, as a share of the improvement so far (the
//           scale eases up as better orderings turn up, so early gains
//           shrink once later ones dwarf them), above a fixed floor
//   colour: cubehelix along the bar, so lightness and hue track iterations;
//           the colourfulness is recent improvement (each column's own,
//           plus a trail that halves every 1/24 of the bar) on a log scale
//           relative to the total: grey for none, vivid for big jumps
function drawProgressBar(prog) {
  const canvas = $('#opt_canvas');
  // a newer run has its own loop
  if (!prog || prog !== state.progress || !canvas) return;
  const box = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const W = Math.max(1, Math.round(box.width * dpr)),
    H = Math.max(1, Math.round(box.height * dpr));
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, W, H);

  const { total, vals } = prog;
  const n = vals.length;
  const instant = reducedMotion();
  // ease the drawn progress toward the computed progress, at least
  // total/40 steps a frame so a quick run still sweeps across
  const gap = n - prog.shown;
  prog.shown = instant
    ? n
    : Math.min(n, prog.shown + Math.max(gap * 0.2, total / 40));
  const v0 = n ? vals[0] : 0;
  const gain = n ? vals[n - 1] - v0 : 0;
  prog.scale =
    instant || prog.scale <= 0 ? gain : prog.scale + (gain - prog.scale) * 0.15;

  const FLOOR = 0.22; // share of the height every drawn column gets
  const lastCol = Math.floor((prog.shown / total) * W);
  const at = (step) => vals[Math.min(n - 1, Math.max(0, step))];
  const decay = 0.5 ** (24 / W);
  let recent = 0;
  for (let x = 0; x < lastCol; x++) {
    const a = Math.floor((x * total) / W),
      b = Math.max(a + 1, Math.floor(((x + 1) * total) / W));
    const from = x === 0 ? v0 : at(a - 1);
    const to = at(b - 1);
    recent = recent * decay + (to - from);
    const frac = prog.scale > 0 ? Math.min(1, (to - v0) / prog.scale) : 0;
    const h = Math.round(H * (FLOOR + (1 - FLOOR) * frac));
    // about 1/300 of the total improvement or less is grey
    const vivid =
      recent > 0 && gain > 0
        ? Math.max(0, Math.min(1, 1 + Math.log10(recent / gain) / 2.5))
        : 0;
    ctx.fillStyle = cubehelix(0.3 + (0.55 * x) / W, 2 * vivid);
    ctx.fillRect(x, H - h, 1, h);
  }
  // leading edge while it runs
  if (prog.elapsed == null && lastCol < W) {
    ctx.fillStyle = 'rgba(43, 38, 34, 0.55)';
    ctx.fillRect(lastCol, 0, Math.max(1, Math.round(1.5 * dpr)), H);
  }

  // labels
  const step = Math.min(total, Math.round(prog.shown));
  const left = $('#opt_left'),
    right = $('#opt_right');
  const settled =
    prog.elapsed != null &&
    prog.shown >= n &&
    Math.abs(prog.scale - gain) <= 1e-9 + gain * 1e-3;
  const iters = (k) => Math.max(0, k - 1).toLocaleString();
  left.textContent =
    prog.elapsed != null && settled
      ? `${iters(total)} iterations in ${(prog.elapsed / 1000).toFixed(1)} s`
      : `Iteration ${iters(step)} of ${iters(total)}`;
  if (prog.scores) {
    const first = prog.firstScores;
    const deltas = prog.scores.map((v, i) => v - first[i]);
    right.replaceChildren(
      'best ',
      h('b', {}, prog.scores.map((v, i) => fmtFor(v, deltas[i])).join(', ')),
      ...(deltas.some((d) => d > 0)
        ? [
            h(
              'span',
              { class: 'gain' },
              ` (+${deltas
                .filter((d) => d > 0)
                .map((d) => fmtFor(d, d))
                .join(', +')})`,
            ),
          ]
        : []),
    );
  }

  if (!settled) requestAnimationFrame(() => drawProgressBar(prog));
}

// ---------------------------------------------------------------------------
// Results list
// ---------------------------------------------------------------------------

function roleSummary(counts, mode) {
  return h(
    'span',
    { class: 'role_summary' },
    counts.map(([role, n]) =>
      h(
        'span',
        {
          class: `rl r_${ROLES[role].cls}`,
          title: `${ROLES[role].name}: ${n} rotation${n > 1 ? 's' : ''}`,
        },
        [ROLES[role].label, n > 1 ? h('sup', {}, n) : null],
      ),
    ),
  );
}

function scoreText(calc, res) {
  const fmtScores = (sc) => sc.map((v) => v.toFixed(3)).join(', ');
  if (!res.edited) return 'score ' + fmtScores(res.scores);
  if (!res.rescored) return 'edited, not rescored';
  return `score ${fmtScores(res.scores)} · edited (was ${fmtScores(res.original.scores)})`;
}

function renderResults() {
  $('#results_panel').hidden = false;
  $('#stale_hint').hidden = true;
  state.calc.pick = null;
  renderResultList();
  renderProgress();
  buildViewer();
  document
    .querySelector('.result_card.selected')
    ?.scrollIntoView({ block: 'nearest' });
}

function renderResultList() {
  const calc = state.calc;
  const list = $('#result_list');
  list.replaceChildren(
    h(
      'p',
      { class: 'hint' },
      calc.out.results.length > 1
        ? 'Best orderings, in serving order. Pick one to view it on the court.'
        : 'Best ordering, in serving order.',
    ),
    ...calc.out.results.map((res, idx) =>
      h(
        'button',
        {
          type: 'button',
          class:
            'result_card' +
            (idx === calc.selected ? ' selected' : '') +
            (res.edited ? ' edited' : ''),
          'aria-pressed': idx === calc.selected,
          onclick: () => {
            calc.selected = idx;
            renderResults();
          },
        },
        [
          h('div', { class: 'rc_head' }, [
            h('span', { class: 'rank' }, `#${idx + 1}`),
            h(
              'span',
              {
                class: 'score',
                title:
                  calc.mode === '42'
                    ? 'Scores (higher is better, compared in order)'
                    : 'Score (higher is better)',
              },
              scoreText(calc, res),
            ),
          ]),
          h(
            'ol',
            { class: 'rc_order' },
            res.order.map((pi, k) =>
              h('li', {}, [
                h('span', { class: 'nm' }, calc.players[pi].name),
                roleSummary(res.summary[k], calc.mode),
              ]),
            ),
          ),
        ],
      ),
    ),
  );
}

function renderProgress() {
  const calc = state.calc;
  const box = $('#progress_box');
  const vals = calc.out.progress;
  const lo = vals ? Math.min(...vals) : 0;
  const hi = vals ? Math.max(...vals) : 0;
  // Hidden when there's nothing to show (4-2 records no progress, and a
  // completely flat series isn't worth plotting).
  box.hidden = !vals || vals.length < 2 || hi - lo < 1e-9;
  if (box.hidden) return;
  // Log-scaled x axis, like the original 6-2 plot
  const W = 300,
    H = 60;
  const xmax = Math.log1p(W);
  const pts = vals.map((v, i) => {
    const x = (Math.log1p((W * i) / (vals.length - 1)) / xmax) * W;
    const y = H - 4 - ((v - lo) / Math.max(1e-9, hi - lo)) * (H - 8);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  box.querySelector('polyline').setAttribute('points', pts.join(' '));
}

// ---------------------------------------------------------------------------
// Court viewer
// ---------------------------------------------------------------------------

// Everything about one rotation of the selected result. `step` 0 is the
// rotation where the first player in the ordering serves.
function rotationView(calc, step) {
  const out = calc.out;
  const res = out.results[calc.selected];
  const N = out.n;
  const order = res.order;
  // Offset so that step 0 has order[0] at position 1 (slot 5). Slot 5 is
  // order[r + 5 + nskip]; in 4-2 everyone rotates off on the left.
  const nskip = calc.mode === '62' ? out.nskip : N - 6;
  const r0 = ((-(5 + nskip) % N) + N) % N;
  const r = (step + r0) % N;
  const at = (k) => order[(((r + k) % N) + N) % N];
  const court = []; // { slot, player, role }
  const bench = { left: [], right: [] };
  let score = null;
  let origScore = null;

  if (calc.mode === '62') {
    const rot = res.rotations[r];
    rot.slots.forEach((pos, slot) =>
      court.push({
        slot,
        player: order[pos],
        role: rot.roles[slot],
        edit: { ri: r, idx: slot },
      }),
    );
    score = res.edited && !res.rescored ? null : rot.score;
    if (score != null && res.original)
      origScore = res.original.rotations[r].score;
    for (let j = 0; j < nskip; j++) bench.left.push(at(3 + j));
    for (let j = 6 + nskip; j < N; j++) bench.right.push(at(j));
  } else {
    const roles = res.rotations[r];
    for (let t = 0; t < 3; t++)
      court.push({
        slot: t,
        player: at(t),
        role: roles[t],
        edit: { ri: r, idx: t },
      });
    // The optimizer only scores the front row. A full back row (positions
    // 5, 6, 1 = at(-3), at(-2), at(-1)) is the same trio that was in the
    // front row three rotations earlier, so reuse those roles for display.
    // Players rotate off on the left.
    const nBack = Math.min(3, N - 3);
    const rb = (r - 3 + N) % N;
    const backRoles = nBack === 3 ? res.rotations[rb] : null;
    for (let j = 0; j < nBack; j++) {
      const role = backRoles ? backRoles[2 - j] : null;
      court.push({
        slot: 5 - j,
        player: at(-1 - j),
        role,
        home: role ? BACK_HOME_42[role] : undefined,
        edit: role ? { ri: rb, idx: 2 - j } : null,
      });
    }
    for (let k = 3; k <= N - 1 - nBack; k++) bench.left.push(at(k));
  }
  const server = court.find((c) => c.slot === 5);
  return {
    court,
    bench,
    score,
    origScore,
    server: server ? server.player : null,
  };
}

function benchXY(side, k, count) {
  const x = side === 'left' ? 24 : 376;
  const gap = Math.min(52, 230 / Math.max(1, count));
  return [x, 70 + gap * k];
}

function buildViewer() {
  const calc = state.calc;
  const N = calc.out.n;
  const viewer = $('#viewer');

  const svg = sv(
    'svg',
    { class: 'court', viewBox: '0 0 400 330', role: 'img' },
    [
      sv('defs', {}, [
        sv(
          'marker',
          {
            id: 'arrowhead',
            viewBox: '0 0 10 10',
            refX: 7,
            refY: 5,
            markerWidth: 5,
            markerHeight: 5,
            orient: 'auto-start-reverse',
          },
          [sv('path', { d: 'M0,0 L10,5 L0,10 z', class: 'arrowhead' })],
        ),
      ]),
      sv('rect', {
        class: 'floor',
        x: COURT.x,
        y: COURT.y,
        width: COURT.w,
        height: COURT.h,
      }),
      sv('line', {
        class: 'attack_line',
        x1: COURT.x,
        x2: COURT.x + COURT.w,
        y1: COURT.y + COURT.h / 3,
        y2: COURT.y + COURT.h / 3,
      }),
      sv('line', {
        class: 'net',
        x1: COURT.x - 12,
        x2: COURT.x + COURT.w + 12,
        y1: COURT.y,
        y2: COURT.y,
      }),
      sv('text', { class: 'net_label', x: 200, y: 14 }, 'NET'),
      ...SLOT_XY.map(([x, y], i) =>
        sv('text', { class: 'slot_number', x, y: y + 12 }, SLOT_NUMBERS[i]),
      ),
      sv('text', { class: 'bench_label left', x: 24, y: 44 }, 'off'),
      sv('text', { class: 'bench_label right', x: 376, y: 44 }, 'off'),
      sv('g', { class: 'ghosts' }),
      sv('g', { class: 'arrows' }),
      sv('g', { class: 'tokens' }),
    ],
  );

  const tokens = calc.players.map((p, pi) => {
    const g = sv(
      'g',
      {
        class: 'token',
        tabindex: 0,
        role: 'button',
        onclick: () => pickToken(pi),
        onkeydown: (e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            pickToken(pi);
          }
        },
      },
      [
        sv('title', {}, p.name),
        sv('circle', { class: 'disc', r: TOKEN_R }),
        sv('text', { class: 'letter', y: 6 }, ''),
        sv('text', { class: 'name', y: TOKEN_R + 13 }, clip(p.name, 11)),
        sv(
          'text',
          { class: 'serve_badge', x: TOKEN_R - 2, y: -TOKEN_R + 6 },
          '\u{1F3D0}',
        ),
      ],
    );
    svg.querySelector('.tokens').append(g);
    return g;
  });

  const prev = h(
    'button',
    {
      type: 'button',
      class: 'nav_btn',
      'aria-label': 'Previous rotation',
      onclick: () => step(-1),
    },
    '◀',
  );
  const next = h(
    'button',
    {
      type: 'button',
      class: 'nav_btn',
      'aria-label': 'Next rotation',
      onclick: () => step(1),
    },
    '▶',
  );
  const title = h('div', { class: 'rot_title', 'aria-live': 'polite' });

  const toggle = h(
    'div',
    { class: 'view_toggle', role: 'radiogroup', 'aria-label': 'Court view' },
    [
      h(
        'button',
        {
          type: 'button',
          role: 'radio',
          'data-sw': '0',
          onclick: () => setSwitched(false),
        },
        'Rotation spots',
      ),
      h(
        'button',
        {
          type: 'button',
          role: 'radio',
          'data-sw': '1',
          onclick: () => setSwitched(true),
        },
        'After switching',
      ),
    ],
  );

  const strip = h(
    'div',
    { class: 'rot_strip' },
    Array.from({ length: N }, (_, k) =>
      h('button', {
        type: 'button',
        'data-k': k,
        onclick: () => goTo(k),
        title: `Rotation ${k + 1}`,
      }),
    ),
  );

  const editLine = h('p', { class: 'edit_line hint', 'aria-live': 'polite' });
  const resetBtn = h(
    'button',
    { type: 'button', class: 'secondary small', onclick: resetEdits },
    'Undo all edits',
  );

  const benchLine = h('p', { class: 'bench_line hint' });
  const legend = h('div', { class: 'legend' });

  viewer.replaceChildren(
    h('div', { class: 'viewer_head' }, [prev, title, next]),
    toggle,
    svg,
    h('div', { class: 'edit_bar' }, [editLine, resetBtn]),
    benchLine,
    h('div', { class: 'strip_label hint' }, 'Rotations (by server)'),
    strip,
    legend,
  );

  calc.view = {
    svg,
    tokens,
    title,
    toggle,
    strip,
    benchLine,
    legend,
    editLine,
    resetBtn,
  };
  if (calc.step >= N) calc.step = 0;
  placeTokens(true);
}

function placeTokens(instant = false) {
  const calc = state.calc;
  const {
    svg,
    tokens,
    title,
    toggle,
    strip,
    benchLine,
    legend,
    editLine,
    resetBtn,
  } = calc.view;
  const N = calc.out.n;
  const v = rotationView(calc, calc.step);
  const sw = calc.switched;

  svg.classList.toggle('instant', instant);
  svg.classList.toggle('switched', sw);

  const ghosts = svg.querySelector('.ghosts');
  const arrows = svg.querySelector('.arrows');
  ghosts.replaceChildren();
  arrows.replaceChildren();

  const onCourt = new Set();
  const rolesSeen = new Set();
  for (const c of v.court) {
    onCourt.add(c.player);
    const role = c.role ? ROLES[c.role] : null;
    if (c.role) rolesSeen.add(c.role);
    const base = SLOT_XY[c.slot];
    const play = role ? SLOT_XY[c.home ?? role.home] : base;
    const moves = play !== base;
    const [x, y] = sw ? play : base;

    const g = tokens[c.player];
    g.setAttribute(
      'class',
      `token ${role ? 'r_' + role.cls : 'unassigned'}${c.player === v.server ? ' serving' : ''}${c.player === calc.pick ? ' picked' : ''}`,
    );
    g.style.transform = `translate(${x}px, ${y}px)`;
    g.querySelector('.letter').textContent = role ? role.label : '';
    g.querySelector('title').textContent =
      `${calc.players[c.player].name}${role ? ': ' + role.name : ''}`;

    if (moves) {
      const [gx, gy] = sw ? base : play;
      ghosts.append(
        sv('circle', {
          class: `ghost r_${role.cls}`,
          cx: gx,
          cy: gy,
          r: TOKEN_R,
        }),
      );
      arrows.append(arrowPath(base, play, role.cls));
    }
  }

  for (const side of ['left', 'right']) {
    const list = v.bench[side];
    svg.querySelector(`.bench_label.${side}`).style.display = list.length
      ? ''
      : 'none';
    list.forEach((pi, k) => {
      const [x, y] = benchXY(side, k, list.length);
      const g = tokens[pi];
      g.setAttribute(
        'class',
        `token bench${pi === calc.pick ? ' picked' : ''}`,
      );
      g.style.transform = `translate(${x}px, ${y}px) scale(0.78)`;
      g.querySelector('.letter').textContent = '';
      g.querySelector('title').textContent =
        `${calc.players[pi].name}: off the court`;
    });
  }

  // header
  const server = v.server != null ? calc.players[v.server].name : null;
  title.replaceChildren(
    h('div', { class: 'rot_num' }, `Rotation ${calc.step + 1} of ${N}`),
    h('div', { class: 'rot_sub' }, [
      server ? `${server} serving` : '',
      v.score != null
        ? h(
            'span',
            {
              class: 'rot_score',
              title: 'Score for this rotation (higher is better)',
            },
            ` · score ${v.score.toFixed(2)}` +
              (v.origScore != null &&
              v.origScore.toFixed(2) !== v.score.toFixed(2)
                ? ` (was ${v.origScore.toFixed(2)})`
                : ''),
          )
        : null,
    ]),
  );
  for (const b of toggle.querySelectorAll('button')) {
    const on = (b.dataset.sw === '1') === sw;
    b.classList.toggle('on', on);
    b.setAttribute('aria-checked', on);
  }
  const res = calc.out.results[calc.selected];
  for (const b of strip.querySelectorAll('button')) {
    const s = rotationView(calc, Number(b.dataset.k)).server;
    b.replaceChildren(
      h('b', {}, Number(b.dataset.k) + 1),
      s != null ? clip(calc.players[s].name, 10) : '',
    );
  }
  editLine.replaceChildren(
    ...(calc.pick == null
      ? [
          'Tap two players to swap them: in the same row they trade roles for this rotation; otherwise they trade places in the order.',
        ]
      : [
          'Swap ',
          h('b', {}, calc.players[calc.pick].name),
          ' with… (tap them again to cancel)',
        ]),
  );
  resetBtn.hidden = !res.edited;
  for (const b of strip.querySelectorAll('button')) {
    const on = Number(b.dataset.k) === calc.step;
    b.classList.toggle('on', on);
    if (on && !instant)
      b.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }

  const benchText = [];
  const names = (list) => list.map((pi) => calc.players[pi].name).join(', ');
  if (v.bench.left.length)
    benchText.push(
      `Off on the left: ${names(v.bench.left)} (${calc.players[v.bench.left[0]].name} comes in next at left front)`,
    );
  if (v.bench.right.length)
    benchText.push(
      `Off on the right: ${names(v.bench.right)} (${calc.players[v.bench.right[0]].name} comes in next to serve)`,
    );
  benchLine.replaceChildren(
    ...benchText.flatMap((t, i) => (i ? [h('br'), t] : [t])),
  );
  benchLine.hidden = !benchText.length;

  const legendRoles = Object.keys(ROLES).filter((k) => rolesSeen.has(k));
  legend.replaceChildren(
    ...legendRoles.map((k) =>
      h('span', { class: `lg r_${ROLES[k].cls}` }, [
        h('b', {}, ROLES[k].label),
        ROLES[k].name,
      ]),
    ),
    ...(v.court.some((c) => !c.role)
      ? [
          h('span', { class: 'lg unassigned' }, [
            h('b', {}, ' '),
            'Unassigned back row (too few players)',
          ]),
        ]
      : []),
  );

  svg.setAttribute(
    'aria-label',
    `Court view, rotation ${calc.step + 1}` +
      (server ? `, ${server} serving` : ''),
  );
  if (instant)
    requestAnimationFrame(() =>
      requestAnimationFrame(() => svg.classList.remove('instant')),
    );
}

function arrowPath([x0, y0], [x2, y2], cls) {
  // Gently curved so that two players trading places get separate arrows.
  const dx = x2 - x0,
    dy = y2 - y0;
  const len = Math.hypot(dx, dy);
  const bend = 0.22 * len;
  const cx = (x0 + x2) / 2 + (-dy / len) * bend;
  const cy = (y0 + y2) / 2 + (dx / len) * bend;
  const trim = ([px, py], d) => {
    const ux = cx - px,
      uy = cy - py;
    const ul = Math.hypot(ux, uy);
    return [px + (ux / ul) * d, py + (uy / ul) * d];
  };
  const [sx, sy] = trim([x0, y0], TOKEN_R + 3);
  const [ex, ey] = trim([x2, y2], TOKEN_R + 6);
  return sv('path', {
    class: `arrow r_${cls}`,
    d: `M${sx.toFixed(1)},${sy.toFixed(1)} Q${cx.toFixed(1)},${cy.toFixed(1)} ${ex.toFixed(1)},${ey.toFixed(1)}`,
    'marker-end': 'url(#arrowhead)',
  });
}

function step(delta) {
  const calc = state.calc;
  if (!calc) return;
  const N = calc.out.n;
  calc.step = (calc.step + delta + N) % N;
  calc.pick = null;
  placeTokens();
}

function goTo(k) {
  state.calc.step = k;
  state.calc.pick = null;
  placeTokens();
}

// ---------------------------------------------------------------------------
// Ad-hoc edits of the selected result
// ---------------------------------------------------------------------------

// Tap one player, then another. Two players in the same row on court trade
// roles in this rotation only (in 4-2 a back-row trio's roles are those of
// its front-row rotation, so that rotation changes too). Any other pair trade
// places in the serving order: each takes over the other's spot and roles in
// every rotation.
function pickToken(pi) {
  const calc = state.calc;
  if (calc.pick == null) {
    calc.pick = pi;
    placeTokens();
    return;
  }
  const a = calc.pick;
  calc.pick = null;
  if (a !== pi) {
    const res = calc.out.results[calc.selected];
    if (!res.original) res.original = structuredClone(res);
    const v = rotationView(calc, calc.step);
    const ca = v.court.find((c) => c.player === a);
    const cb = v.court.find((c) => c.player === pi);
    const row = (c) => Math.floor(c.slot / 3);
    if (ca && cb && ca.edit && cb.edit && row(ca) === row(cb)) {
      const roles = (e) =>
        calc.mode === '62' ? res.rotations[e.ri].roles : res.rotations[e.ri];
      const ra = roles(ca.edit),
        rb = roles(cb.edit);
      [ra[ca.edit.idx], rb[cb.edit.idx]] = [rb[cb.edit.idx], ra[ca.edit.idx]];
      res.summary = recomputeSummary(calc, res);
    } else {
      const ia = res.order.indexOf(a),
        ib = res.order.indexOf(pi);
      [res.order[ia], res.order[ib]] = [res.order[ib], res.order[ia]];
    }
    res.edited = true;
    rescore(calc, res);
    renderResultList();
  }
  placeTokens();
}

// Score an edited result with the optimizer's own scoring, using the
// players and settings of the calculation it came from.
function rescore(calc, res) {
  res.rescored = false;
  if (typeof window.rotationOptimizerScore !== 'function') return;
  try {
    const out = JSON.parse(
      window.rotationOptimizerScore(
        JSON.stringify({
          mode: calc.mode,
          players: calc.players,
          settings: calc.settings,
          order: res.order,
          rotations:
            calc.mode === '62'
              ? res.rotations.map((rot) => rot.roles)
              : res.rotations,
        }),
      ),
    );
    res.scores = out.scores;
    if (out.rotation_scores)
      out.rotation_scores.forEach((v, r) => (res.rotations[r].score = v));
    res.rescored = true;
  } catch (err) {
    console.error(err);
  }
}

function resetEdits() {
  const calc = state.calc;
  const res = calc.out.results[calc.selected];
  if (!res.original) return;
  calc.out.results[calc.selected] = res.original;
  calc.pick = null;
  renderResultList();
  placeTokens();
}

// Per-ordering-spot role counts, as the bridge reports them (4-2 counts the
// front row only).
function recomputeSummary(calc, res) {
  const N = calc.out.n;
  const counts = Array.from({ length: N }, () => ({}));
  res.rotations.forEach((rot, r) => {
    if (calc.mode === '62')
      rot.slots.forEach((k, slot) => {
        const c = counts[k];
        c[rot.roles[slot]] = (c[rot.roles[slot]] || 0) + 1;
      });
    else
      rot.forEach((role, t) => {
        const c = counts[(r + t) % N];
        c[role] = (c[role] || 0) + 1;
      });
  });
  return counts.map((c) =>
    [...SUMMARY_ORDER[calc.mode]].filter((k) => c[k]).map((k) => [k, c[k]]),
  );
}

function setSwitched(sw) {
  state.calc.switched = sw;
  placeTokens();
}

// ---------------------------------------------------------------------------
// Wiring
// ---------------------------------------------------------------------------

function copyLink() {
  saveToUrl();
  const url = location.href;
  const done = () => toast('Link copied. It opens this exact setup.');
  if (navigator.clipboard && window.isSecureContext) {
    navigator.clipboard
      .writeText(url)
      .then(done, () => prompt('Copy this link:', url));
  } else {
    prompt('Copy this link:', url);
  }
}

function onReady() {
  if (state.ready) return;
  state.ready = true;
  updateCalcButton();
  warmOfflineCache();
}

// ---------------------------------------------------------------------------
// Offline support (see sw.js)
// ---------------------------------------------------------------------------

// Only the deployed build registers the service worker: `make stage` stamps
// the asset URLs (app.js?v=...) and fills in sw.js. In the source tree a
// worker would just get in the way of editing.
const DEPLOYED = !!document.querySelector('script[src*="app.js?v="]');

function registerServiceWorker() {
  if (!DEPLOYED || !('serviceWorker' in navigator)) return;
  navigator.serviceWorker
    .register('sw.js', { scope: './' })
    .catch((err) => console.warn('Offline support unavailable:', err));
}

// Once the optimizer has loaded, hand the worker the list of everything the
// page fetched from other origins (PyScript, Pyodide, numpy). On a first
// visit those loads happened before the worker was in control, so this is
// what makes the next visit work offline.
function warmOfflineCache() {
  if (!DEPLOYED || !('serviceWorker' in navigator)) return;
  const urls = performance
    .getEntriesByType('resource')
    .map((e) => e.name)
    .filter(
      (u) => u.startsWith('https:') && new URL(u).origin !== location.origin,
    );
  navigator.serviceWorker.ready
    .then((reg) => reg.active?.postMessage({ type: 'warm', urls }))
    .catch(() => {});
}

function init() {
  registerServiceWorker();
  loadFromUrl();
  renderMode();
  renderPlayers();
  renderSettings();
  updateCalcButton();
  saveToUrl();

  for (const btn of document.querySelectorAll('.mode_btn'))
    btn.addEventListener('click', () => setMode(btn.dataset.mode));
  $('#add_player_button').addEventListener('click', addPlayer);
  $('#calculate_button').addEventListener('click', calculate);
  $('#copy_link_button').addEventListener('click', copyLink);
  $('#help_button').addEventListener('click', () =>
    $('#help_dialog').showModal(),
  );
  $('#help_dialog').addEventListener('click', (e) => {
    if (e.target === e.currentTarget) e.currentTarget.close();
  });

  document.addEventListener('keydown', (e) => {
    if (!state.calc || e.target.closest('input, textarea, select, dialog'))
      return;
    if (e.key === 'Escape' && state.calc.pick != null) {
      state.calc.pick = null;
      placeTokens();
    } else if (e.key === 'ArrowLeft') step(-1);
    else if (e.key === 'ArrowRight') step(1);
    else if (e.key === ' ' && e.target === document.body) {
      e.preventDefault();
      setSwitched(!state.calc.switched);
    }
  });

  window.addEventListener(
    'resize',
    debounce(() => drawProgressBar(state.progress), 100),
  );
  window.addEventListener('optimizer-ready', onReady);
  if (typeof window.rotationOptimizerRun === 'function') onReady();
}

init();
