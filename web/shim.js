// Minimal stand-in for the dashboard runtime: serves the embedded data, runs calculations and redraws on change.
window.dash = (() => {
  const DATA = window.__DATA__;
  const calcs = {}, draws = new Map(), dataFns = [];
  const params = Object.assign({}, window.__PARAMS__);
  let ready = false;
  const colors = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647'];
  function data(id) {
    if (calcs[id]) {
      const c = calcs[id];
      try { return { status: 'ok', data: c.fn(...c.inputs.map((i) => data(i).data)) }; }
      catch (e) { console.error('calc', id, e); return { status: 'error', data: null }; }
    }
    if (DATA[id]) return { status: 'ok', data: DATA[id], columns: Object.keys(DATA[id][0] || {}) };
    return { status: 'missing', data: [] };
  }
  function runDraw(name) {
    const fn = draws.get(name); if (!fn) return;
    document.querySelectorAll(`[data-draw="${name}"]`).forEach((el) => { try { fn(el); } catch (e) { console.error('draw', name, e); } });
  }
  function runAll() { dataFns.forEach((f) => { try { f(); } catch (e) { console.error(e); } }); for (const n of draws.keys()) runDraw(n); }
  let t = null;
  const later = () => { clearTimeout(t); t = setTimeout(runAll, 120); };
  return {
    data, colors,
    calc: (id, o) => { calcs[id] = o; },
    loader: () => {},
    draw: (name, fn) => {
      if (!fn) return runDraw(name);
      if (typeof fn === 'object') { const o = fn; const made = new WeakMap(); fn = (el) => { if (!made.has(el)) made.set(el, o.mount ? o.mount(el) : null); if (o.update) o.update(el, made.get(el)); }; }
      draws.set(name, fn); if (ready) runDraw(name);
    },
    onData: (fn) => { dataFns.push(fn); if (ready) fn(); },
    params: () => ({ ...params }),
    setParams: (p) => { for (const [k, v] of Object.entries(p)) { if (v === null) delete params[k]; else params[k] = v; } runAll(); },
    resetParams: () => { Object.keys(params).forEach((k) => delete params[k]); Object.assign(params, window.__PARAMS__); runAll(); },
    setLink: () => {}, refresh: () => {},
    _start: () => {
      ready = true; runAll();
      let w = document.getElementById('dash-root').clientWidth;
      new ResizeObserver(() => { const nw = document.getElementById('dash-root').clientWidth; if (nw !== w) { w = nw; later(); } }).observe(document.getElementById('dash-root'));
    },
  };
})();
