// Shared helpers for every Week 10 page: header/navigation, fetch, charts and export.
const $ = id => document.getElementById(id);
const STATION_COLORS = {BARC:'#38bdf8', Darussalam:'#f472b6', DoE:'#a3e635'};
const EXTRA_COLORS = ['#fbbf24','#c084fc','#2dd4bf','#fb7185','#60a5fa','#f97316'];
const MODEL_COLORS = {'Gradient boosting':'#22d3ee', 'Persistence':'#f59e0b', 'Daily repeat':'#a78bfa', 'Measured':'#f8fafc'};
const AQI_COLORS = {'Good':'#22c55e','Moderate':'#eab308','Unhealthy for Sensitive Groups':'#f97316','Unhealthy':'#ef4444','Very Unhealthy':'#a855f7','Hazardous':'#9f1239'};
const charts = {};

const NAV = [
  ['/', 'Dashboard', 'fa-gauge'],
  ['/predict', 'Next-hour & What-if', 'fa-bolt'],
  ['/forecast', '24h / 7-day Forecast', 'fa-chart-line'],
  ['/datasets', 'Datasets', 'fa-database'],
];

function renderHeader(subtitle){
  const here = location.pathname;
  const links = NAV.map(([href, label, icon]) => {
    const active = href === here;
    return `<a href="${href}" class="px-3 py-1.5 rounded-lg border ${active ? 'bg-cyan-950 text-cyan-300 border-cyan-800/60' : 'text-slate-300 border-slate-700 hover:bg-slate-800'}"${active ? ' aria-current="page"' : ''}><i class="fa-solid ${icon} mr-1.5"></i>${label}</a>`;
  }).join('');
  document.body.insertAdjacentHTML('afterbegin', `
  <header class="bg-[#0b1120] border-b border-slate-800/80 sticky top-0 z-50">
    <div class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-3 flex flex-col lg:flex-row justify-between items-center gap-3">
      <a href="/" class="flex items-center gap-3.5">
        <div class="w-10 h-10 rounded-xl bg-gradient-to-tr from-cyan-500 to-blue-600 flex items-center justify-center text-white shadow-lg shadow-cyan-500/20"><i class="fa-solid fa-wind text-xl"></i></div>
        <div>
          <div class="flex items-center gap-2"><span class="text-lg font-bold text-white">Dhaka Air Quality</span><span class="bg-cyan-950 text-cyan-400 text-[10px] font-bold px-2 py-0.5 rounded border border-cyan-800/60">CSE299 • WEEK 10</span></div>
          <p class="text-xs text-slate-400">${subtitle}</p>
        </div>
      </a>
      <nav class="flex flex-wrap justify-center gap-2 text-xs font-semibold">${links}</nav>
    </div>
  </header>`);
  document.body.insertAdjacentHTML('beforeend', `<footer class="bg-[#0b1120] border-t border-slate-800 py-4 mt-6 text-center text-xs text-slate-500">Dhaka Air Quality Prediction System • CSE299 Section 14 • Group 8 • North South University • <a class="hover:text-cyan-400" href="/docs">API docs</a></footer>`);
}

const fmt = (v, d=1) => v === null || v === undefined || Number.isNaN(v) ? '—' : Number(v).toLocaleString(undefined, {maximumFractionDigits:d, minimumFractionDigits:d});
const escapeHtml = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

async function api(url, options){
  const response = await fetch(url, options);
  let data = null;
  try { data = await response.json(); } catch (_) { /* non-JSON error page */ }
  if (!response.ok) {
    const detail = data && data.detail;
    const message = typeof detail === 'string' ? detail
      : detail && detail.message ? detail.message
      : Array.isArray(detail) ? detail.map(d => `${(d.loc || []).slice(-1)[0]}: ${d.msg}`).join('; ')
      : `Request failed (${response.status})`;
    const error = new Error(message); error.detail = detail; throw error;
  }
  return data;
}
const postJSON = (url, body) => api(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});

// Remember the chosen dataset across pages (a per-browser convenience only).
const DATASET_KEY = 'dhaka-air-dataset';
function getActiveDataset(){ try { return localStorage.getItem(DATASET_KEY) || 'cams-bd'; } catch (_) { return 'cams-bd'; } }
function setActiveDataset(id){ try { localStorage.setItem(DATASET_KEY, id); } catch (_) { /* storage blocked */ } }

async function fillDatasetSelect(select){
  const {datasets} = await api('/api/datasets');
  const active = getActiveDataset();
  select.innerHTML = datasets.map(d => `<option value="${escapeHtml(d.id)}">${escapeHtml(d.name)}${d.builtin ? '' : ' (uploaded)'}</option>`).join('');
  select.value = datasets.some(d => d.id === active) ? active : 'cams-bd';
  setActiveDataset(select.value);
  return datasets;
}

function stationColor(name, i){ return STATION_COLORS[name] || EXTRA_COLORS[i % EXTRA_COLORS.length]; }

if (window.Chart) {
  Chart.defaults.color = '#94a3b8'; Chart.defaults.font.family = 'Inter'; Chart.defaults.borderColor = '#1e293b';
  // Dark background so exported PNGs are readable.
  Chart.register({id:'bg', beforeDraw(c){ const x = c.ctx; x.save(); x.globalCompositeOperation = 'destination-over'; x.fillStyle = '#0f172a'; x.fillRect(0, 0, c.width, c.height); x.restore(); }});
}
function draw(id, config){ if (charts[id]) charts[id].destroy(); charts[id] = new Chart($(id), config); return charts[id]; }
function lineOptions(yTitle, xTitle){
  return {responsive:true, maintainAspectRatio:false, interaction:{mode:'index', intersect:false},
    plugins:{legend:{position:'top', labels:{boxWidth:12}}},
    scales:{x:{grid:{display:false}, ticks:{maxTicksLimit:12}, title:{display:!!xTitle, text:xTitle}},
            y:{beginAtZero:true, title:{display:!!yTitle, text:yTitle}}}};
}

function downloadText(text, filename, type='text/csv'){
  const url = URL.createObjectURL(new Blob([text], {type}));
  const a = document.createElement('a'); a.href = url; a.download = filename; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function toCSV(header, rows){
  const cell = v => v === null || v === undefined ? '' : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v);
  return [header, ...rows].map(r => r.map(cell).join(',')).join('\n') + '\n';
}

// Any button with data-png="<chart id>" saves that chart as an image.
document.addEventListener('click', ev => {
  const btn = ev.target.closest('[data-png]'); if (!btn) return;
  const chart = charts[btn.dataset.png]; if (!chart) return;
  const a = document.createElement('a'); a.href = chart.toBase64Image('image/png', 1); a.download = `dhaka_${btn.dataset.png}.png`; a.click();
});

function showMessage(el, text, kind='error'){
  if (!text) { el.classList.add('hidden'); return; }
  const styles = {error:'text-rose-300 bg-rose-950/30 border-rose-900/60', ok:'text-emerald-300 bg-emerald-950/30 border-emerald-900/60', info:'text-cyan-200 bg-cyan-950/30 border-cyan-900/60', warn:'text-amber-200 bg-amber-950/30 border-amber-900/60'};
  el.className = `text-xs border rounded-xl p-3 ${styles[kind] || styles.error}`;
  el.textContent = text;
}
