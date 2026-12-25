'use strict';
{
const $ = s => document.querySelector(s), main = $('#main'), tip = $('#tip');
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const pct = (x, n = 0) => (100 * x).toFixed(n) + '%';
const sign = x => (x > 0 ? '+' : '') + x.toFixed(1);
const ET = 'America/New_York';
const etToday = () => new Intl.DateTimeFormat('en-CA', {timeZone: ET}).format(new Date());
const etTime = utc => new Intl.DateTimeFormat('en-US', {timeZone: ET, hour: 'numeric', minute: '2-digit'}).format(new Date(utc));
const dayName = d => '周' + '日一二三四五六'[new Date(d + 'T12:00:00Z').getUTCDay()];
const md = d => `${+d.slice(5, 7)}月${+d.slice(8)}日`;
let D, day, luck = false, seed = 1, cluster = null, team = null;

/* ---------- 概率 ---------- */
const pdf = z => Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI);
function cdf(z) {                                   // Abramowitz & Stegun 26.2.17，误差 < 1e-7
  const t = 1 / (1 + .2316419 * Math.abs(z));
  const q = pdf(z) * t * (.31938153 + t * (-.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  return z > 0 ? 1 - q : q;
}
/* 看好的一方赢的话，通常赢几分（和 src/predict.py 的 typical_margin 一样） */
const typical = m => { const s = D.sigma, z = m / s; return m >= 0 ? m + s * pdf(z) / cdf(z) : m - s * pdf(z) / cdf(-z); };
function rng(a) {                                   // mulberry32：同一个种子，结果总是一样
  return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
/* 爆冷模式：按模型的胜率随机抽一场（和 src/api.py 的 random_game 一样） */
function roll(g, u) {
  const normal = (mu, sd) => mu + sd * Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
  let m = 0; while (!m) m = Math.round(normal(g.m, D.sigma));
  let t = Math.round(normal(g.t, D.totalSd)); if ((t + m) % 2) t += u() < .5 ? 1 : -1;
  return {pts: [(t - m) / 2, (t + m) / 2], upset: (m > 0) !== (g.p >= .5)};
}

/* ---------- 比赛卡片 ---------- */
const row = (g, pts) => {
  const homeUp = pts[1] === pts[0] ? g.p >= .5 : pts[1] > pts[0], n = (x, up) => up ? Math.round(x) : `<i>${Math.round(x)}</i>`;
  const t = a => `<div class="team"><b>${D.teams[a].zh}</b><span>${a}${g.actual ? '' : ' ' + D.teams[a].rec}</span></div>`;
  return `<div class="row">${t(g.away)}<div class="score">${n(pts[0], !homeUp)}<i> : </i>${n(pts[1], homeUp)}</div>${t(g.home)}</div>`;
};
const bar = p => `<div class="bar"><span style="flex-grow:${1 - p}">${pct(1 - p)}</span><span style="flex-grow:${p}">${pct(p)}</span></div>`;
function when(g) {
  if (g.actual) return '已结束';
  return new Date() < new Date(g.utc) ? etTime(g.utc) : '已开打，比分待更新';
}
function tags(g) {
  const t = [g.away, g.home].filter((_, i) => g.b2b[i]).map(a => D.teams[a].zh + '背靠背');
  if (g.neutral) t.push('中立场');
  return t.join(' · ');
}
/* 卡片上的伤病：只列场均 15 分钟以上的，按上场时间排，每类最多 3 个 */
function hurt(g) {
  const last = n => n.replace(/ (Jr\.?|Sr\.?|I{2,3}|IV)$/, '').split(' ').slice(1).join(' ') || n;
  return [g.away, g.home].map((a, i) => {
    const L = g.inj[i].filter(p => p[3] >= 15), part = (label, test) => {
      const x = L.filter(p => test.includes(p[1]));
      return x.length ? `<em class="${label === '缺阵' ? 'out' : 'gtd'}">${label}</em> ${x.slice(0, 3).map(p => esc(last(p[0]))).join('、')}${x.length > 3 ? ` 等 ${x.length} 人` : ''}` : '';
    };
    const t = [part('缺阵', ['缺阵', '大概率缺阵']), part('成疑', ['出战成疑'])].filter(Boolean).join('　');
    return t && `<b>${D.teams[a].zh}</b> ${t}`;
  }).filter(Boolean);
}
function card(g, sim) {
  const foot = [];
  if (g.actual) {
    const ok = (g.actual[1] > g.actual[0]) === (g.p >= .5);
    foot.push(`实际 <b>${g.actual[0]} : ${g.actual[1]}</b> <span class="${ok ? 'ok">猜对' : 'ng">猜错'}</span>`);
  }
  if (sim) foot.push(`模型预测 ${g.pts.map(Math.round).join(' : ')}`);
  foot.push(...hurt(g));
  const tag = g.detail ? `a href="#/game/${g.id}"` : 'div';
  return `<${tag} class="game${sim && sim.upset ? ' hot' : ''}"><div class="meta"><b>${when(g)}</b><span>${sim && sim.upset ? '<em>爆冷</em>' : tags(g)}</span></div>
    ${row(g, sim ? sim.pts : g.pts)}${bar(g.p)}${foot.length ? `<p class="foot">${foot.join('<br>')}</p>` : ''}</${tag.split(' ')[0]}>`;
}

/* ---------- 首页 ---------- */
function home() {
  const today = etToday();
  if (!D.days.some(d => d.date === day)) day = (D.days.find(d => d.date >= today) || D.days.at(-1)).date;
  const {games} = D.days.find(d => d.date === day), u = rng(seed), sims = luck ? games.map(g => roll(g, u)) : [];
  const rel = {[-1]: '昨天', 0: '今天', 1: '明天'}[Math.round((Date.parse(day) - Date.parse(today)) / 864e5)];
  let note = '比分是看好的一方赢的话通常的比分，横条是两队胜率。';
  if (luck) note = `随机模拟的结果，这一组爆冷 ${sims.filter(s => s.upset).length} 场；按胜率算，平均会爆冷 ${games.reduce((s, g) => s + Math.min(g.p, 1 - g.p), 0).toFixed(1)} 场。`;
  else if (games.some(g => !g.actual && g.cov)) {
    const n = games.filter(g => !g.actual && g.cov).flatMap(g => g.cov), ok = n.filter(Boolean).length;
    note += ok === n.length ? `伤病已经算进去了，按 ${D.report} 的官方报告。`
      : (ok ? `伤病按 ${D.report} 的官方报告算；还没交报告的球队，` : '这天的官方伤病报告还没出，') + '先列最近一次报告里的伤员，没有算进胜率。报告一出会自动更新。';
  }
  main.innerHTML = `<div class="top"><div><h1>${md(day)} ${dayName(day)}</h1><p>${rel ? rel + ' · ' : ''}${games.length} 场比赛 · 美东时间</p></div>
    <div class="luck"><button id="luck" type="button" aria-pressed="${luck}">爆冷模式</button>${luck ? `<label>种子<input id="seed" type="number" min="0" step="1" value="${seed}"></label><button id="again" type="button">再来一次</button>` : ''}</div></div>
    <div class="days">${D.days.map(d => `<button type="button" data-day="${d.date}" aria-pressed="${d.date === day}"><b>${+d.date.slice(5, 7)}/${+d.date.slice(8)}</b>${d.date === today ? '今天' : dayName(d.date)}</button>`).join('')}</div>
    <div class="games">${games.map((g, i) => card(g, sims[i])).join('')}</div><p class="panel note" style="margin-top:16px">${note}</p>`;
  const strip = $('.days'), cur = $('.days [aria-pressed=true]');
  strip.scrollLeft = cur.offsetLeft - strip.clientWidth / 2 + cur.clientWidth / 2;
  $('#luck').onclick = () => { luck = !luck; home(); };
  if (luck) {
    $('#again').onclick = () => { seed++; home(); };
    $('#seed').onchange = e => { seed = Math.max(0, Math.floor(+e.target.value) || 0); home(); };
  }
  for (const b of document.querySelectorAll('[data-day]')) b.onclick = () => { day = b.dataset.day; home(); };
}

/* ---------- 图 ---------- */
function radar(list) {                              // list：[[球队缩写, 颜色], ...]
  const keys = Object.keys(D.teams[list[0][0]].rat), R = 105, n = keys.length;
  const at = (i, v) => { const a = 2 * Math.PI * i / n - Math.PI / 2, d = R * Math.max(0, v - 30) / 70; return [d * Math.cos(a), d * Math.sin(a)]; };
  const ring = v => keys.map((_, i) => at(i, v).map(x => x.toFixed(1)).join()).join(' ');
  return `<svg class="chart" viewBox="-170 -135 340 270" role="img" aria-label="能力值雷达图">
    ${[50, 75, 100].map(v => `<polygon points="${ring(v)}" fill="none" stroke="var(--rule)" stroke-width="${v === 75 ? 2 : 1}"/>`).join('')}
    ${list.map(([a, c]) => { const pts = keys.map((k, i) => at(i, D.teams[a].rat[k]));
      return `<polygon points="${pts.map(p => p.join()).join(' ')}" fill="${c}" fill-opacity=".14" stroke="${c}" stroke-width="2.5" stroke-linejoin="round"/>`
        + pts.map((p, i) => `<circle cx="${p[0]}" cy="${p[1]}" r="4" fill="${c}" data-tip="${D.teams[a].zh} ${keys[i]} ${D.teams[a].rat[keys[i]]}"/>`).join(''); }).join('')}
    ${keys.map((k, i) => { const [x, y] = at(i, 112); return `<text x="${x}" y="${y + 4}" text-anchor="${Math.abs(x) < 5 ? 'middle' : x > 0 ? 'start' : 'end'}">${k}</text>`; }).join('')}</svg>`;
}
function hist(g) {
  const h = g.detail.hist, top = Math.max(...h), z = a => D.teams[a].zh;
  return `<div class="hist">${h.map((v, i) => {
    const home = i >= 20, k = home ? i - 19 : 20 - i, who = z(home ? g.home : g.away);
    return `<i class="${home ? 'h' : ''}${i === 20 ? ' mid' : ''}" style="height:${100 * v / top}%" data-tip="${who}赢 ${k === 20 ? '39 分以上' : `${2 * k - 1}–${2 * k} 分`}：${pct(v / 1000, 1)}"></i>`;
  }).join('')}</div><div class="ends"><span>← ${z(g.away)}赢得多</span><span>${z(g.home)}赢得多 →</span></div>`;
}
const LOW = new Set(['防守效率（每百回合丢分）', '失误率', '对手 eFG%（防守）']), FLAT = new Set(['节奏（每 48 分钟回合）', '三分出手占比']);
function compare(a, h) {
  const A = D.teams[a], H = D.teams[h];
  const line = (k, x, y) => {
    const d = parseFloat(x) - parseFloat(y), aw = !FLAT.has(k) && d && (d > 0) !== LOW.has(k), hw = !FLAT.has(k) && d && !aw;
    return `<tr><td class="${aw ? 'win' : ''}">${x}</td><td>${k}</td><td class="${hw ? 'win' : ''}">${y}</td></tr>`;
  };
  return `<div class="two"><section class="panel"><h2>数据对比</h2><table class="cmp"><thead><tr><th><span class="key"></span>${A.zh}</th><th></th><th><span class="key h"></span>${H.zh}</th></tr></thead><tbody>
    ${Object.keys(A.ovr).map(k => line(k === '总评' ? '总评' : k + '能力', A.ovr[k], H.ovr[k])).join('')}
    ${Object.keys(A.stats).map(k => line(k, A.stats[k], H.stats[k])).join('')}</tbody></table></section>
    <section class="panel"><h2>能力值（75 是联盟平均）</h2>${radar([[a, 'var(--away)'], [h, 'var(--home)']])}
    <p class="note"><b>${A.zh}</b>：${D.map.clusters[A.c]}，最像 ${esc(A.like)}<br><b>${H.zh}</b>：${D.map.clusters[H.c]}，最像 ${esc(H.like)}</p></section></div>`;
}

/* ---------- 比赛详情 ---------- */
function game(id) {
  const d = D.days.find(x => x.games.some(g => g.id === id)), g = d && d.games.find(x => x.id === id);
  if (!g || !g.detail) { location.hash = '#/'; return; }
  day = d.date;
  const x = g.detail, H = D.teams[g.home].zh, A = D.teams[g.away].zh;
  const cov = g.cov || [x.covered, x.covered], src = g.src || [], known = cov[0] || cov[1] || g.inj[0].length || g.inj[1].length;
  const inj = (i, name) => `<div><b>${name}</b>${cov[i] ? '' : `<span class="old">${src[i] ? `${md(src[i])}的报告，还没算进胜率` : '报告还没出'}</span>`}${g.inj[i].length
    ? `<table class="inj">${g.inj[i].map(p => `<tr><td>${esc(p[0])}</td><td>${esc(p[1])}${p.length > 3 && p[2] ? `<i>${esc(p[2])}</i>` : ''}</td><td>${p.length > 3 ? (p[4] == null ? '' : sign(p[4]) + ' 分') : sign(p[2]) + ' 分'}</td></tr>`).join('')}</table>`
    : '<p class="note">没有伤员</p>'}</div>`;
  main.innerHTML = `<a class="back" href="#/">← ${md(day)}的比赛</a>
    <section class="game big"><div class="meta"><b>${when(g)}</b><span>${tags(g) || H + '主场'}</span></div>${row(g, g.pts)}${bar(g.p)}
    <p class="foot">${g.actual ? `实际比分 <b>${g.actual.join(' : ')}</b>。` : ''}比分是${g.p >= .5 ? H : A}赢的话通常的比分。算上两种可能，平均分差是 ${Math.abs(g.m).toFixed(1)} 分，总分约 ${Math.round(g.t)}。${cov[0] && cov[1] ? '' : '官方伤病报告还没出齐，没交的球队先按全员能上场算。'}</p></section>
    <div class="trio">${[['公式模型', x.pf], ['Elo', x.pe], ['逐回合模拟', x.ps]].map(([k, p]) => `<div class="panel"><b>${p == null ? '—' : pct(p)}</b><span>${k}给${H}的胜率</span></div>`).join('')}</div>
    <div class="${known ? 'two' : ''}">${x.hist ? `<section class="panel"><h2>模拟 1 万场，谁赢多少分</h2>${hist(g)}<p class="note">八成的情况下，${A}得 ${x.range[0].join('–')} 分，${H}得 ${x.range[1].join('–')} 分。加时概率 ${pct(x.ot, 1)}。模拟没有算伤病。</p></section>` : ''}
    ${known ? `<section class="panel"><h2>伤病</h2>${inj(0, A)}<br>${inj(1, H)}${cov[0] || cov[1] ? '<p class="note">分数是少了这个人，球队大约差几分。没写分数的影响很小，或者已经缺阵很久，球队最近的成绩里本来就没有他。</p>' : ''}</section>` : ''}</div>${compare(g.away, g.home)}`;
}

/* ---------- 两队对比 ---------- */
function vs(a, h) {
  a = D.teams[a] ? a : 'BOS'; h = D.teams[h] && h !== a ? h : (a === 'OKC' ? 'BOS' : 'OKC');
  const [m, t] = D.pairs[h][a], tm = typical(m), g = {away: a, home: h, p: cdf(m / D.sigma)};
  const opts = (cur, not) => Object.entries(D.teams).filter(([k]) => k !== not).map(([k, x]) => `<option value="${k}"${k === cur ? ' selected' : ''}>${x.zh} ${k}</option>`).join('');
  main.innerHTML = `<div class="top"><div><h1>两队对比</h1><p>随便挑两支队，看谁更有可能赢</p></div></div>
    <section class="panel pick"><label>客队<select id="a">${opts(a, h)}</select></label><label>主队<select id="h">${opts(h, a)}</select></label><button class="btn" id="swap" type="button" style="background:var(--soft);height:46px">换主客场</button></section>
    <section class="game big"><div class="meta"><b>${D.teams[h].zh}主场</b><span>平均分差 ${Math.abs(m).toFixed(1)} 分</span></div>${row(g, [(t - tm) / 2, (t + tm) / 2])}${bar(g.p)}
    <p class="foot">按两队都休息两天、全员能上场算。</p></section>${compare(a, h)}`;
  const go = (x, y) => { location.replace(`#/vs/${x}/${y}`); };
  $('#a').onchange = e => go(e.target.value, h); $('#h').onchange = e => go(a, e.target.value); $('#swap').onclick = () => go(h, a);
}

/* ---------- 打法地图 ---------- */
function styleMap() {
  const T = D.teams, ids = Object.keys(T), [ax, ay] = D.map.axes;
  team = team || ids.reduce((x, y) => T[y].ovr['总评'] > T[x].ovr['总评'] ? y : x);
  main.innerHTML = `<div class="top"><div><h1>打法地图</h1><p>离得越近，打法越像</p></div></div>
    <div class="two"><section class="panel"><div class="chips">${Object.entries(D.map.clusters).filter(([c]) => ids.some(k => T[k].c === +c)).map(([c, n]) => `<button type="button" data-c="${c}" aria-pressed="${cluster === +c}">${n}</button>`).join('')}</div>
    <svg class="chart" id="map" role="img" aria-label="30 队打法地图"></svg><p class="note">灰点是 2015-16 赛季以来的球队。点一支队看它的能力值。</p></section><section class="panel" id="info"></section></div>`;
  const svg = $('#map'), W = Math.max(300, svg.clientWidth), Hh = Math.round(Math.min(560, Math.max(380, W * .72))), pad = 30;
  const xs = ids.map(k => T[k].xy[0]), ys = ids.map(k => T[k].xy[1]), span = v => [Math.min(...v) - .3, Math.max(...v) + .3];
  const [x0, x1] = span(xs), [y0, y1] = span(ys), X = v => pad + (v - x0) / (x1 - x0) * (W - 2 * pad), Y = v => Hh - pad - (v - y0) / (y1 - y0) * (Hh - 2 * pad);
  const taken = ids.map(k => { const x = X(T[k].xy[0]), y = Y(T[k].xy[1]); return [x - 8, y - 8, x + 8, y + 8]; });
  const hit = b => taken.reduce((s, t) => s + Math.max(0, Math.min(b[2], t[2]) - Math.max(b[0], t[0])) * Math.max(0, Math.min(b[3], t[3]) - Math.max(b[1], t[1])), 0);
  const dots = ids.map(k => {
    const x = X(T[k].xy[0]), y = Y(T[k].xy[1]), w = T[k].zh.length * 13;
    const box = [[x + 10, y - 8], [x - 10 - w, y - 8], [x - w / 2, y - 26], [x - w / 2, y + 10]].map(([l, t]) => [l, t, l + w, t + 16]);
    const cost = b => hit(b) + (b[0] < 0 || b[2] > W ? 999 : 0), best = box.reduce((p, q) => cost(q) < cost(p) ? q : p);
    taken.push(best);
    const cls = cluster != null && T[k].c !== cluster ? ' off' : '';
    return `<g class="dot${cls}${k === team ? ' on' : ''}" data-t="${k}"><circle cx="${x}" cy="${y}" r="7"/><text x="${best[0]}" y="${best[1] + 12}">${T[k].zh}</text></g>`;
  });
  svg.setAttribute('viewBox', `0 0 ${W} ${Hh}`);
  svg.innerHTML = D.map.hist.map(([a, b]) => [X(a), Y(b)]).filter(([a, b]) => a > 0 && a < W && b > 0 && b < Hh).map(([a, b]) => `<circle cx="${a.toFixed(1)}" cy="${b.toFixed(1)}" r="2.5" fill="var(--rule)"/>`).join('')
    + dots.join('') + `<text x="0" y="${Hh - 4}">← ${ax.neg.slice(0, 2).join('、')}多</text><text x="${W}" y="${Hh - 4}" text-anchor="end">${ax.pos.slice(0, 2).join('、')}多 →</text>
    <text x="0" y="12">↑ ${ay.pos.slice(0, 2).join('、')}多，↓ ${ay.neg.slice(0, 2).join('、')}多</text>`;
  const t = T[team];
  $('#info').innerHTML = `<h2>${t.zh} ${t.rec}</h2><p class="note">${D.map.clusters[t.c]}，最像 ${esc(t.like)}</p><br>${Object.entries({...t.ovr, ...t.rat}).map(([k, v]) => `<div class="rate"><span>${k}</span><i style="width:${v}%"></i><b>${v}</b></div>`).join('')}<p class="note">75 是联盟平均。</p>`;
  for (const b of document.querySelectorAll('[data-c]')) b.onclick = () => { cluster = cluster === +b.dataset.c ? null : +b.dataset.c; keep(styleMap); };
  for (const g of document.querySelectorAll('[data-t]')) g.onclick = () => { team = g.dataset.t; keep(styleMap); };
}
const keep = f => { const y = scrollY; f(); scrollTo(0, y); };

/* ---------- 模型表现 ---------- */
function model() {
  const M = D.model, last = M.steps.at(-1), L = M.live, top = Math.max(...M.steps.map(s => s.gain || 0));
  const S = 300, at = v => (v - .5) / .5 * S, cal = M.calib;
  const done = D.days.map(d => [d.date, d.games.filter(g => g.actual)]).filter(x => x[1].length).reverse();
  main.innerHTML = `<div class="top"><div><h1>谁能上场，比怎么打更重要</h1><p>${M.n} 场回测：伤病阵容帮助最大，加上打法没有更准</p></div></div>
    <div class="trio"><div class="panel"><b>${pct(last.acc, 1)}</b><span>回测猜对（按实际出场名单）</span></div><div class="panel"><b>${pct(M.home, 1)}</b><span>永远猜主队赢</span></div><div class="panel"><b>${L.n ? `${L.hit} / ${L.n}` : '—'}</b><span>真实战绩（开赛前存档）</span></div></div>
    <div class="two"><div><section class="panel"><h2>加了什么，准了多少</h2><div class="gain">${M.steps.slice(1).map(s => `<span>${s.name}</span><i class="${s.gain > 10 ? 'hi' : ''}" style="width:${100 * s.gain / top}%" data-tip="${sign(s.gain)} ± ${s.ci}，猜对 ${pct(s.acc, 1)}"></i><b>${sign(s.gain)}</b>`).join('')}</div>
    <p class="note">数字是和"只看球队实力"比，对数损失降了多少（×1000），越大越准。最终模型 = 实力 + 赛程 + 伤病阵容。</p></section>
    <section class="panel"><h2>要知道的几件事</h2><ul><li>回测覆盖 5 个赛季，预测每个赛季时只用它之前的数据训练。</li><li>回测用的是实际出场名单。换成真实赛前伤病报告（808 场），伤病带来的提升能保留约 ${pct(M.keep)}。</li><li>单场比赛随机性很大，回测里预测分差和实际平均差 10.7 分。</li></ul></section></div>
    <div><section class="panel"><h2>说 70%，真的会赢 70% 吗</h2><svg class="chart" viewBox="-44 -10 366 348" role="img" aria-label="校准图：预测胜率和实际胜率">
      ${[.5, .6, .7, .8, .9, 1].map(v => `<path d="M0 ${S - at(v)}H${S}" stroke="var(--rule)"/><text x="-8" y="${S - at(v) + 4}" text-anchor="end">${pct(v)}</text><text x="${at(v)}" y="${S + 20}" text-anchor="middle">${pct(v)}</text>`).join('')}
      <path d="M0 ${S}L${S} 0" stroke="var(--dim)" stroke-dasharray="5 5"/><path d="M${cal.map(c => `${at(c[0])} ${S - at(c[1])}`).join('L')}" fill="none" stroke="var(--home)" stroke-width="2.5"/>
      ${cal.map(c => `<circle cx="${at(c[0])}" cy="${S - at(c[1])}" r="5.5" fill="var(--home)" stroke="var(--card)" stroke-width="2" data-tip="预测 ${pct(c[0])}，实际赢 ${pct(c[1])}（${c[2]} 场）"/>`).join('')}</svg>
      <p class="note">横轴是预测胜率，竖轴是实际胜率，贴着虚线就是准。</p></section>
    <section class="panel"><h2>真实战绩</h2>${done.length ? `<table><thead><tr><th>日期</th><th>场数</th><th>猜对</th></tr></thead><tbody>${done.map(([d, gs]) => `<tr><td>${md(d)}</td><td>${gs.length}</td><td>${gs.filter(g => (g.actual[1] > g.actual[0]) === (g.p >= .5)).length}</td></tr>`).join('')}</tbody></table><p class="note">按胜率算，预期猜对 ${L.exp} 场。场数还少，先当参考。只算开赛前存下的预测，没有存档的日子不补。</p>` : '<p class="note">还没有打完的存档比赛。</p>'}</section></div></div>`;
}

/* ---------- 路由和启动 ---------- */
function route() {
  const [, page = '', a, b] = location.hash.split('/');
  tip.hidden = true;
  ({game: () => game(a), vs: () => vs(a, b), style: styleMap, model}[page] || home)();
  const cur = ['vs', 'style', 'model'].includes(page) ? '#/' + page : '#/';
  for (const x of document.querySelectorAll('nav a')) x.getAttribute('href') === cur ? x.setAttribute('aria-current', 'page') : x.removeAttribute('aria-current');
}
addEventListener('hashchange', () => { route(); if (!location.hash.startsWith('#/vs')) scrollTo(0, 0); });
let width = innerWidth;
addEventListener('resize', () => { if (innerWidth !== width) { width = innerWidth; if (D && location.hash === '#/style') styleMap(); } });
addEventListener('pointerover', e => {
  const t = e.target.closest('[data-tip]'); tip.hidden = !t; if (!t) return;
  tip.textContent = t.dataset.tip;
  const r = t.getBoundingClientRect(), w = tip.offsetWidth;
  tip.style.left = Math.min(innerWidth - w - 8, Math.max(8, r.left + r.width / 2 - w / 2)) + 'px'; tip.style.top = Math.max(8, r.top - 34) + 'px';
});
$('#theme').onclick = () => {
  const root = document.documentElement, dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme:dark)').matches;
  root.dataset.theme = dark ? 'light' : 'dark';
  try { localStorage.setItem('theme', root.dataset.theme); } catch (e) {}
};
fetch('data.json', {cache: 'no-cache'}).then(r => { if (!r.ok) throw Error(r.status); return r.json(); }).then(d => {
  D = d; $('#stamp').textContent = `更新于 ${new Intl.DateTimeFormat('zh-CN', {timeZone: ET, month: 'long', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false}).format(new Date(d.updated))}（美东），比赛数据到 ${md(d.through)}`;
  route();
}).catch(e => { main.innerHTML = '<p class="panel">数据没读出来，刷新一下试试。</p>'; console.error(e); });
}
