export const DASHBOARD_HTML = `<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ok-bd2 版本与活跃统计看板</title>
  <style>
    :root {
      --bg: #0f1117; --card: #181c26; --border: #282e3f;
      --fg: #e7eaf3; --muted: #939bb0; --accent: #5b8cff;
      --ok: #34d399; --warn: #fbbf24; --danger: #f87171;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: var(--bg); color: var(--fg); padding: 24px; }
    .wrap { max-width: 1180px; margin: 0 auto; }
    header { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; margin-bottom: 20px; }
    h1 { margin: 0; font-size: 20px; }
    .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    input, select, button {
      background: var(--card); color: var(--fg); border: 1px solid var(--border);
      border-radius: 8px; padding: 8px 12px; font-size: 13px;
    }
    button { background: var(--accent); border-color: var(--accent); color: #fff; cursor: pointer; font-weight: 600; }
    button:hover { opacity: 0.92; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 20px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }
    .kpi-label { color: var(--muted); font-size: 12px; margin-bottom: 6px; }
    .kpi-val { font-size: 26px; font-weight: 700; }
    .kpi-sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
    h2 { font-size: 15px; margin: 0 0 12px; color: var(--fg); }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; }
    td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
    .section { margin-bottom: 20px; overflow-x: auto; }
    .bars { display: flex; align-items: flex-end; gap: 4px; height: 140px; padding-top: 12px; }
    .bar-col { flex: 1; min-width: 12px; display: flex; flex-direction: column; align-items: center; height: 100%; justify-content: flex-end; }
    .bar { width: 100%; max-width: 26px; background: var(--accent); border-radius: 4px 4px 0 0; min-height: 2px; }
    .bar-lbl { font-size: 10px; color: var(--muted); margin-top: 4px; white-space: nowrap; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; background: #232a3b; }
    .badge.hot { color: var(--ok); }
    .badge.inst { color: var(--warn); }
    .badge.rb { color: var(--danger); }
    #status { font-size: 13px; color: var(--muted); margin-bottom: 14px; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>ok-bd2 匿名活跃与热更新统计</h1>
      <div class="controls">
        <input id="token" type="password" placeholder="输入 ADMIN_TOKEN" />
        <select id="days">
          <option value="7">近 7 天</option>
          <option value="14">近 14 天</option>
          <option value="30" selected>近 30 天</option>
          <option value="90">近 90 天</option>
        </select>
        <button id="loadBtn">加载数据</button>
      </div>
    </header>
    <div id="status">请输入 ADMIN_TOKEN 后点击加载。</div>
    <div class="grid" id="kpis"></div>
    <div class="card section">
      <h2>每日活跃趋势（DAU）</h2>
      <div class="bars" id="trendBars"></div>
    </div>
    <div class="card section">
      <h2>各版本触达与升级构成</h2>
      <table>
        <thead>
          <tr>
            <th>版本</th><th class="num">累计触达</th><th class="num">窗口内活跃</th>
            <th class="num">当前停留</th><th class="num">存量热更新</th>
            <th class="num">安装包升级</th><th class="num">老用户迁移</th>
            <th class="num">全新安装</th><th class="num">回退到此版</th>
          </tr>
        </thead>
        <tbody id="versionsBody"></tbody>
      </table>
    </div>
    <div class="card section">
      <h2>存量升级路径矩阵（prev_ver -> ver）</h2>
      <table>
        <thead>
          <tr><th>旧版本</th><th>目标版本</th><th>升级方式</th><th class="num">去重用户数</th></tr>
        </thead>
        <tbody id="matrixBody"></tbody>
      </table>
    </div>
  </div>
  <script>
    const tokenEl = document.getElementById('token');
    const daysEl = document.getElementById('days');
    const statusEl = document.getElementById('status');
    tokenEl.value = sessionStorage.getItem('okbd2_stats_token') || '';

    function esc(s) {
      return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    }

    async function load() {
      const token = tokenEl.value.trim();
      if (!token) { statusEl.textContent = '请先输入 ADMIN_TOKEN。'; return; }
      sessionStorage.setItem('okbd2_stats_token', token);
      statusEl.textContent = '正在加载...';
      try {
        const res = await fetch('/v1/stats?days=' + encodeURIComponent(daysEl.value), {
          headers: { Authorization: 'Bearer ' + token }
        });
        if (!res.ok) throw new Error('HTTP ' + res.status);
        const data = await res.json();
        render(data);
        statusEl.textContent = '统计日期（北京时间）：' + data.today + ' · 更新于 ' + new Date(data.generated_at).toLocaleString();
      } catch (e) {
        statusEl.textContent = '加载失败：' + e.message;
      }
    }

    function render(data) {
      const o = data.overview;
      const ch = data.channels.map(c => esc(c.channel) + ': ' + c.users).join(' / ') || '-';
      document.getElementById('kpis').innerHTML = [
        ['累计去重用户', o.total_users, '渠道 ' + ch],
        ['今日日活 (DAU)', o.dau, '今日新装 ' + o.today_new_installs],
        ['7 日活跃 (WAU)', o.wau, '今日热更 ' + o.today_hot_updates],
        ['30 日活跃 (MAU)', o.mau, '今日回退 ' + o.today_rollbacks],
      ].map(([l, v, s]) => '<div class="card"><div class="kpi-label">' + l + '</div><div class="kpi-val">' + v + '</div><div class="kpi-sub">' + s + '</div></div>').join('');

      const trend = data.daily_trend;
      const maxDau = Math.max(1, ...trend.map(t => t.dau));
      document.getElementById('trendBars').innerHTML = trend.map(t => {
        const h = Math.max(4, Math.round((t.dau / maxDau) * 110));
        const tip = t.day + ' | DAU:' + t.dau + ' | 热更:' + t.hot_updates + ' | 新装:' + t.new_installs;
        return '<div class="bar-col" title="' + esc(tip) + '"><div class="bar" style="height:' + h + 'px"></div><div class="bar-lbl">' + esc(t.day.slice(5)) + '</div></div>';
      }).join('') || '<div class="kpi-sub">暂无数据</div>';

      document.getElementById('versionsBody').innerHTML = data.versions.map(v =>
        '<tr><td><strong>' + esc(v.ver) + '</strong></td>' +
        '<td class="num">' + v.total_users_reached + '</td>' +
        '<td class="num">' + v.active_users_in_window + '</td>' +
        '<td class="num">' + v.current_users + '</td>' +
        '<td class="num">' + v.hot_updates_to_ver + '</td>' +
        '<td class="num">' + v.installer_upgrades_to_ver + '</td>' +
        '<td class="num">' + v.legacy_migrations_to_ver + '</td>' +
        '<td class="num">' + v.new_installs_on_ver + '</td>' +
        '<td class="num">' + v.rollbacks_to_ver + '</td></tr>'
      ).join('') || '<tr><td colspan="9">暂无版本数据</td></tr>';

      const viaMap = {
        hot_update: ['热更新', 'hot'],
        installer_upgrade: ['安装包覆盖', 'inst'],
        rollback: ['版本回退', 'rb'],
      };
      document.getElementById('matrixBody').innerHTML = data.hot_update_matrix.map(m => {
        const [label, cls] = viaMap[m.upgrade_via] || [m.upgrade_via, ''];
        return '<tr><td>' + esc(m.prev_ver || '-') + '</td><td><strong>' + esc(m.ver) + '</strong></td>' +
          '<td><span class="badge ' + cls + '">' + esc(label) + '</span></td>' +
          '<td class="num">' + m.users + '</td></tr>';
      }).join('') || '<tr><td colspan="4">暂无升级路径记录</td></tr>';
    }

    document.getElementById('loadBtn').addEventListener('click', load);
    daysEl.addEventListener('change', () => { if (tokenEl.value.trim()) load(); });
    if (tokenEl.value.trim()) load();
  </script>
</body>
</html>`;
