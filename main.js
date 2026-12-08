// Aero 3D desktop shell: one window showing index.html (the whole app lives there),
// plus a once-a-second report of what the app uses (CPU, GPU, RAM) for the Resources panel.
const { app, BrowserWindow, Menu, shell, ipcMain } = require('electron');
const path = require('path'), os = require('os'), fs = require('fs'), { spawn, execFile } = require('child_process');
// the app was called Aero 2D: keep its data folder, where pinned runs and panel places live
app.setPath('userData', path.join(app.getPath('appData'), 'Aero 2D'));

// SolidWorks parts: the bundled converter script asks the user's installed SolidWorks to export a temp STL,
// and the bytes go back to the page. Needs SolidWorks on this PC; the first call can take a minute while it starts.
const VBS = app.isPackaged ? path.join(process.resourcesPath, 'Convert SolidWorks to STL.vbs') : path.join(__dirname, 'Convert SolidWorks to STL.vbs');
ipcMain.handle('convertSW', (_e, file) => new Promise(resolve => {
  if (!/\.sld(prt|asm)$/i.test(file || '') || !fs.existsSync(file)) return resolve({ ok: false, msg: 'Not a SolidWorks part or assembly on this PC.' });
  const out = path.join(os.tmpdir(), `aero2d-${process.pid}-${Date.now()}.stl`);
  execFile(path.join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'cscript.exe'), ['//nologo', VBS, file, `/out:${out}`],
    { timeout: 180000, windowsHide: true }, (err, stdout) => {
      let data = null;
      try { data = fs.readFileSync(out); fs.unlinkSync(out); } catch { }
      if (data && data.length > 84) return resolve({ ok: true, data });
      resolve({ ok: false, msg: (err && err.killed ? 'SolidWorks took over 3 minutes. ' : '') +
        ((stdout || '').trim() || 'SolidWorks could not export it. Is SolidWorks installed, and does the part have a solid body?') });
    });
}));

if (!app.requestSingleInstanceLock()) app.quit();   // a second launch focuses the open window

// GPU use per process, from the same Windows counters Task Manager reads (3D engine). One long-lived PowerShell
// prints {"pid": percent, ...} about once a second.
const GPU_PS = `$ErrorActionPreference = 'SilentlyContinue'
while ($true) {
  if (-not (Get-Process -Id ${process.pid} -ErrorAction SilentlyContinue)) { exit }   # the app died without will-quit
  $h = @{}
  foreach ($x in (Get-Counter '\\GPU Engine(*engtype_3D)\\Utilization Percentage').CounterSamples) {
    if ($x.InstanceName -match '^pid_(\\d+)_') { $h[$matches[1]] = [double]$h[$matches[1]] + $x.CookedValue }
  }
  [Console]::Out.WriteLine(($h | ConvertTo-Json -Compress)); [Console]::Out.Flush()
}`;
let gpuByPid = {};
function watchGpu() {
  const ps = spawn('powershell.exe', ['-NoProfile', '-NonInteractive', '-EncodedCommand', Buffer.from(GPU_PS, 'utf16le').toString('base64')], { windowsHide: true });
  ps.on('error', () => { });   // no PowerShell (policy): the panel just shows no GPU figure
  let buf = '';
  ps.stdout.on('data', d => {
    buf += d; let i;
    while ((i = buf.indexOf('\n')) >= 0) { const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1); try { if (line) gpuByPid = JSON.parse(line) || {}; } catch { } }
  });
  app.on('will-quit', () => ps.kill());
}

let win;
app.whenReady().then(() => {
  Menu.setApplicationMenu(null);
  win = new BrowserWindow({
    width: 1440, height: 900, minWidth: 900, minHeight: 600, title: 'Aero 3D', backgroundColor: '#0c0d10',
    icon: path.join(__dirname, 'aero2d.ico'),
    // keep the solver at full pace when the window is minimized or behind other windows
    webPreferences: { backgroundThrottling: false, preload: path.join(__dirname, 'preload.js') },
  });
  // saves go straight to Downloads, as the app says: with no save path Electron asks, and Cancel lost a finished video
  win.webContents.session.on('will-download', (_e, item) => item.setSavePath(path.join(app.getPath('downloads'), item.getFilename())));
  win.loadFile(path.join(__dirname, 'index.html'));
  win.webContents.setWindowOpenHandler(({ url }) => { if (/^https:\/\//i.test(url)) shell.openExternal(url); return { action: 'deny' }; });
  watchGpu();
  // CPU %: from each process's total CPU seconds, like Task Manager (Electron's percentCPUUsage read ~9x low on Windows)
  let lastCpu = {}, lastT = Date.now();
  setInterval(() => {
    if (!win || win.isDestroyed()) return;
    const m = app.getAppMetrics(), now = Date.now(), cpuSec = {};   // every process of this app (main, GPU, renderer, ...)
    let used = 0;
    for (const p of m) { cpuSec[p.pid] = p.cpu.cumulativeCPUUsage || 0; used += Math.max(0, cpuSec[p.pid] - (lastCpu[p.pid] ?? cpuSec[p.pid])); }
    const cpu = 100 * used / ((now - lastT) / 1000) / os.cpus().length;
    lastCpu = cpuSec; lastT = now;
    win.webContents.send('stats', {
      cpu,
      gpu: Math.min(100, m.reduce((a, p) => a + (gpuByPid[p.pid] || 0), 0)),
      ram: m.reduce((a, p) => a + p.memory.workingSetSize, 0) * 1024, ramTotal: os.totalmem(),
    });
  }, 1000);
});
app.on('second-instance', () => { if (win) { if (win.isMinimized()) win.restore(); win.focus(); } });
app.on('window-all-closed', () => app.quit());
