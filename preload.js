// What the page may use from the desktop app: a read-only usage feed, and "convert this SolidWorks file to STL".
const { contextBridge, ipcRenderer, webUtils } = require('electron');
contextBridge.exposeInMainWorld('aeroMon', { onStats: cb => ipcRenderer.on('stats', (_e, s) => cb(s)) });
contextBridge.exposeInMainWorld('aeroCad', { convert: file => ipcRenderer.invoke('convertSW', webUtils.getPathForFile(file)) });
