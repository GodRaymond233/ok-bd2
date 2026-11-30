/// <reference lib="dom" />
// The only bridge from pages to the shell. The main process checks the sender again.
import { contextBridge, ipcRenderer, type IpcRendererEvent } from "electron";

window.addEventListener("error", (event) => {
  if (!(event.target instanceof HTMLScriptElement)) return;
  const status = document.getElementById("startup-status");
  if (status) {
    status.textContent = "ok-bd2 界面加载失败，请重新启动并查看 desktop-shell.log。";
    console.info("okbd2: entry script failed");
  }
}, true);

contextBridge.exposeInMainWorld("okbd2Shell", {
  getStatus: () => ipcRenderer.invoke("shell:get-status"),
  onStatus: (callback: (status: unknown) => void) => {
    const listener = (_event: IpcRendererEvent, status: unknown) => callback(status);
    ipcRenderer.on("shell:status", listener);
    return () => ipcRenderer.removeListener("shell:status", listener);
  },
  info: () => ipcRenderer.invoke("shell:info"),
  desktop: () => ipcRenderer.invoke("shell:desktop"),
  setZoom: (zoom: number) => ipcRenderer.invoke("shell:zoom", zoom),
  uiPreferences: () => ipcRenderer.sendSync("shell:ui-preferences"),
  setUiPreferences: (change: unknown) => ipcRenderer.invoke("shell:set-ui-preferences", change),
  restartCore: () => ipcRenderer.invoke("shell:restart-core"),
  openLogsFolder: () => ipcRenderer.invoke("shell:open-logs"),
  quit: () => ipcRenderer.invoke("shell:quit"),
});
