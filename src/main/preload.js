const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("cosmos", {
  status: () => ipcRenderer.invoke("backend:status"),
  inspect: (payload) => ipcRenderer.invoke("backend:inspect", payload),
  chooseDirectory: () => ipcRenderer.invoke("dialog:directory"),
  chooseOutputFile: () => ipcRenderer.invoke("dialog:file"),
  convert: (payload) => ipcRenderer.send("backend:convert", payload),
  generate: (payload) => ipcRenderer.send("backend:generate", payload),
  onConvertEvent: (callback) => {
    const listener = (_event, message) => callback(message);
    ipcRenderer.on("backend:convert:event", listener);
    return () => ipcRenderer.removeListener("backend:convert:event", listener);
  },
  onGenerateEvent: (callback) => {
    const listener = (_event, message) => callback(message);
    ipcRenderer.on("backend:generate:event", listener);
    return () => ipcRenderer.removeListener("backend:generate:event", listener);
  }
});
