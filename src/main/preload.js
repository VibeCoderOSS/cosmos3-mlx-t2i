const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("cosmos", {
  status: () => ipcRenderer.invoke("backend:status"),
  modelState: (payload) => ipcRenderer.invoke("backend:modelState", payload),
  listOutputs: (payload) => ipcRenderer.invoke("backend:listOutputs", payload),
  inspect: (payload) => ipcRenderer.invoke("backend:inspect", payload),
  systemMemory: () => ipcRenderer.invoke("system:memory"),
  apiStatus: () => ipcRenderer.invoke("api:status"),
  startApi: (payload) => ipcRenderer.invoke("api:start", payload),
  stopApi: () => ipcRenderer.invoke("api:stop"),
  showInFolder: (payload) => ipcRenderer.invoke("file:showInFolder", payload),
  showOutputs: () => ipcRenderer.invoke("file:showOutputs"),
  deleteImage: (payload) => ipcRenderer.invoke("file:deleteImage", payload),
  copyText: (payload) => ipcRenderer.invoke("clipboard:writeText", payload),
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
