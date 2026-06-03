const DEFAULT_MODEL_PATH = "models/cosmos3-super-q8";
const DEFAULT_OUTPUT_PATH = "outputs/cosmos3-output.png";
const ICON_PATH = "./icons";
const DEFAULT_NEGATIVE_PROMPT =
  "waxy skin, plastic skin, over-smoothed face, blurry fine details, smeared small details, distorted small accessories, malformed anatomy, misspelled lettering, illegible lettering, random text, watermark, signature";

const cosmosApi = window.cosmos || {
  status: async () => ({
    backend_ok: false,
    apple_silicon: false,
    dependencies: [],
    missing: [],
    ready_for_conversion: false,
    ready_for_generation: false,
    generation_note: "Electron preload API is not available in this static browser preview."
  }),
  modelState: async () => ({ ready: true, modelPath: DEFAULT_MODEL_PATH, manifestExists: true, vaeExists: true }),
  listOutputs: async () => [],
  inspect: async () => ({ error: "Electron preload API is not available in this static browser preview." }),
  systemMemory: async () => ({ total_gb: null, used_gb: null, used_fraction: 0 }),
  apiStatus: async () => ({ running: false, port: 7860, url: null }),
  startApi: async () => ({ running: false, port: 7860, url: null }),
  stopApi: async () => ({ running: false, port: 7860, url: null }),
  showInFolder: async () => ({ ok: false }),
  showOutputs: async () => ({ ok: false }),
  deleteImage: async () => ({ ok: false }),
  copyText: async () => ({ ok: true }),
  convert: () => {},
  generate: () => {},
  onConvertEvent: () => () => {},
  onGenerateEvent: () => () => {}
};

const state = {
  generatedImages: [],
  selectedImage: null,
  activeMenuItem: null,
  lastPayload: null
};

function field(id) {
  return document.getElementById(id);
}

function imageSrc(path) {
  if (!path) return "";
  if (path.startsWith("file://")) return path;
  if (path.startsWith("/")) return `file://${path}`;
  return path;
}

function basename(path) {
  return String(path || "").split("/").filter(Boolean).pop() || "Generated image";
}

function icon(name, className = "") {
  return `<img class="icon-img ${className}" src="${ICON_PATH}/${name}.svg" alt="" aria-hidden="true">`;
}

function cleanLevel(level, message) {
  if ((message || "").includes("[transformers] PyTorch was not found")) return "info";
  return level || "info";
}

function appendLog(message, level = "info") {
  const logEl = field("log");
  const time = new Date().toLocaleTimeString();
  const normalized = cleanLevel(level, message);
  logEl.textContent += `[${time}] ${normalized.toUpperCase()} ${message}\n`;
  logEl.scrollTop = logEl.scrollHeight;
}

function appendConversionLog(message, level = "info") {
  const logEl = field("conversionLog");
  const time = new Date().toLocaleTimeString();
  const normalized = cleanLevel(level, message);
  logEl.textContent += `[${time}] ${normalized.toUpperCase()} ${message}\n`;
  logEl.scrollTop = logEl.scrollHeight;
}

function formatSeconds(seconds) {
  if (!Number.isFinite(seconds)) return "--";
  if (seconds < 60) return `${Math.max(0, seconds).toFixed(0)}s`;
  return `${Math.floor(seconds / 60)}m ${Math.round(seconds % 60)}s`;
}

function formatGb(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "Unknown";
  return `${number >= 100 ? number.toFixed(0) : number.toFixed(1)} GB`;
}

function gcd(a, b) {
  let left = Math.abs(Number(a) || 0);
  let right = Math.abs(Number(b) || 0);
  while (right) {
    const next = left % right;
    left = right;
    right = next;
  }
  return left || 1;
}

function aspectRatio(width, height) {
  const divisor = gcd(width, height);
  return `${Math.round(width / divisor)},${Math.round(height / divisor)}`;
}

function roundToMultiple(value, multiple) {
  return Math.max(multiple, Math.round(value / multiple) * multiple);
}

function isJsonPrompt(text) {
  const trimmed = text.trim();
  if (!trimmed || !["{", "["].includes(trimmed[0])) return false;
  try {
    JSON.parse(trimmed);
    return true;
  } catch {
    return false;
  }
}

function quotedTextElements(prompt) {
  return Array.from(prompt.matchAll(/"([^"]{1,120})"/g)).map((match) => ({
    text: match[1],
    requirements: "Render this text exactly as written, with clean spelling, centered alignment, crisp edges, and high legibility."
  }));
}

function buildStructuredPrompt(prompt, width, height) {
  const cleanPrompt = prompt.replace(/\s+/g, " ").trim();
  const textElements = quotedTextElements(cleanPrompt);
  const textInstruction =
    textElements.length > 0
      ? `Visible text must match the quoted wording exactly: ${textElements.map((item) => `"${item.text}"`).join(", ")}.`
      : "Do not add visible text, logos, watermarks, or signatures unless explicitly requested.";
  const caption = `${cleanPrompt} High-end photorealistic editorial photography. Natural skin texture with visible pores and fine micro-contrast where people appear, realistic individual hair strands, crisp geometry for small accessories, sharp fabric weave, coherent glass and window reflections, physically plausible lighting, and sharp focus on the subject-defining details. ${textInstruction} Avoid waxy skin, plastic smoothing, smeared small accessories, malformed small details, soft low-frequency texture, and generic AI gloss.`;
  return {
    subjects: [
      {
        description: cleanPrompt,
        appearance_details:
          "Preserve all explicitly named clothing, accessories, materials, colors, facial details, and scene objects from the prompt. Render small accessories with clean edges and stable geometry.",
        relationship: "Primary subject and requested scene described by the user prompt",
        location: "Main focal area of the frame",
        relative_size: "Large enough for the requested fine details to be readable at the chosen resolution",
        orientation: "Natural camera-facing composition unless the prompt states otherwise",
        pose: "Natural, coherent pose matching the prompt",
        clothing: "Only the clothing explicitly requested in the prompt",
        expression: "Natural expression matching the prompt mood",
        gender: "As specified by the prompt",
        age: "As specified by the prompt",
        skin_tone_and_texture:
          "Natural skin tone and realistic skin texture with pores and subtle imperfections when a person is present",
        facial_features: "Coherent facial structure, realistic eyes, lips, nose, hairline, and natural asymmetry",
        number_of_subjects: 1
      }
    ],
    subject_details: {
      user_request: cleanPrompt,
      fine_detail_priority:
        "Prioritize face, hair, small accessories, fabric texture, hands, jewelry, and any explicitly requested typography.",
      typography: textInstruction,
      material_detail:
        "Avoid painterly blur and over-smoothed surfaces; preserve believable local texture and edge definition."
    },
    background_setting:
      "Detailed environment exactly matching the prompt, with coherent depth, perspective, reflections, and spatial relationships.",
    lighting: {
      conditions: "Physically plausible cinematic lighting matching the prompt",
      direction: "Motivated by visible scene light sources",
      shadows: "Soft but coherent contact shadows and realistic occlusion",
      illumination_effect: "Preserve dimensionality, skin detail, fabric weave, and readable small forms without plastic smoothing"
    },
    aesthetics: {
      composition: "Refined editorial composition with the primary subject clearly readable",
      color_scheme: "Natural color separation with balanced contrast",
      mood_atmosphere: "Premium photorealistic image matching the prompt",
      patterns: "Use prompt-specified fabric, object, and environmental patterns only"
    },
    cinematography: {
      framing: "Subject-forward medium or medium-close composition unless the prompt asks otherwise",
      camera_angle: "Natural eye-level or slightly cinematic angle",
      depth_of_field: "Controlled depth of field; subject-defining details remain sharp",
      focus: "Sharp focus on the main subject, accessories, fabric, and requested text",
      lens_focal_length: "50mm editorial photography look unless the prompt asks otherwise"
    },
    style_medium: "Photography",
    artistic_style: "Photorealistic high-end editorial photography",
    context: "Text-to-image generation from the user prompt",
    text_and_signage_elements: textElements,
    quadrant_scan: {
      top_left: "Scene content continues coherently with no random text or artifacts",
      top_right: "Scene content continues coherently with no random text or artifacts",
      bottom_left: "Scene content continues coherently with no random text or artifacts",
      bottom_right: "Scene content continues coherently with no random text or artifacts",
      absolute_center: "Primary subject and requested details remain the visual anchor"
    },
    comprehensive_t2i_caption: caption,
    visual_quality_targets:
      "Photorealistic, crisp fine detail, natural skin texture, precise small accessories, legible explicit typography, realistic fabric and reflections.",
    resolution: {
      H: height,
      W: width
    },
    aspect_ratio: aspectRatio(width, height)
  };
}

function promptForGeneration(rawPrompt, width, height) {
  const checkbox = field("useStructuredPrompt");
  if (!checkbox || !checkbox.checked || isJsonPrompt(rawPrompt)) return rawPrompt;
  return JSON.stringify(buildStructuredPrompt(rawPrompt, width, height));
}

function currentWidth() {
  return Number(field("width").value) || 1024;
}

function currentHeight() {
  return Number(field("height").value) || 1024;
}

function uniqueOutputPath() {
  const current = field("outputPath").value.trim();
  if (current && current !== DEFAULT_OUTPUT_PATH) return current;
  return `outputs/cosmos3-${Date.now()}.png`;
}

function setProgress(percent, title, detail) {
  const bounded = Math.max(0, Math.min(100, Number(percent) || 0));
  field("stepProgress").style.width = `${bounded}%`;
  field("progressRing").style.setProperty("--progress", String(bounded));
  field("progressPercent").textContent = `${Math.round(bounded)}%`;
  field("progressTitle").textContent = title;
  field("progressDetail").textContent = detail;
}

function updateMemoryDisplay(memory) {
  const usedGb = Number(memory.used_gb);
  const totalGb = Number(memory.total_gb);
  const processTreeGb = Number(memory.process_tree_gb);
  const backendObservedGb = Number(memory.backend_observed_gb);
  const backendPeakGb = Number(memory.backend_peak_gb);
  const backendLatestGb = Number(memory.backend_latest_gb);
  const activeJobs = Number(memory.active_backend_jobs);
  const observationSeconds = Number(memory.backend_memory_observation_seconds);
  const fraction = Number.isFinite(Number(memory.used_fraction))
    ? Number(memory.used_fraction)
    : Number.isFinite(usedGb) && Number.isFinite(totalGb) && totalGb > 0
      ? usedGb / totalGb
      : 0;
  const bounded = Math.max(0, Math.min(1, fraction || 0));
  field("memoryFill").style.width = `${Math.round(bounded * 100)}%`;
  field("memoryText").textContent =
    Number.isFinite(usedGb) && Number.isFinite(totalGb) ? `${formatGb(usedGb)} / ${formatGb(totalGb)}` : "Unknown";
  const peakSuffix =
    Number.isFinite(backendPeakGb) && Number.isFinite(usedGb) && backendPeakGb > usedGb + 0.1
      ? `, MLX peak ${formatGb(backendPeakGb)}`
      : "";
  const backendDetail =
    Number.isFinite(backendObservedGb) && backendObservedGb > 0
      ? ` MLX observed ${formatGb(backendObservedGb)}${Number.isFinite(observationSeconds) ? ` (${observationSeconds}s ago)` : ""}.`
      : "";
  field("memoryPill").title =
    Number.isFinite(usedGb) && Number.isFinite(totalGb)
      ? `App-observed memory: ${formatGb(usedGb)} of ${formatGb(totalGb)}. Process tree RSS ${
          Number.isFinite(processTreeGb) ? formatGb(processTreeGb) : "unknown"
        }.${backendDetail}`
      : "App memory unavailable";
  field("settingsMemory").textContent =
    Number.isFinite(usedGb) && Number.isFinite(totalGb)
      ? `${formatGb(usedGb)} app-observed of ${formatGb(totalGb)}${peakSuffix}${
          Number.isFinite(backendLatestGb) && backendLatestGb > 0 ? `, MLX latest ${formatGb(backendLatestGb)}` : ""
        }${activeJobs > 0 ? ", active generation" : ""}`
      : "Unknown";
}

async function refreshMemory() {
  try {
    updateMemoryDisplay(await cosmosApi.systemMemory());
  } catch {
    updateMemoryDisplay({ total_gb: null, used_gb: null, used_fraction: 0 });
  }
}

function updateCounters() {
  field("promptCount").textContent = `${field("prompt").value.length} / 2000`;
  field("negativeCount").textContent = `${field("negativePrompt").value.length} / 2000`;
}

function updateGenerationInfo() {
  field("infoSteps").textContent = field("steps").value;
  field("infoGuidance").textContent = field("guidance").value;
  field("infoSeed").textContent = field("seed").value;
  field("infoSize").textContent = `${currentWidth()} x ${currentHeight()}`;
  const apiPort = Number(field("apiPort").value) || 7860;
  field("apiExample").textContent = `curl -X POST http://127.0.0.1:${apiPort}/v1/images/generations \\
  -H 'content-type: application/json' \\
  -d '{"prompt":"A cinematic portrait of a crowned woman wearing a T-shirt reading Local AI is King.","width":${currentWidth()},"height":${currentHeight()},"steps":${Number(field("steps").value)},"guidance":${Number(field("guidance").value)}}'`;
}

function activateSegment(container, button) {
  Array.from(container.querySelectorAll("button")).forEach((item) => item.classList.toggle("active", item === button));
}

function setSize(size, sourceButton = null) {
  if (sourceButton) activateSegment(field("sizePresets"), sourceButton);
  const custom = size === "custom";
  field("customSizeRow").classList.toggle("hidden", !custom);
  if (!custom) {
    const [width, height] = size.split("x").map((value) => Number(value));
    field("width").value = width;
    field("height").value = height;
  }
  updateGenerationInfo();
}

function setAspectRatio(ratio, sourceButton = null) {
  if (sourceButton) activateSegment(field("aspectPresets"), sourceButton);
  if (ratio === "custom") return;
  const [w, h] = ratio.split(":").map((value) => Number(value));
  const shortSide = 1024;
  const width = w >= h ? roundToMultiple((shortSide * w) / h, 16) : shortSide;
  const height = h >= w ? roundToMultiple((shortSide * h) / w, 16) : shortSide;
  field("height").value = height;
  field("width").value = width;
  field("customSizeRow").classList.remove("hidden");
  const customSizeButton = field("sizePresets").querySelector('[data-size="custom"]');
  activateSegment(field("sizePresets"), customSizeButton);
  updateGenerationInfo();
}

function syncSliderAndNumber(rangeId, numberId) {
  const range = field(rangeId);
  const number = field(numberId);
  range.addEventListener("input", () => {
    number.value = range.value;
    updateGenerationInfo();
  });
  number.addEventListener("input", () => {
    range.value = number.value;
    updateGenerationInfo();
  });
}

function setDarkMode(enabled) {
  document.body.classList.toggle("dark", enabled);
  field("darkModeToggle").checked = enabled;
  field("settingsDarkMode").checked = enabled;
}

function switchView(viewName) {
  const view = field(`view-${viewName}`);
  if (!view) return;
  document.querySelectorAll(".view").forEach((item) => item.classList.toggle("active", item === view));
  document.querySelectorAll(".nav-item").forEach((button) => {
    button.classList.toggle("active", button.dataset.view === viewName);
  });
  field("viewTitle").textContent = view.dataset.title || "ImageGen Studio";
  field("viewSubtitle").textContent = view.dataset.subtitle || "";
  if (viewName === "gallery") renderGallery();
  if (viewName === "api") refreshApiStatus();
}

function markServer(kind, text) {
  field("serverStatus").textContent = text;
  field("serverStatus").dataset.kind = kind;
}

function selectImage(item) {
  state.selectedImage = item || null;
  const image = field("selectedImage");
  const empty = field("selectedEmpty");
  if (!item) {
    image.removeAttribute("src");
    empty.classList.remove("hidden");
    field("selectedPreview").classList.remove("has-image");
    field("previewStatus").textContent = "No image yet";
    return;
  }
  image.onload = () => {
    if (image.naturalWidth && image.naturalHeight) {
      field("selectedPreview").style.setProperty("--image-aspect", `${image.naturalWidth} / ${image.naturalHeight}`);
      if (!item.width || !item.height) {
        item.width = image.naturalWidth;
        item.height = image.naturalHeight;
        field("infoSize").textContent = `${item.width} x ${item.height}`;
      }
    }
  };
  image.src = `${imageSrc(item.path)}?t=${Date.now()}`;
  empty.classList.add("hidden");
  field("selectedPreview").classList.add("has-image");
  field("previewStatus").textContent = basename(item.path);
  if (item.steps) field("infoSteps").textContent = item.steps;
  if (item.guidance) field("infoGuidance").textContent = item.guidance;
  if (item.seed !== undefined && item.seed !== null) field("infoSeed").textContent = item.seed;
  if (item.width && item.height) field("infoSize").textContent = `${item.width} x ${item.height}`;
}

function imageButton(item, index, context = "recent") {
  const article = document.createElement("article");
  article.className = `${context}-item image-card`;
  const label = context === "gallery" ? `<span>${basename(item.path)}</span>` : "";
  article.innerHTML = `
    <button class="image-open" type="button">
      <img src="${imageSrc(item.path)}?t=${Date.now()}" alt="">
      ${label}
    </button>
    <button class="tile-menu-button icon-only" type="button" title="Image actions" aria-label="Image actions">${icon("ellipsis", "invert-icon")}</button>
  `;
  article.querySelector(".image-open").addEventListener("click", () => openImageOverlay(item));
  article.querySelector(".tile-menu-button").addEventListener("click", (event) => {
    event.stopPropagation();
    openImageMenu(event.currentTarget, item);
  });
  article.dataset.index = String(index);
  return article;
}

function renderRecent() {
  const strip = field("recentStrip");
  strip.innerHTML = "";
  const items = state.generatedImages.slice(0, 4);
  if (items.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-list";
    empty.textContent = "No generations yet";
    strip.appendChild(empty);
    return;
  }
  items.forEach((item, index) => strip.appendChild(imageButton(item, index, "recent")));
}

function renderGallery() {
  const grid = field("galleryGrid");
  grid.innerHTML = "";
  field("galleryCount").textContent = `${state.generatedImages.length} image${state.generatedImages.length === 1 ? "" : "s"}`;
  if (state.generatedImages.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-list gallery-empty";
    empty.textContent = "No generated outputs found.";
    grid.appendChild(empty);
    return;
  }
  state.generatedImages.forEach((item, index) => grid.appendChild(imageButton(item, index, "gallery")));
}

function paintImages() {
  renderRecent();
  renderGallery();
  selectImage(state.selectedImage || state.generatedImages[0] || null);
}

function addGeneratedImage(path) {
  const payload = state.lastPayload || {};
  const item = {
    path,
    name: basename(path),
    time: new Date(),
    width: payload.width,
    height: payload.height,
    steps: payload.steps,
    guidance: payload.guidance,
    seed: payload.seed
  };
  state.generatedImages = [item, ...state.generatedImages.filter((existing) => existing.path !== path)].slice(0, 60);
  state.selectedImage = item;
  paintImages();
}

async function loadExistingOutputs() {
  try {
    const outputs = await cosmosApi.listOutputs({ limit: 60 });
    state.generatedImages = outputs.map((item) => ({
      path: item.path,
      name: item.name || basename(item.path),
      time: item.mtimeMs ? new Date(item.mtimeMs) : new Date()
    }));
    state.selectedImage = state.generatedImages[0] || null;
    paintImages();
  } catch (error) {
    appendLog(`Could not load existing outputs: ${error.message || String(error)}`, "error");
  }
}

function openImageMenu(button, item) {
  const menu = field("imageActionMenu");
  const rect = button.getBoundingClientRect();
  state.activeMenuItem = item;
  menu.style.top = `${Math.min(window.innerHeight - 150, rect.bottom + 6)}px`;
  menu.style.left = `${Math.min(window.innerWidth - 180, rect.right - 170)}px`;
  menu.classList.remove("hidden");
}

function closeImageMenu() {
  field("imageActionMenu").classList.add("hidden");
  state.activeMenuItem = null;
}

async function copyImagePath(item) {
  if (!item) return;
  await cosmosApi.copyText({ text: item.path });
  appendLog(`Copied image path: ${item.path}`);
}

async function revealImage(item) {
  if (!item) return;
  await cosmosApi.showInFolder({ path: item.path });
}

async function deleteImage(item) {
  if (!item) return;
  const ok = window.confirm(`Move "${basename(item.path)}" to Trash?`);
  if (!ok) return;
  const result = await cosmosApi.deleteImage({ path: item.path });
  if (!result.ok) {
    appendLog(result.error || "Could not delete image.", "error");
    return;
  }
  state.generatedImages = state.generatedImages.filter((existing) => existing.path !== item.path);
  if (state.selectedImage && state.selectedImage.path === item.path) {
    state.selectedImage = state.generatedImages[0] || null;
  }
  closeImageMenu();
  closeImageOverlay();
  paintImages();
  appendLog(`Moved image to Trash: ${item.path}`);
}

function openImageOverlay(item) {
  if (!item) return;
  state.selectedImage = item;
  selectImage(item);
  field("overlayImage").src = `${imageSrc(item.path)}?t=${Date.now()}`;
  field("overlayTitle").textContent = basename(item.path);
  field("overlayMeta").textContent = item.time ? item.time.toLocaleString() : item.path;
  field("imageOverlay").classList.remove("hidden");
}

function closeImageOverlay() {
  field("imageOverlay").classList.add("hidden");
}

async function refreshModelState() {
  const model = await cosmosApi.modelState({ modelPath: DEFAULT_MODEL_PATH });
  field("conversionOverlay").classList.toggle("hidden", Boolean(model.ready));
  field("settingsModelPath").textContent = model.modelPath || DEFAULT_MODEL_PATH;
  field("settingsManifest").textContent = model.manifestExists ? "Found" : "Missing";
  field("settingsVae").textContent = model.vaeExists ? "Found" : "Missing";
  return model;
}

function summarizeStatus(status, model) {
  const missing = (status.dependencies || []).filter((item) => !item.available).map((item) => item.name);
  const conversionFailures = status.conversion_failures || [];
  if (!model.ready) return { kind: "warn", text: "Conversion needed" };
  if (missing.length > 0) return { kind: "warn", text: `Missing ${missing.join(", ")}` };
  if (conversionFailures.length > 0) return { kind: "warn", text: "Setup incomplete" };
  if (status.ready_for_mlx_runtime) return { kind: "good", text: "Online" };
  return { kind: "warn", text: "Ready" };
}

async function checkStatus() {
  appendLog("Checking backend status...");
  try {
    const [status, model, memory] = await Promise.all([cosmosApi.status(), refreshModelState(), cosmosApi.systemMemory()]);
    const summary = summarizeStatus(status, model);
    markServer(summary.kind, summary.text);
    field("settingsBackend").textContent = status.backend_ok ? "OK" : "Unavailable";
    field("settingsPython").textContent = status.python || "Unknown";
    updateMemoryDisplay(memory);
    field("settingsMlxRuntime").textContent = status.ready_for_mlx_runtime ? "Ready" : "Unavailable in this session";
    appendLog(JSON.stringify(status, null, 2));
    await refreshApiStatus();
  } catch (error) {
    markServer("bad", "Error");
    appendLog(error.message || String(error), "error");
  }
}

async function refreshApiStatus() {
  const status = await cosmosApi.apiStatus();
  field("apiBadge").textContent = status.running ? "Healthy" : "Stopped";
  field("apiBadge").dataset.kind = status.running ? "good" : "neutral";
  field("apiSideStatus").textContent = status.running ? "Active" : "Inactive";
  field("apiSideStatus").dataset.kind = status.running ? "good" : "neutral";
  field("apiStatusText").textContent = status.running ? status.url : "Stopped";
  field("toggleApi").textContent = status.running ? "Stop API" : "Start API";
  field("apiPort").disabled = status.running;
  updateGenerationInfo();
  return status;
}

function startConversion() {
  field("conversionOverlay").classList.remove("hidden");
  field("startConversion").disabled = true;
  field("conversionProgress").classList.add("indeterminate");
  field("conversionStatus").textContent = "Starting Q8 conversion...";
  field("conversionLog").textContent = "";
  cosmosApi.convert({
    modelId: "nvidia/Cosmos3-Super-Text2Image",
    outputDir: DEFAULT_MODEL_PATH,
    bits: 8,
    groupSize: 64,
    includeVae: true
  });
}

function initEvents() {
  document.querySelectorAll(".nav-item").forEach((button) => {
    button.addEventListener("click", () => switchView(button.dataset.view));
  });
  document.querySelectorAll("[data-view-jump]").forEach((button) => {
    button.addEventListener("click", () => switchView(button.dataset.viewJump));
  });

  field("prompt").addEventListener("input", updateCounters);
  field("negativePrompt").addEventListener("input", updateCounters);
  field("clearPrompt").addEventListener("click", () => {
    field("prompt").value = "";
    updateCounters();
  });

  syncSliderAndNumber("stepsRange", "steps");
  syncSliderAndNumber("guidanceRange", "guidance");
  field("seed").addEventListener("input", updateGenerationInfo);
  field("width").addEventListener("input", updateGenerationInfo);
  field("height").addEventListener("input", updateGenerationInfo);
  field("apiPort").addEventListener("input", updateGenerationInfo);

  field("randomSeed").addEventListener("click", () => {
    field("seed").value = Math.floor(Math.random() * 2147483647);
    updateGenerationInfo();
  });

  field("sizePresets").querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", () => setSize(button.dataset.size, button));
  });
  field("aspectPresets").querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", () => setAspectRatio(button.dataset.ratio, button));
  });

  field("darkModeToggle").addEventListener("change", () => setDarkMode(field("darkModeToggle").checked));
  field("settingsDarkMode").addEventListener("change", () => setDarkMode(field("settingsDarkMode").checked));
  field("settingsDefaultWidth").addEventListener("input", () => {
    field("width").value = field("settingsDefaultWidth").value;
    setSize("custom", field("sizePresets").querySelector('[data-size="custom"]'));
  });
  field("settingsDefaultHeight").addEventListener("input", () => {
    field("height").value = field("settingsDefaultHeight").value;
    setSize("custom", field("sizePresets").querySelector('[data-size="custom"]'));
  });

  field("toggleLog").addEventListener("click", () => {
    field("logPanel").classList.toggle("hidden");
  });
  field("clearLog").addEventListener("click", (event) => {
    event.preventDefault();
    field("log").textContent = "";
  });
  field("closeLogPanel").addEventListener("click", () => {
    field("logPanel").classList.add("hidden");
  });

  field("toggleApi").addEventListener("click", async () => {
    field("toggleApi").disabled = true;
    try {
      const status = await cosmosApi.apiStatus();
      if (status.running) {
        await cosmosApi.stopApi();
        appendLog("API server stopped.");
      } else {
        const started = await cosmosApi.startApi({ port: Number(field("apiPort").value) || 7860 });
        appendLog(`API server started at ${started.url}.`);
      }
    } catch (error) {
      appendLog(error.message || String(error), "error");
    } finally {
      field("toggleApi").disabled = false;
      await refreshApiStatus();
    }
  });

  field("copyApiExample").addEventListener("click", async () => {
    await cosmosApi.copyText({ text: field("apiExample").textContent });
    appendLog("Copied API example.");
  });
  field("refreshGallery").addEventListener("click", loadExistingOutputs);
  field("openOutputsFolder").addEventListener("click", () => cosmosApi.showOutputs());

  field("revealSelected").addEventListener("click", () => revealImage(state.selectedImage));
  field("copySelectedPath").addEventListener("click", () => copyImagePath(state.selectedImage));
  field("selectedPreview").addEventListener("click", () => openImageOverlay(state.selectedImage));
  field("selectedPreview").addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      openImageOverlay(state.selectedImage);
    }
  });
  field("deleteSelected").addEventListener("click", () => deleteImage(state.selectedImage));
  field("selectedMenuButton").addEventListener("click", (event) => {
    event.stopPropagation();
    if (state.selectedImage) openImageMenu(event.currentTarget, state.selectedImage);
  });
  field("closeImageOverlay").addEventListener("click", closeImageOverlay);
  field("imageOverlay").addEventListener("click", (event) => {
    if (event.target === field("imageOverlay")) closeImageOverlay();
  });
  field("overlayReveal").addEventListener("click", () => revealImage(state.selectedImage));
  field("overlayCopy").addEventListener("click", () => copyImagePath(state.selectedImage));
  field("overlayDelete").addEventListener("click", () => deleteImage(state.selectedImage));

  field("imageActionMenu").addEventListener("click", async (event) => {
    const actionButton = event.target.closest("button[data-action]");
    const action = actionButton?.dataset.action;
    if (!action || !state.activeMenuItem) return;
    if (action === "preview") openImageOverlay(state.activeMenuItem);
    if (action === "copy") await copyImagePath(state.activeMenuItem);
    if (action === "reveal") await revealImage(state.activeMenuItem);
    if (action === "delete") await deleteImage(state.activeMenuItem);
    closeImageMenu();
  });
  document.addEventListener("click", (event) => {
    if (!field("imageActionMenu").contains(event.target)) closeImageMenu();
  });

  field("startConversion").addEventListener("click", startConversion);
  field("startConversionFromSettings").addEventListener("click", startConversion);

  field("generateForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    const model = await refreshModelState();
    if (!model.ready) {
      field("conversionOverlay").classList.remove("hidden");
      return;
    }
    const payload = {
      width: currentWidth(),
      height: currentHeight(),
    };
    const rawPrompt = field("prompt").value.trim();
    const generationPrompt = promptForGeneration(rawPrompt, payload.width, payload.height);
    Object.assign(payload, {
      modelPath: DEFAULT_MODEL_PATH,
      prompt: generationPrompt,
      rawPrompt,
      structuredPrompt: generationPrompt !== rawPrompt,
      negativePrompt: field("negativePrompt").value.trim() || DEFAULT_NEGATIVE_PROMPT,
      outputPath: uniqueOutputPath(),
      steps: Number(field("steps").value),
      guidance: Number(field("guidance").value),
      seed: Number(field("seed").value),
      cacheQweights: field("cacheQweights").checked,
      layerCount: field("layerCount").value.trim() === "" ? null : Number(field("layerCount").value)
    });
    if (!rawPrompt) {
      appendLog("Prompt is required.", "error");
      return;
    }
    field("outputPath").value = payload.outputPath;
    state.lastPayload = payload;
    setProgress(0, "Queued", `Starting ${payload.width}x${payload.height}, ${payload.steps} steps, guidance ${payload.guidance}.`);
    field("previewStatus").textContent = "Generation running...";
    appendLog(`Starting image generation: ${payload.width}x${payload.height}, ${payload.steps} steps, guidance ${payload.guidance}.`);
    if (payload.structuredPrompt) appendLog("Using structured Cosmos JSON prompt.");
    cosmosApi.generate(payload);
  });
}

cosmosApi.onConvertEvent(async (message) => {
  if (message.type === "progress") {
    const line = `${message.stage}: ${message.message}`;
    field("conversionStatus").textContent = line;
    appendConversionLog(line);
  } else if (message.type === "done") {
    field("startConversion").disabled = false;
    field("conversionProgress").classList.remove("indeterminate");
    field("conversionProgress").style.width = message.ok ? "100%" : "0%";
    field("conversionStatus").textContent = message.ok ? "Conversion complete." : `Conversion failed with code ${message.code}.`;
    appendConversionLog(`Conversion process exited with code ${message.code}.`, message.ok ? "info" : "error");
    await checkStatus();
  } else {
    appendConversionLog(message.message || JSON.stringify(message), message.level || "info");
  }
});

cosmosApi.onGenerateEvent((message) => {
  if (message.memory) refreshMemory();
  if (message.type === "image") {
    addGeneratedImage(message.path);
    setProgress(100, "Saved", message.path);
    appendLog(`Image saved: ${message.path}`);
  } else if (message.type === "progress" && message.stage === "denoise") {
    field("queueStatus").textContent = "1 / 1";
    field("queueStatus").dataset.kind = "good";
    setProgress(0, "Generating", "Loading weights and warming the first step.");
    appendLog(`${message.stage}: ${message.message}`);
  } else if (message.type === "progress" && message.stage === "denoise_step") {
    const percent = (Number(message.progress) || 0) * 100;
    if (message.warmup) {
      setProgress(percent, "Generating", `Step ${message.index}/${message.total}; ETA starts after warmup.`);
    } else {
      setProgress(
        percent,
        "Generating",
        `Step ${message.index}/${message.total}; step ${formatSeconds(message.step_seconds)}; ETA ${formatSeconds(message.eta_seconds)}.`
      );
    }
    appendLog(message.message || JSON.stringify(message));
  } else if (message.type === "progress") {
    appendLog(`${message.stage}: ${message.message}`);
  } else if (message.type === "done") {
    field("queueStatus").textContent = "0 / 1";
    field("queueStatus").dataset.kind = "neutral";
    appendLog(`Generation process exited with code ${message.code}.`, message.ok ? "info" : "error");
    if (!message.ok) setProgress(0, "Failed", "Generation process exited with an error.");
    refreshMemory();
  } else {
    appendLog(message.message || JSON.stringify(message), message.level || "info");
  }
});

initEvents();
updateCounters();
updateGenerationInfo();
renderRecent();
setProgress(0, "Idle", "Ready for a generation run.");
field("queueStatus").dataset.kind = "neutral";
loadExistingOutputs();
refreshMemory();
setInterval(refreshMemory, 5000);
checkStatus();
