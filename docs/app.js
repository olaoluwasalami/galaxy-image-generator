(() => {
  "use strict";
  const el = id => document.getElementById(id);
  let busy = false;
  let loaded = false;
  const randomSeed = () => crypto.getRandomValues(new Uint32Array(1))[0];
  const status = (title, body, type = "") => {
    el("status").className = `status ${type}`;
    el("status-title").textContent = title;
    el("status-text").textContent = body;
  };

  async function initialize() {
    try {
      const backend = await GalaxyModel.load();
      loaded = true;
      el("backend").textContent = backend === "webgl" ? "WebGL" : "CPU";
      el("generate").disabled = false;
      el("generate").textContent = "Generate galaxies";
      status("Model ready", backend === "webgl" ? "Accelerated browser inference." : "CPU mode. Generation may take longer.", "ready");
    } catch (err) {
      console.error(err);
      el("generate").disabled = false;
      el("generate").textContent = "Retry model loading";
      status("Model loading failed", err.message || "Check your connection and try again.", "error");
    }
  }

  el("randomize").addEventListener("click", () => { el("seed").value = String(randomSeed()); });
  el("form").addEventListener("submit", async event => {
    event.preventDefault();
    if (busy) return;
    if (!loaded) {
      el("generate").disabled = true;
      el("generate").textContent = "Loading model…";
      await initialize();
      return;
    }
    const count = Number(el("count").value);
    let seed = el("seed").value === "" ? randomSeed() : Number(el("seed").value);
    if (!Number.isInteger(seed) || seed < 0 || seed > 4294967295 || !Number.isInteger(count) || count < 1 || count > 4) {
      status("Invalid settings", "Enter a whole number seed from 0 to 4294967295 and 1–4 images.", "error");
      return;
    }
    busy = true;
    el("generate").disabled = true;
    el("randomize").disabled = true;
    el("count").disabled = true;
    el("seed").disabled = true;
    el("generate").textContent = "Generating…";
    const sample = GalaxyModel.normalSampler(seed);
    const next = document.createDocumentFragment();
    try {
      for (let i = 1; i <= count; i++) {
        status("Generating images", `Processing galaxy ${i} of ${count} · seed ${seed}`);
        await new Promise(requestAnimationFrame);
        const data = await GalaxyModel.imageData(sample());
        const canvas = document.createElement("canvas");
        canvas.width = canvas.height = 256;
        canvas.setAttribute("aria-label", `Generated galaxy ${i}`);
        canvas.getContext("2d").putImageData(data, 0, 0);
        const figure = document.createElement("figure");
        const caption = document.createElement("figcaption");
        const label = document.createElement("span");
        label.textContent = `Galaxy ${String(i).padStart(2, "0")}`;
        const link = document.createElement("a");
        link.className = "download";
        link.textContent = "PNG ↓";
        link.download = `galaxy-${seed}-${String(i).padStart(2, "0")}.png`;
        link.href = canvas.toDataURL("image/png");
        caption.append(label, link);
        figure.append(canvas, caption);
        next.append(figure);
        await new Promise(requestAnimationFrame);
      }
      el("gallery").replaceChildren(next);
      el("results-title").textContent = "Generated galaxies";
      el("results-subtitle").textContent = `Seed ${seed} · 256 × 256 RGB`;
      el("results-count").textContent = `${count} ${count === 1 ? "image" : "images"}`;
      status("Generation complete", `Seed used: ${seed}. Download your PNG images from the gallery.`, "ready");
    } catch (err) {
      console.error(err);
      status("Generation failed", err.message || "Try a different browser or reduce the number of images.", "error");
    } finally {
      busy = false;
      el("generate").disabled = false;
      el("randomize").disabled = false;
      el("count").disabled = false;
      el("seed").disabled = false;
      el("generate").textContent = "Generate galaxies";
    }
  });
  initialize();
})();
