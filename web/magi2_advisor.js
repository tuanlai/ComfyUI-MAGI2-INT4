import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// TARA-H3 / H3-Hourglass palette matching web/magi2_monitor.js
const C = {
  bg: "#0b1020",
  panel: "#111a31",
  border: "#293854",
  text: "#e6edf7",
  muted: "#8ea0bd",
  teal: "#4fe3ce",
  cyan: "#5fc3f0",
  indigo: "#7f93ff",
  amber: "#ff9a6b",
};

function makeStyle() {
  if (document.getElementById("magi2-advisor-style")) return;
  const st = document.createElement("style");
  st.id = "magi2-advisor-style";
  st.textContent = `
    .m2a-card {
      background: ${C.bg};
      border: 1px solid ${C.border};
      border-radius: 10px;
      padding: 10px 11px;
      color: ${C.text};
      font: 11.5px/1.38 ui-sans-serif, system-ui, -apple-system, sans-serif;
      box-sizing: border-box;
      width: 100%;
    }
    .m2a-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 8px; }
    .m2a-title { font-weight: 700; letter-spacing: 0.04em; font-size: 11px; color: ${C.cyan}; text-transform: uppercase; }
    .m2a-pill { font-size: 10px; font-weight: 700; padding: 2px 7px; border-radius: 999px; border: 1px solid ${C.border}; background: ${C.panel}; white-space: nowrap; }
    .m2a-pill.ram { color: ${C.teal}; border-color: rgba(79,227,206,0.45); }
    .m2a-pill.hyb { color: ${C.cyan}; border-color: rgba(95,195,240,0.45); }
    .m2a-pill.str { color: ${C.amber}; border-color: rgba(255,154,107,0.45); }
    .m2a-hw { background: ${C.panel}; border: 1px solid ${C.border}; border-radius: 7px; padding: 6px 8px; margin-bottom: 7px; color: ${C.muted}; font-size: 11px; }
    .m2a-hw b { color: ${C.text}; font-weight: 600; }
    .m2a-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; margin-bottom: 7px; }
    .m2a-kv { background: ${C.panel}; border: 1px solid ${C.border}; border-radius: 6px; padding: 4px 7px; }
    .m2a-kv .k { font-size: 9.5px; color: ${C.muted}; text-transform: uppercase; letter-spacing: 0.04em; }
    .m2a-kv .v { font-size: 11.5px; font-weight: 600; color: ${C.text}; margin-top: 1px; }
    .m2a-cmd { font: 10.5px/1.3 ui-monospace, SFMono-Regular, Menlo, monospace; background: #070b16; border: 1px solid ${C.border}; border-radius: 6px; padding: 5px 7px; color: ${C.teal}; word-break: break-all; margin-bottom: 7px; }
    .m2a-warn { background: rgba(255,154,107,0.10); border: 1px solid rgba(255,154,107,0.40); color: #ffd4bf; border-radius: 6px; padding: 5px 7px; font-size: 10.5px; margin-bottom: 7px; }
    .m2a-actions { display: flex; gap: 6px; align-items: center; }
    .m2a-btn { flex: 1; border: 1px solid ${C.border}; border-radius: 6px; padding: 6px 8px; cursor: pointer; font-weight: 600; font-size: 11px; color: ${C.bg}; background: linear-gradient(90deg, ${C.teal}, ${C.cyan}); }
    .m2a-btn.sec { flex: 0 0 auto; color: ${C.text}; background: ${C.panel}; }
    .m2a-btn:hover { filter: brightness(1.08); }
    .m2a-status { margin-top: 5px; font-size: 10px; color: ${C.muted}; min-height: 13px; }
  `;
  document.head.appendChild(st);
}

function setWidget(node, name, value) {
  if (!node?.widgets || value === undefined || value === null) return false;
  const w = node.widgets.find((item) => item.name === name);
  if (!w) return false;
  if (w.options?.values && !w.options.values.includes(value)) return false;
  w.value = value;
  if (typeof w.callback === "function") {
    try { w.callback(value); } catch (_) { /* ignore widget callback errors */ }
  }
  return true;
}

// Few steps only work with a distillation LoRA, so follow the model wire back to look for one.
function hasLora(node) {
  let cur = node;
  for (let i = 0; cur && i < 12; i++) {
    const slot = cur.inputs?.findIndex((x) => x.name === "model") ?? -1;
    cur = slot >= 0 ? cur.getInputNode?.(slot) : null;
    if (cur?.type === "MAGI2W4A8LoadLoRA" && cur.mode !== 2 && cur.mode !== 4) return true;
  }
  return false;
}

function applyRecommendationToGraph(rec) {
  const nodes = app?.graph?._nodes || [];
  let touched = 0;
  for (const n of nodes) {
    let changed = false;
    if (n.type === "MAGI2LoadModel") {
      changed = setWidget(n, "ram_gb", rec.ram_gb) || changed;
      changed = setWidget(n, "vram_preset", rec.vram_preset) || changed;
      changed = setWidget(n, "vram_cache_gb", rec.vram_cache_gb) || changed;
      changed = setWidget(n, "experts_per_batch", rec.experts_per_batch) || changed;
      changed = setWidget(n, "token_chunk", rec.token_chunk) || changed;
      changed = setWidget(n, "prefetch", rec.prefetch) || changed;
      changed = setWidget(n, "fast_grouped_mm", rec.fast_grouped_mm) || changed;
      changed = setWidget(n, "direct_io", rec.direct_io) || changed;
    } else if (n.type === "MAGI2EmptyLatent") {
      changed = setWidget(n, "width", rec.width) || changed;
      changed = setWidget(n, "height", rec.height) || changed;
    } else if (n.type === "MAGI2Sampler") {
      changed = setWidget(n, "steps", hasLora(n) ? rec.steps : 16) || changed;
      changed = setWidget(n, "attention_backend", rec.attention_backend) || changed;
      changed = setWidget(n, "video_shift", rec.video_shift) || changed;
      changed = setWidget(n, "audio_shift", rec.audio_shift) || changed;
    } else if (["MAGI2Decode", "MAGI2W4A8Decode", "MAGI2W4A8DecodeBatch"].includes(n.type)) {
      changed = setWidget(n, "tile_size", rec.tile_size) || changed;
    } else if (n.type === "MAGI2W4A8BlockSwap") {
      changed = setWidget(n, "vram_preset", rec.vram_preset) || changed;
      changed = setWidget(n, "ram_cache_gb", rec.ram_gb) || changed;
      changed = setWidget(n, "vram_cache_gb", rec.vram_cache_gb) || changed;
      changed = setWidget(n, "experts_per_batch", rec.experts_per_batch) || changed;
      changed = setWidget(n, "token_chunk", rec.token_chunk) || changed;
      changed = setWidget(n, "prefetch", rec.prefetch) || changed;
      changed = setWidget(n, "fast_grouped_mm", rec.fast_grouped_mm) || changed;
      changed = setWidget(n, "direct_io", rec.direct_io) || changed;
    } else if (n.type === "MAGI2W4A8Sampler") {
      changed = setWidget(n, "width", rec.width) || changed;
      changed = setWidget(n, "height", rec.height) || changed;
      changed = setWidget(n, "steps", hasLora(n) ? rec.steps : 16) || changed;
      changed = setWidget(n, "attention_backend", rec.attention_backend) || changed;
      changed = setWidget(n, "video_shift", rec.video_shift) || changed;
      changed = setWidget(n, "audio_shift", rec.audio_shift) || changed;
    }
    if (changed) {
      touched += 1;
      n.setDirtyCanvas?.(true, true);
    }
  }
  app.graph?.setDirtyCanvas?.(true, true);
  return touched;
}

app.registerExtension({
  name: "magi2.hardware_advisor",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "MAGI2HardwareAdvisor") return;
    makeStyle();

    const origCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function (...args) {
      const res = origCreated?.apply(this, args);
      const node = this;
      let latestRec = null;

      const root = document.createElement("div");
      root.className = "m2a-card";
      root.innerHTML = `
        <div class="m2a-top">
          <div class="m2a-title">MAGI-2 · Hardware Advisor</div>
          <div class="m2a-pill hyb" data-role="pill">Detecting…</div>
        </div>
        <div class="m2a-hw" data-role="hw">Scanning GPU, RAM, disk, and models…</div>
        <div class="m2a-grid" data-role="grid"></div>
        <div class="m2a-cmd" data-role="cmd"></div>
        <div class="m2a-warn" data-role="warn" style="display:none"></div>
        <div class="m2a-actions">
          <button class="m2a-btn" data-role="apply" type="button">Apply to MAGI-2 Nodes</button>
          <button class="m2a-btn sec" data-role="refresh" type="button">Refresh</button>
        </div>
        <div class="m2a-status" data-role="status"></div>
      `;

      const elPill = root.querySelector('[data-role="pill"]');
      const elHw = root.querySelector('[data-role="hw"]');
      const elGrid = root.querySelector('[data-role="grid"]');
      const elCmd = root.querySelector('[data-role="cmd"]');
      const elWarn = root.querySelector('[data-role="warn"]');
      const elStatus = root.querySelector('[data-role="status"]');

      const getVal = (name, fallback) => {
        const w = node.widgets?.find((x) => x.name === name);
        return w ? w.value : fallback;
      };

      const render = (data) => {
        const hw = data.hardware || {};
        const rec = data.recommendation || {};
        latestRec = rec;

        elPill.textContent = rec.storage_mode || "—";
        elPill.className = "m2a-pill " + (rec.storage_short === "ALL_RAM" ? "ram" : rec.storage_short === "HYBRID" ? "hyb" : "str");

        const badge = rec.model_installed ? "Installed" : "Not downloaded";
        elHw.innerHTML =
          `<b>${hw.gpu_name || "GPU"}</b> · <b>${hw.vram_gb ?? 0} GiB</b> VRAM | ` +
          `<b>${hw.ram_total_gb ?? 0} GiB</b> RAM | <b>${hw.disk_free_gb ?? 0} GiB</b> free<br>` +
          `Quant: <b>${rec.quant_label || "—"}</b> (${badge})`;

        const kvs = [
          ["ram_gb", `${rec.ram_gb ?? 0} GiB`],
          ["vram_preset", rec.vram_preset === "Manual" ? `Manual (${rec.vram_cache_gb}G)` : rec.vram_preset],
          ["attention", rec.attention_backend || "Default"],
          ["tile_size", (rec.tile_size ?? -1) < 0 ? "automatic" : String(rec.tile_size)],
          ["resolution", `${rec.width}×${rec.height}`],
          ["steps", `${rec.steps} with LoRA, 16 without`],
        ];
        elGrid.innerHTML = kvs.map(([k, v]) => `<div class="m2a-kv"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");
        elCmd.textContent = rec.download_cmd || "";

        if (rec.warnings?.length) {
          elWarn.style.display = "block";
          elWarn.innerHTML = rec.warnings.map((w) => `• ${w}`).join("<br>");
        } else {
          elWarn.style.display = "none";
          elWarn.textContent = "";
        }
        node.setSize([Math.max(node.size[0] || 380, 380), Math.max(node.size[1] || 420, 420)]);
        node.setDirtyCanvas?.(true, true);
      };

      const fetchAdvice = async () => {
        elStatus.textContent = "Checking hardware…";
        const qs = new URLSearchParams({
          goal: String(getVal("goal", "Balanced (Recommended)")),
          model_choice: String(getVal("model_choice", "Auto (Recommend Best)")),
          override_vram_gb: String(getVal("override_vram_gb", 0)),
          override_ram_gb: String(getVal("override_ram_gb", 0)),
        });
        try {
          const resp = await api.fetchApi(`/magi2/hardware_advisor?${qs.toString()}`);
          if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
          render(await resp.json());
          elStatus.textContent = "Updated.";
        } catch (err) {
          elStatus.textContent = `Could not query advisor: ${err}`;
        }
      };

      root.querySelector('[data-role="apply"]').addEventListener("click", () => {
        if (!latestRec) return;
        const count = applyRecommendationToGraph(latestRec);
        elStatus.textContent = count > 0
          ? `Applied recommended settings to ${count} MAGI-2 node(s).`
          : "No MAGI-2 nodes found on the canvas to update.";
      });
      root.querySelector('[data-role="refresh"]').addEventListener("click", fetchAdvice);

      node.addDOMWidget("advisor_panel", "html", root, {
        serialize: false,
        hideOnZoom: false,
      });

      for (const wname of ["goal", "model_choice", "override_vram_gb", "override_ram_gb"]) {
        const w = node.widgets?.find((x) => x.name === wname);
        if (!w) continue;
        const origCb = w.callback;
        w.callback = function (...cbArgs) {
          const r = origCb?.apply(this, cbArgs);
          fetchAdvice();
          return r;
        };
      }

      setTimeout(fetchAdvice, 150);
      return res;
    };
  },
});
