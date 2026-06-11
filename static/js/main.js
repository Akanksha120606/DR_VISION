let fundusFile = null;
let octFile    = null;

const DR_INFO = {
  No_DR:{
    icon:"✅", name:"No Diabetic Retinopathy",
    stage:"Stage 0 — No DR", cls:"no-dr",
    status:"NO DR DETECTED", statusColor:"#10b981"
  },
  Mild:{
    icon:"🟡", name:"Mild Diabetic Retinopathy",
    stage:"Stage 1 — Mild DR", cls:"mild",
    status:"MILD DR PRESENT", statusColor:"#eab308"
  },
  Moderate:{
    icon:"🟠", name:"Moderate Diabetic Retinopathy",
    stage:"Stage 2 — Moderate DR", cls:"moderate",
    status:"MODERATE DR PRESENT", statusColor:"#f97316"
  },
  Severe:{
    icon:"🔴", name:"Severe Diabetic Retinopathy",
    stage:"Stage 3 — Severe DR", cls:"severe",
    status:"SEVERE DR PRESENT", statusColor:"#ef4444"
  },
  Proliferate_DR:{
    icon:"🚨", name:"Proliferative Diabetic Retinopathy",
    stage:"Stage 4 — Proliferative DR", cls:"proliferate",
    status:"CRITICAL — PDR PRESENT", statusColor:"#a855f7"
  }
};

const PROB_COLORS = {
  No_DR:"#10b981", Mild:"#eab308",
  Moderate:"#f97316", Severe:"#ef4444",
  Proliferate_DR:"#a855f7"
};

const STEPS = [
  "Loading fundus and OCT images...",
  "Preprocessing retinal images to 224×224...",
  "Extracting fundus features — EfficientNet-B4...",
  "Extracting OCT features — EfficientNet-B4...",
  "Applying cross-attention fusion (8 heads)...",
  "Running future risk prediction head...",
  "Running time-to-DR prediction head...",
  "Generating Fundus GradCAM heatmap...",
  "Generating OCT GradCAM heatmap...",
  "Compiling medical report..."
];

// Health check on load
window.addEventListener("load", async () => {
  const id = "DRV-" + Date.now().toString().slice(-8);
  setText("reportId", id);
  try {
    const res = await fetch("/health");
    await res.json();
    const b = document.getElementById("statusBadge");
    b.textContent = "🟢 API Online | 97.97%";
    b.classList.add("online");
  } catch {
    document.getElementById("statusBadge").textContent =
      "🔴 API Offline";
  }
});

function setText(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
}

function setImg(id, b64) {
  const el = document.getElementById(id);
  if (el) el.src = "data:image/png;base64," + b64;
}

function show(id) {
  const el = document.getElementById(id);
  if (el) el.style.display = "block";
}

function hide(id) {
  const el = document.getElementById(id);
  if (el) el.style.display = "none";
}

// File upload handler
function handleFile(event, type) {
  const file = event.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (e) => {
    if (type === "fundus") {
      fundusFile = file;
      document.getElementById("fundusImg").src =
        e.target.result;
      show("fundusPreview");
      hide("fundusBody");
      document.getElementById("fundusBox")
              .classList.add("done");
    } else {
      octFile = file;
      document.getElementById("octImg").src =
        e.target.result;
      show("octPreview");
      hide("octBody");
      document.getElementById("octBox")
              .classList.add("done");
    }
    updateBtn();
  };
  reader.readAsDataURL(file);
}

function updateBtn() {
  const btn  = document.getElementById("analyzeBtn");
  const note = document.getElementById("analyzeNote");
  if (fundusFile && octFile) {
    btn.disabled     = false;
    note.textContent =
      "✅ Both images ready — click to generate report";
    note.style.color = "#10b981";
  } else if (fundusFile) {
    note.textContent = "⚠️ Please upload OCT scan";
    note.style.color = "#f59e0b";
  } else if (octFile) {
    note.textContent = "⚠️ Please upload Fundus image";
    note.style.color = "#f59e0b";
  } else {
    note.textContent = "Upload both images to generate report";
    note.style.color = "#94a3b8";
  }
}

// Analyze
async function analyze() {
  if (!fundusFile || !octFile) return;

  // Confirm correct upload
  const ok = confirm(
    "⚠️ Please confirm before analyzing:\n\n" +
    "LEFT box  = Fundus (color retinal photo)\n" +
    "RIGHT box = OCT scan (cross-section scan)\n\n" +
    "Are both images uploaded correctly?"
  );
  if (!ok) return;

  hide("uploadSection");
  show("loadingSection");
  hide("reportSection");

  const log = document.getElementById("loadingLog");
  log.innerHTML = "";
  let s = 0;
  const timer = setInterval(() => {
    if (s < STEPS.length) {
      document.getElementById("loadingStep").textContent =
        STEPS[s];
      const d = document.createElement("div");
      d.className   = "log-item";
      d.textContent = "✓ " + STEPS[s];
      log.appendChild(d);
      s++;
    }
  }, 450);

  try {
    const fd = new FormData();
    fd.append("fundus", fundusFile);
    fd.append("oct",    octFile);

    const res = await fetch("/predict",
      { method:"POST", body:fd });
    clearInterval(timer);

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || "Server error");
    }
    const data = await res.json();
    if (data.error) throw new Error(data.error);

    hide("loadingSection");
    buildReport(data);

  } catch (err) {
    clearInterval(timer);
    hide("loadingSection");
    show("uploadSection");
    alert("❌ Error: " + err.message);
  }
}

// Build Report
function buildReport(r) {
  const info = DR_INFO[r.dr_label];
  const isNoDR = r.dr_label === "No_DR";

  // Date
  const now = new Date();
  setText("reportDate",
    now.toLocaleDateString('en-IN', {
      day:'2-digit', month:'long', year:'numeric',
      hour:'2-digit', minute:'2-digit'
    })
  );

  // Diagnosis
  const block = document.getElementById("diagBlock");
  block.className = "diag-block " + info.cls;
  setText("diagName",  info.name);
  setText("diagStage", info.stage);
  setText("diagConf",  r.confidence + "%");
  setText("diagIcon",  info.icon);
  const statusEl = document.getElementById("diagStatus");
  statusEl.textContent = info.status;
  statusEl.style.color = info.statusColor;

  // Metrics
  setText("mRisk",     r.risk_score + "%");
  setText("mRiskLvl",  r.future.risk_level);
  setText("mTimeline", r.future.timeline);
  setText("mStage",    info.stage);
  setText("mCheckup",  r.future.next_checkup);

  // ── 4 Images ─────────────────────────────────────────
  // Original fundus
  setImg("rFundus",   r.original);
  // Original OCT
  setImg("rOCT",      r.oct_image);
  // Fundus GradCAM heatmap
  setImg("rFundusHeatmap", r.fundus_heatmap);
  // OCT GradCAM heatmap
  setImg("rOCTHeatmap",    r.oct_heatmap);

  // Heatmap labels
  if (isNoDR) {
    setText("heatHdr1", "FUNDUS — FUTURE RISK AREAS");
    setText("heatNote1",
      "🔴 Red = retinal surface areas vulnerable to future DR");
    setText("heatHdr2", "OCT — FUTURE RISK LAYERS");
    setText("heatNote2",
      "🔴 Red = retinal layers at risk of future DR changes");
    setText("fundusFinding",
      "No visible DR lesions currently detected");
    setText("legendDesc",
      "Heatmap shows predicted future risk regions on both scans");
  } else {
    setText("heatHdr1", "FUNDUS — AFFECTED DR REGIONS");
    setText("heatNote1",
      "🔴 Red = current DR lesion areas on retinal surface");
    setText("heatHdr2", "OCT — AFFECTED RETINAL LAYERS");
    setText("heatNote2",
      "🔴 Red = structurally damaged retinal layers by DR");
    setText("fundusFinding",
      r.dr_label + " stage — lesions detected on retina");
    setText("legendDesc",
      "Heatmap shows current DR affected regions on both scans");
  }

  // Gauge
  setTimeout(() => {
    document.getElementById("gaugeNeedle").style.left =
      r.risk_score + "%";
  }, 400);
  setText("gaugeReading",
    "Risk Score: " + r.risk_score +
    "% — " + r.future.risk_level);

  // Prediction
  setText("pRisk",      r.future.risk_level);
  setText("pTimeline",  r.future.timeline);
  setText("pAction",    r.future.urgency);
  setText("pCheckup",   r.future.next_checkup);
  setText("predSummary", r.future.message);

  // Probabilities
  let probHTML = "";
  Object.entries(r.probs).forEach(([cls, pct]) => {
    probHTML += `
      <div class="prob-row">
        <div class="prob-hdr">
          <span class="prob-cls">${cls}</span>
          <span class="prob-pct">${pct}%</span>
        </div>
        <div class="prob-bg">
          <div class="prob-fill"
               style="background:${PROB_COLORS[cls]}"
               data-w="${pct}">
          </div>
        </div>
      </div>`;
  });
  document.getElementById("probWrap").innerHTML = probHTML;
  setTimeout(() => {
    document.querySelectorAll(".prob-fill").forEach(b => {
      b.style.width = b.dataset.w + "%";
    });
  }, 500);

  // Precautions
  let precHTML = "";
  r.precautions.forEach((p, i) => {
    precHTML += `
      <div class="prec-item">
        <div class="prec-num">${i+1}</div>
        <div class="prec-text">${p}</div>
      </div>`;
  });
  document.getElementById("precGrid").innerHTML = precHTML;

  // Show report
  show("reportSection");
  document.getElementById("reportSection")
    .scrollIntoView({ behavior:"smooth" });
}

// Reset
function resetApp() {
  fundusFile = null;
  octFile    = null;

  ["fundusInput","octInput"].forEach(id => {
    document.getElementById(id).value = "";
  });
  ["fundusPreview","octPreview"].forEach(id => hide(id));
  ["fundusBody","octBody"].forEach(id => show(id));
  ["fundusBox","octBox"].forEach(id => {
    document.getElementById(id).classList.remove("done");
  });

  document.getElementById("analyzeBtn").disabled = true;
  const needle = document.getElementById("gaugeNeedle");
  if (needle) needle.style.left = "0%";

  show("uploadSection");
  hide("reportSection");
  hide("loadingSection");

  updateBtn();
  window.scrollTo({ top:0, behavior:"smooth" });
}