from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms
import timm
import base64
import io
import os
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

app = Flask(__name__)
CORS(app)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Device: {device}")

IMG_SIZE       = 224
DR_CLASS_NAMES = ["No_DR","Mild","Moderate","Severe","Proliferate_DR"]

PRECAUTIONS = {
    "No_DR": [
        "Maintain HbA1c below 7% through diet and medication",
        "Control blood pressure below 130/80 mmHg",
        "Schedule annual comprehensive eye examination",
        "Exercise regularly - minimum 30 minutes daily",
        "Follow healthy diet low in sugar and refined carbs"
    ],
    "Mild": [
        "Strict blood sugar control - check glucose daily",
        "Eye checkup every 6 months without fail",
        "Avoid smoking - it accelerates DR progression",
        "Monitor blood pressure daily",
        "Consult ophthalmologist immediately"
    ],
    "Moderate": [
        "Immediate ophthalmologist visit required",
        "Laser treatment may be recommended by doctor",
        "Strict diabetes management with medication",
        "Eye checkup every 3 months",
        "Avoid strenuous physical activity"
    ],
    "Severe": [
        "Urgent specialist referral - do not delay",
        "Laser photocoagulation treatment likely needed",
        "Anti-VEGF injections may be prescribed",
        "Monthly eye checkups mandatory",
        "Strict bed rest if advised by doctor"
    ],
    "Proliferate_DR": [
        "Emergency ophthalmology treatment required now",
        "Vitrectomy surgery may be necessary",
        "Anti-VEGF therapy to stop abnormal vessel growth",
        "Immediate hospitalization if retinal bleeding occurs",
        "Complete diabetes management overhaul needed"
    ]
}

TIMELINE_MAP = [
    (0.10, "Very Low Risk",  "DR unlikely in next 3+ years",        "#10b981"),
    (0.25, "Low Risk",       "Possible DR in 2-3 years",            "#84cc16"),
    (0.40, "Moderate Risk",  "Possible DR in 12-24 months",         "#f59e0b"),
    (0.55, "High Risk",      "Likely DR in 6-12 months",            "#f97316"),
    (0.70, "Very High Risk", "Likely DR in 3-6 months",             "#ef4444"),
    (1.01, "Critical Risk",  "DR expected within 1-3 months",       "#7c3aed"),
]

# ── Model Classes ─────────────────────────────────────────────
class EfficientNetB4(nn.Module):
    def __init__(self, num_classes, dropout=0.4):
        super().__init__()
        self.backbone = timm.create_model(
            'efficientnet_b4', pretrained=False,
            num_classes=0, global_pool='avg')
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.backbone.num_features, 512),
            nn.BatchNorm1d(512), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
    def forward(self, x):
        return self.classifier(self.backbone(x))

class CrossAttentionFusion(nn.Module):
    def __init__(self, dim=512, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads
        self.scale     = self.head_dim ** -0.5
        self.q_f = nn.Linear(dim, dim)
        self.k_o = nn.Linear(dim, dim)
        self.v_o = nn.Linear(dim, dim)
        self.q_o = nn.Linear(dim, dim)
        self.k_f = nn.Linear(dim, dim)
        self.v_f = nn.Linear(dim, dim)
        self.out_f  = nn.Linear(dim, dim)
        self.out_o  = nn.Linear(dim, dim)
        self.norm_f = nn.LayerNorm(dim)
        self.norm_o = nn.LayerNorm(dim)
        self.drop   = nn.Dropout(0.1)

    def attn(self, q, k, v, B):
        q = q.view(B, self.num_heads, self.head_dim)
        k = k.view(B, self.num_heads, self.head_dim)
        v = v.view(B, self.num_heads, self.head_dim)
        w = torch.einsum('bhd,bhd->bh', q, k) * self.scale
        w = self.drop(F.softmax(w, dim=-1))
        return (w.unsqueeze(-1) * v).view(B, -1)

    def forward(self, f, o):
        B = f.shape[0]
        f_out = self.norm_f(f + self.out_f(
            self.attn(self.q_f(f), self.k_o(o),
                      self.v_o(o), B)))
        o_out = self.norm_o(o + self.out_o(
            self.attn(self.q_o(o), self.k_f(f),
                      self.v_f(f), B)))
        return f_out, o_out

class MultimodalFuturePredictionModel(nn.Module):
    def __init__(self, fundus_model, oct_model):
        super().__init__()
        self.fundus_backbone = fundus_model.backbone
        self.oct_backbone    = oct_model.backbone
        feat_dim = 1792
        self.fundus_proj = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.LayerNorm(512), nn.ReLU(), nn.Dropout(0.2))
        self.oct_proj = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.LayerNorm(512), nn.ReLU(), nn.Dropout(0.2))
        self.cross_attn = CrossAttentionFusion(
            dim=512, num_heads=8)
        self.fusion = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3))
        self.future_risk_head = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.Sigmoid())
        self.time_head = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.Sigmoid())
        self.stage_head = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 5))

    def forward(self, fundus, oct):
        f_feat = self.fundus_backbone(fundus)
        o_feat = self.oct_backbone(oct)
        f_proj = self.fundus_proj(f_feat)
        o_proj = self.oct_proj(o_feat)
        f_attn, o_attn = self.cross_attn(f_proj, o_proj)
        fused  = torch.cat([f_attn, o_attn], dim=1)
        shared = self.fusion(fused)
        return (self.future_risk_head(shared),
                self.time_head(shared),
                self.stage_head(shared))

# ── GradCAM Wrappers ──────────────────────────────────────────
class FundusWrapper(nn.Module):
    """Wrapper for GradCAM on fundus branch"""
    def __init__(self, model, oct_tensor):
        super().__init__()
        self.model      = model
        self.oct_tensor = oct_tensor
    def forward(self, fundus):
        _, _, stage = self.model(fundus, self.oct_tensor)
        return stage

class OCTWrapper(nn.Module):
    """Wrapper for GradCAM on OCT branch"""
    def __init__(self, model, fundus_tensor):
        super().__init__()
        self.model         = model
        self.fundus_tensor = fundus_tensor
    def forward(self, oct):
        _, _, stage = self.model(self.fundus_tensor, oct)
        return stage

# ── Load Model ────────────────────────────────────────────────
print("Loading multimodal model...")
fundus_model = EfficientNetB4(num_classes=5).to(device)
oct_model    = EfficientNetB4(num_classes=3).to(device)
mm_model     = MultimodalFuturePredictionModel(
    fundus_model, oct_model).to(device)
mm_model.load_state_dict(torch.load(
    "models/multimodal_final.pth",
    map_location=device))
mm_model.eval()
print("✅ Multimodal model loaded! (97.97% accuracy)")

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ── Helper Functions ──────────────────────────────────────────
def get_timeline(risk_score):
    for thresh, level, desc, color in TIMELINE_MAP:
        if risk_score <= thresh:
            return level, desc, color
    return "Critical Risk", "Immediate attention required", "#7c3aed"

def get_future_prediction(risk_score, time_score, dr_label):
    risk_pct = risk_score * 100
    time_pct = time_score * 100
    risk_level, timeline_desc, color = get_timeline(risk_score)

    if dr_label == "No_DR":
        if risk_pct < 10:
            message      = ("Your retina shows NO signs of DR. "
                           "Combined fundus and OCT analysis "
                           "indicates very low risk. Maintain "
                           "current healthy lifestyle.")
            urgency      = "Routine annual checkup sufficient."
            next_checkup = "12 months"
        elif risk_pct < 25:
            message      = ("No DR detected. Subtle retinal changes "
                           "suggest low risk. Early lifestyle changes "
                           "can prevent progression.")
            urgency      = "Schedule eye checkup within 6 months."
            next_checkup = "6 months"
        elif risk_pct < 45:
            message      = ("No visible DR but fundus and OCT patterns "
                           "show concerning changes. DR may develop "
                           "within 1-2 years without intervention.")
            urgency      = "Consult ophthalmologist within 1 month."
            next_checkup = "3-4 months"
        elif risk_pct < 65:
            message      = ("Significant retinal changes in both fundus "
                           "and OCT. High probability of DR developing "
                           "within 6-12 months.")
            urgency      = "Urgent ophthalmologist appointment this week."
            next_checkup = "1-2 months"
        else:
            message      = ("Critical pre-DR changes found. DR "
                           "development expected within weeks to months.")
            urgency      = "Emergency ophthalmology appointment TODAY."
            next_checkup = "Immediately"
    else:
        if time_pct < 25:
            progression = "Slow progression — stable with treatment"
            prog_time   = "Unlikely to worsen in next 12 months"
        elif time_pct < 50:
            progression = "Moderate progression — monitor closely"
            prog_time   = "May progress in 6-12 months"
        elif time_pct < 75:
            progression = "Fast progression — immediate treatment needed"
            prog_time   = "Likely to worsen in 3-6 months"
        else:
            progression = "Very fast — emergency care needed"
            prog_time   = "Can worsen severely within weeks"

        message      = (f"DR detected at {dr_label} stage. "
                       f"{progression}.")
        urgency      = prog_time
        next_checkup = "As advised by doctor"
        timeline_desc = prog_time

    return {
        "risk_level":   risk_level,
        "timeline":     timeline_desc,
        "message":      message,
        "urgency":      urgency,
        "next_checkup": next_checkup,
        "color":        color
    }

def image_to_base64(img_array):
    img_pil = Image.fromarray(img_array.astype(np.uint8))
    buffer  = io.BytesIO()
    img_pil.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()

def generate_gradcam(model_wrapper, target_layer,
                     input_tensor, image_np,
                     pred_class, mask_threshold=0.05):
    """Generate masked GradCAM heatmap"""
    cam      = GradCAM(
        model=model_wrapper,
        target_layers=[target_layer])
    gray_cam = cam(
        input_tensor=input_tensor,
        targets=[ClassifierOutputTarget(pred_class)])[0]

    # Mask to image region only
    gray_img = np.mean(image_np, axis=2)
    mask     = gray_img > mask_threshold
    masked   = gray_cam * mask
    if masked.max() > 0:
        masked = masked / masked.max()

    heatmap = show_cam_on_image(
        image_np.astype(np.float32),
        masked, use_rgb=True)
    return heatmap

# ── Routes ────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/health")
def health():
    return jsonify({
        "status":   "running",
        "accuracy": "97.97%",
        "device":   str(device)
    })

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # ── Validate inputs ───────────────────────────────
        if "fundus" not in request.files:
            return jsonify(
                {"error": "Fundus image is required"}), 400
        if "oct" not in request.files:
            return jsonify(
                {"error": "OCT scan image is required"}), 400

        fundus_file = request.files["fundus"]
        oct_file    = request.files["oct"]

        valid_ext = ('.jpg', '.jpeg', '.png')
        if not fundus_file.filename.lower().endswith(valid_ext):
            return jsonify(
                {"error": "Fundus must be JPG or PNG"}), 400
        if not oct_file.filename.lower().endswith(valid_ext):
            return jsonify(
                {"error": "OCT must be JPG or PNG"}), 400

        # Load images
        fundus_pil = Image.open(fundus_file).convert('RGB')
        oct_pil    = Image.open(oct_file).convert('RGB')

        # Size validation
        fw, fh = fundus_pil.size
        ow, oh = oct_pil.size
        if fw < 100 or fh < 100:
            return jsonify({
                "error": "Fundus image too small."
            }), 400
        if ow < 100 or oh < 100:
            return jsonify({
                "error": "OCT image too small."
            }), 400

        # Check same image uploaded twice
        f_small = np.array(
            fundus_pil.resize((32, 32))).flatten().astype(float)
        o_small = np.array(
            oct_pil.resize((32, 32))).flatten().astype(float)
        f_norm  = f_small / (np.linalg.norm(f_small) + 1e-8)
        o_norm  = o_small / (np.linalg.norm(o_small) + 1e-8)
        if float(np.dot(f_norm, o_norm)) > 0.98:
            return jsonify({
                "error": "Both images appear identical! "
                         "Please upload different images."
            }), 400

        # ── Preprocess ────────────────────────────────────
        fundus_np = np.array(
            fundus_pil.resize((IMG_SIZE, IMG_SIZE))) / 255.0
        oct_np    = np.array(
            oct_pil.resize((IMG_SIZE, IMG_SIZE))) / 255.0
        fundus_t  = transform(fundus_pil).unsqueeze(0).to(device)
        oct_t     = transform(oct_pil).unsqueeze(0).to(device)

        # ── Model Prediction ──────────────────────────────
        with torch.no_grad():
            risk_out, time_out, stage_out = mm_model(
                fundus_t, oct_t)
            probs      = F.softmax(
                stage_out, dim=1)[0].cpu().numpy()
            pred_class = int(probs.argmax())
            confidence = float(probs[pred_class] * 100)
            risk_score = float(risk_out.cpu().item())
            time_score = float(time_out.cpu().item())

        dr_label = DR_CLASS_NAMES[pred_class]
        future   = get_future_prediction(
            risk_score, time_score, dr_label)

        # ── GradCAM — Fundus Branch ───────────────────────
        fundus_wrapper = FundusWrapper(mm_model, oct_t)
        fundus_heatmap = generate_gradcam(
            model_wrapper  = fundus_wrapper,
            target_layer   = mm_model.fundus_backbone.conv_head,
            input_tensor   = fundus_t,
            image_np       = fundus_np,
            pred_class     = pred_class,
            mask_threshold = 0.05
        )

        # ── GradCAM — OCT Branch ──────────────────────────
        oct_wrapper = OCTWrapper(mm_model, fundus_t)
        oct_heatmap = generate_gradcam(
            model_wrapper  = oct_wrapper,
            target_layer   = mm_model.oct_backbone.conv_head,
            input_tensor   = oct_t,
            image_np       = oct_np,
            pred_class     = pred_class,
            mask_threshold = 0.03
        )

        # ── Convert to base64 ─────────────────────────────
        fundus_heatmap_b64 = image_to_base64(fundus_heatmap)
        oct_heatmap_b64    = image_to_base64(oct_heatmap)
        original_b64       = image_to_base64(
            (fundus_np * 255).astype(np.uint8))
        oct_b64            = image_to_base64(
            (oct_np * 255).astype(np.uint8))

        return jsonify({
            "dr_label":       dr_label,
            "confidence":     round(confidence, 2),
            "risk_score":     round(risk_score * 100, 2),
            "time_score":     round(time_score * 100, 2),
            "future":         future,
            "precautions":    PRECAUTIONS[dr_label],
            "probs": {
                DR_CLASS_NAMES[i]: round(float(probs[i])*100, 2)
                for i in range(5)
            },
            "fundus_heatmap": fundus_heatmap_b64,
            "oct_heatmap":    oct_heatmap_b64,
            "original":       original_b64,
            "oct_image":      oct_b64
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)