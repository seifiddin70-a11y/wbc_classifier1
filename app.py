
import os
import datetime
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import gradio as gr
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import urllib.request
# ============================================================
# الإعدادات
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔧 Using device: {DEVICE}")

CLASSES = ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"]

CLASS_AR = {
    "Basophil": "🔵 خلية قعدة (Basophil)",
    "Eosinophil": "🟠 خلية حمضية (Eosinophil)",
    "Lymphocyte": "🟢 خلية لمفاوية (Lymphocyte)",
    "Monocyte": "🟣 خلية وحيدة (Monocyte)",
    "Neutrophil": "🔴 خلية عدلة (Neutrophil)"
}

CLASS_DESC = {
    "Basophil": "خلايا نادرة جداً (<1%) تفرز الهيستامين، مسؤولة عن الحساسية والالتهابات.",
    "Eosinophil": "خلايا (1-4%) تساهم في مكافحة الطفيليات والتفاعلات التحسسية.",
    "Lymphocyte": "خلايا (20-40%) مسؤولة عن المناعة التكيفية (B و T) وإنتاج الأجسام المضادة.",
    "Monocyte": "خلايا (2-8%) تتحول إلى بلاعم (Macrophages) لالتهام الميكروبات والخلايا الميتة.",
    "Neutrophil": "أكثر خلايا الدم البيضاء شيوعاً (50-70%)، خط الدفاع الأول ضد البكتيريا."
}

# ============================================================
# الموديل
# ============================================================
class WBCModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet50(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 5)

    def forward(self, x):
        return self.backbone(x)

model = WBCModel().to(DEVICE)
weights_path = "wbc_model.pth"
if not os.path.exists(weights_path):
    print("Downloading model from Google Drive...")
    import urllib.request
    file_id = "حطي_File_ID_هون"
    url = f"https://drive.google.com/uc?export=download&id={file_id}"
    urllib.request.urlretrieve(url, weights_path)
    print("✅ Model downloaded from Drive!")

model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
model.eval()
print("✅ Model loaded successfully")

# ============================================================
# Transform
# ============================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

target_layers = [model.backbone.layer4[-1]]

# ============================================================
# دوال التحليل
# ============================================================
def analyze_image(input_img):
    if input_img is None:
        return (
            "<div style='background:#ffffff; color:#000000; padding:20px; border-radius:14px; border:2px solid #ef4444;'>⚠️ الرجاء رفع صورة أولاً</div>",
            None,
            "لا توجد احتمالات"
        )

    img = Image.fromarray(input_img).convert("RGB")
    inp = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out = model(inp)
        probs = torch.softmax(out, dim=1)[0].cpu().numpy()

    pred_idx = int(np.argmax(probs))
    pred_name = CLASSES[pred_idx]
    conf = probs[pred_idx] * 100

    cam = GradCAM(model=model, target_layers=target_layers)
    gcam = cam(input_tensor=inp, targets=[ClassifierOutputTarget(pred_idx)])[0, :]
    img_np = np.array(img.resize((224, 224))).astype(np.float32) / 255.0
    vis = show_cam_on_image(img_np, gcam, use_rgb=True)

    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report = f"""
    <div style="background:#ffffff; color:#000000; padding:20px; border-radius:14px; border:3px solid #0284c7; font-family:Cairo,sans-serif;">
        <h3 style="color:#000000; margin-top:0;">🩸 نتيجة التحليل</h3>
        <p style="color:#000000; font-size:17px;"><b>النوع المكتشف:</b> {CLASS_AR[pred_name]}</p>
        <p style="color:#000000; font-size:17px;"><b>نسبة الثقة:</b> {conf:.2f}%</p>
        <p style="color:#000000;"><b>الوصف العلمي:</b> {CLASS_DESC[pred_name]}</p>
        <p style="color:#000000;"><b>الوقت:</b> {ts}</p>
    </div>
    """
    prob_text = "\n".join([f"• {CLASSES[i]}: {probs[i]*100:.2f}%" for i in range(5)])
    return report, vis, prob_text

# ============================================================
# معلومات الخلايا
# ============================================================
def show_cell_info():
    return """
    <div style="background:#ffffff; color:#000000; padding:22px; border-radius:14px; border:3px solid #0284c7; font-family:Cairo,sans-serif; line-height:1.9; font-size:16px;">
        <h2 style="color:#000000; margin-top:0;">📚 معلومات الخلايا الخمسة</h2>
        <p style="color:#000000;"><b>🔵 Basophil (القعدة):</b> نادرة جداً (&lt;1%) — تفرز الهيستامين (حساسية) — حبيبات بنفسجية داكنة.</p>
        <p style="color:#000000;"><b>🟠 Eosinophil (الحمضية):</b> (1–4%) — مكافحة الطفيليات — حبيبات برتقالية/حمراء.</p>
        <p style="color:#000000;"><b>🟢 Lymphocyte (اللمفاوية):</b> (20–40%) — المناعة التكيفية (B, T) — نواة دائرية كبيرة.</p>
        <p style="color:#000000;"><b>🟣 Monocyte (الوحيدة):</b> (2–8%) — تتحول إلى بلاعم (Macrophages) — أكبر خلية، نواة كلوية.</p>
        <p style="color:#000000;"><b>🔴 Neutrophil (العدلة):</b> (50–70%) — خط الدفاع الأول ضد البكتيريا — نواة متعددة الفصوص.</p>
    </div>
    """

# ============================================================
# إحصائيات الموديل
# ============================================================
def show_model_stats():
    return """
    <div style="background:#ffffff; color:#000000; padding:22px; border-radius:14px; border:3px solid #0284c7; font-family:Cairo,sans-serif; line-height:1.9; font-size:16px;">
        <h2 style="color:#000000; margin-top:0;">📊 إحصائيات الموديل</h2>
        <ul style="color:#000000; margin:0; padding-right:20px;">
            <li style="color:#000000;"><b>المعمارية:</b> ResNet50 (ImageNet Pretrained)</li>
            <li style="color:#000000;"><b>الدقة الكلية:</b> 98.15%</li>
            <li style="color:#000000;"><b>عدد الفئات:</b> 5 (Basophil, Eosinophil, Lymphocyte, Monocyte, Neutrophil)</li>
            <li style="color:#000000;"><b>حجم الصورة:</b> 224 × 224</li>
            <li style="color:#000000;"><b>معالجة عدم التوازن:</b> WeightedRandomSampler + Class Weights</li>
            <li style="color:#000000;"><b>Grad-CAM:</b> ✅ مفعّل</li>
            <li style="color:#000000;"><b>Epochs:</b> 3</li>
            <li style="color:#000000;"><b>Optimizer:</b> Adam (lr=1e-4)</li>
            <li style="color:#000000;"><b>Loss:</b> CrossEntropyLoss (weighted)</li>
            <li style="color:#000000;"><b>Weighted-F1:</b> ~0.98</li>
            <li style="color:#000000;"><b>Macro-F1:</b> ~0.90</li>
            <li style="color:#000000;"><b>Cohen's Kappa:</b> ~0.94</li>
        </ul>
    </div>
    """

# ============================================================
# التصميم
# ============================================================
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;800&display=swap');

body, .gradio-container {
    font-family: 'Cairo', sans-serif !important;
    background: linear-gradient(135deg, #0ea5e9 0%, #6366f1 100%) !important;
    max-width: 1300px !important;
    margin: auto !important;
}

.gr-box, .gr-panel, .block, .form {
    background: rgba(255, 255, 255, 0.92) !important;
    border: 1px solid rgba(255,255,255,0.6) !important;
    border-radius: 14px !important;
}

label, .gr-box label, span, p {
    color: #0f172a !important;
}

textarea, input {
    background: #ffffff !important;
    color: #000000 !important;
    border: 1px solid #94a3b8 !important;
    font-size: 15px !important;
}

.header-card {
    background: rgba(255,255,255,0.85);
    padding: 25px;
    border-radius: 20px;
    text-align: center;
    margin-bottom: 15px;
    border: 2px solid rgba(255,255,255,0.6);
    backdrop-filter: blur(6px);
}
.header-card h1, .header-card p, .header-card h5 {
    color: #000000 !important;
}

.badge {
    display: inline-block;
    background: #0ea5e9;
    padding: 5px 14px;
    border-radius: 999px;
    font-weight: bold;
    margin: 4px;
    font-size: 13px;
    color: #ffffff !important;
}

button.primary {
    background: #ffffff !important;
    color: #0369a1 !important;
    font-weight: bold !important;
}
footer { display: none !important; }
"""

theme = gr.themes.Soft(primary_hue="sky", secondary_hue="indigo")

# ============================================================
# بناء الواجهة
# ============================================================
with gr.Blocks(theme=theme, css=custom_css, title="🩸 WBC AI Analyzer") as demo:

    with gr.Column(elem_classes="header-card"):
        gr.Markdown("""
        # 🩸 نظام تحليل خلايا الدم البيضاء
        ##### White Blood Cell Classification • ResNet50 + Grad-CAM
        <div>
            <span class="badge">✅ دقة 98.15%</span>
            <span class="badge">🔬 5 فئات</span>
            <span class="badge">🔥 Grad-CAM</span>
            <span class="badge">⚡ Real-time</span>
        </div>
        """)

    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(label="📤 ارفعي صورة الخلية", type="numpy", height=280)
            analyze_btn = gr.Button("🔬 تحليل الصورة", variant="primary", size="lg")
        with gr.Column(scale=1):
            gradcam_output = gr.Image(label="🔥 Grad-CAM — مناطق التركيز", height=280)

    report_output = gr.HTML(label="📋 التقرير الطبي")

    with gr.Row():
        prob_output = gr.Textbox(label="📊 نسب الاحتمالات لكل فئة", lines=6, interactive=False)

    with gr.Row():
        info_btn = gr.Button("📚 معلومات الخلايا")
        stats_btn = gr.Button("📊 إحصائيات الموديل")

    extra_output = gr.HTML(label="ℹ️ معلومات إضافية")

    analyze_btn.click(
        analyze_image,
        inputs=img_input,
        outputs=[report_output, gradcam_output, prob_output]
    )
    info_btn.click(show_cell_info, inputs=[], outputs=extra_output)
    stats_btn.click(show_model_stats, inputs=[], outputs=extra_output)

    gr.Markdown("""
    <div style="background:#ffffff; color:#000000; padding:14px; border-radius:12px; text-align:center; font-weight:bold; margin-top:15px; border:2px solid #0284c7;">
        🎓 مشروع التخرج 2026 — White Blood Cell Classification
    </div>
    """)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
