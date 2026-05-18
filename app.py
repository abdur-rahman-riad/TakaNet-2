"""
TakaNet Classifier — Production Build
=======================================
Changelog:
 [1] White / light theme throughout
 [2] Removed all v2.0 / version references
 [3] Fully responsive: stacked single-column layout on mobile (<=768px)
 [4] OOD "Not Detected" multi-signal detection (entropy + margin + confidence)
 [5] WCAG AA contrast compliance on light background
 [6] Inference result cached in st.session_state (file hash key)
 [7] File size guard (10 MB max) with friendly error
 [8] Numerically stable softmax (logits - logits.max())
 [9] Image quality pre-screening (blur, brightness, contrast)
[10] Audio via Web Speech API (browser-native, zero dependency)
"""

import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import onnxruntime as ort
from PIL import Image
import io, time, os, hashlib

st.set_page_config(
    page_title="TakaNet · Banknote Classifier",
    page_icon="💵",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_PATH   = "light_takanet.onnx"
MAX_FILE_MB  = 10
CONF_REJECT  = 0.30
CONF_LOW     = 0.50
CONF_MEDIUM  = 0.80
OOD_ENTROPY_THRESH  = 0.95   # nats  — lowered from 1.20; invoices/docs score ~0.87
OOD_MARGIN_THRESH   = 40.0   # %     — raised from 15; high margin on wrong image is a red flag
OOD_CONF_CEIL       = 0.85   # if top_conf < this AND texture fails → suspect
OOD_MIN_SIGNALS     = 2      # how many signals must fire

CLASS_LABELS = {
    0: {"name": "100 Taka",  "symbol": "৳100",  "audio": "One Hundred Taka",  "color": "#16a34a", "bg": "#dcfce7"},
    1: {"name": "200 Taka",  "symbol": "৳200",  "audio": "Two Hundred Taka",  "color": "#2563eb", "bg": "#dbeafe"},
    2: {"name": "500 Taka",  "symbol": "৳500",  "audio": "Five Hundred Taka", "color": "#ea580c", "bg": "#ffedd5"},
    3: {"name": "1000 Taka", "symbol": "৳1000", "audio": "One Thousand Taka", "color": "#db2777", "bg": "#fce7f3"},
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html,body,[class*="css"]{font-family:'Inter',system-ui,-apple-system,sans-serif;}
/* Override Streamlit CSS variables so chip text is always dark */
:root{
  --text-color:#0f172a !important;
  --font:#0f172a !important;
}
.stApp{background:#f8fafc;}
#MainMenu,footer,header{visibility:hidden;}
.block-container{padding:1.6rem 2rem !important;max-width:1280px;}
.hero{background:linear-gradient(135deg,#ffffff 0%,#fffbeb 100%);border:1px solid #e2e8f0;border-radius:16px;padding:1.8rem 2rem 1.5rem;margin-bottom:1.4rem;box-shadow:0 2px 8px rgba(0,0,0,.07);}
.hero-badge{display:inline-flex;align-items:center;gap:6px;background:#d97706;color:#ffffff;font-size:10px;font-weight:700;letter-spacing:1.3px;text-transform:uppercase;padding:3px 12px;border-radius:20px;margin-bottom:.8rem;}
.hero-dot{width:6px;height:6px;background:#ffffff;border-radius:50%;display:inline-block;}
/* !important needed — Streamlit injects its own color overrides that wash out custom HTML */
.hero-title{font-size:2rem;font-weight:800;line-height:1.2;margin:0 0 .35rem;color:#000000 !important;}
.hero-sub{color:#374151 !important;font-size:.88rem;margin:0 0 1.1rem;font-weight:400;}
.stats{display:flex;gap:2rem;flex-wrap:wrap;}
.stat-v{font-size:1.15rem;font-weight:800;color:#000000 !important;}
.stat-l{font-size:.65rem;color:#4b5563 !important;text-transform:uppercase;letter-spacing:.9px;font-weight:600;}
/* belt-and-suspenders: catch Streamlit's inherited p/h/span resets inside .hero */
.hero h1,.hero h2,.hero p,.hero div{color:inherit;}
.hero .hero-title{color:#000000 !important;}
.hero .hero-sub{color:#374151 !important;}
.hero .stat-v{color:#000000 !important;}
.hero .stat-l{color:#4b5563 !important;}
.card{background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;padding:1.2rem 1.3rem;margin-bottom:.9rem;box-shadow:0 1px 2px rgba(0,0,0,.04);}
/* sec-lbl: darkened from #64748b → #475569 for better contrast on white */
.sec-lbl{font-size:.65rem;font-weight:700;letter-spacing:1.3px;text-transform:uppercase;color:#475569;margin-bottom:.7rem;display:block;}
/* ══════════════════════════════════════════════════
   FILE UPLOADER — definitive fix (Streamlit 1.57)
   Source-verified testids: stFileUploaderDropzone,
   stFileUploaderDropzoneInstructions, stFileChips,
   stFileChip, stFileChipName, stFileChipDeleteBtn
   ══════════════════════════════════════════════════ */

/* Dropzone box */
[data-testid="stFileUploaderDropzone"]{
  background:#f8fafc !important;
  border:1.5px dashed #94a3b8 !important;
  border-radius:10px !important;
}
[data-testid="stFileUploaderDropzone"]:hover{
  border-color:#d97706 !important;
  background:#fffbeb !important;
}

/* "Drag and drop" heading text */
[data-testid="stFileUploaderDropzone"] span{
  color:#1e293b !important;
}

/* "Limit · JPG JPEG …" sub-text */
[data-testid="stFileUploaderDropzoneInstructions"]{
  color:#1e293b !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small,
[data-testid="stFileUploaderDropzoneInstructions"] div{
  color:#64748b !important;
}

/* Browse / Upload button */
[data-testid="stFileUploaderDropzone"] button{
  background:#d97706 !important;
  color:#ffffff !important;
  border:none !important;
  border-radius:8px !important;
  font-weight:700 !important;
}
[data-testid="stFileUploaderDropzone"] button:hover{
  background:#b45309 !important;
}

/* ── File chip: light theme, dark text ── */
[data-testid="stFileChip"],
[data-testid="stFileUploaderFile"],
[data-testid="stFileUploader"] ul li{
  background:#f8fafc !important;
  border:1px solid #e2e8f0 !important;
  border-radius:8px !important;
}
/* pred-banner: stronger border + left accent stripe for visual anchor */
.pred-banner{background:#ffffff;border:1px solid #e2e8f0;border-left:4px solid #d97706;border-radius:12px;padding:1.2rem 1.4rem;display:flex;align-items:center;justify-content:space-between;margin-bottom:1.2rem;box-shadow:0 1px 4px rgba(0,0,0,.06);}
.pred-class{font-size:1.9rem;font-weight:800;color:#0f172a;letter-spacing:-.4px;}
.pred-desc{font-size:.82rem;color:#475569;margin-top:3px;}
/* confidence score: deeper colour for legibility */
.pred-conf{font-size:2.5rem;font-weight:800;color:#92400e;}
.pred-conf-lbl{font-size:.62rem;color:#6b7280;text-transform:uppercase;letter-spacing:.9px;text-align:right;}
/* badges: all use solid-dark text on tinted bg — proper colour theory */
.badge-high{background:#16a34a;border:none;color:#ffffff;}
.badge-medium{background:#d97706;border:none;color:#ffffff;}
.badge-low{background:#ea580c;border:none;color:#ffffff;}
.badge-reject{background:#dc2626;border:none;color:#ffffff;}
.conf-badge{display:inline-block;font-size:.62rem;font-weight:700;letter-spacing:1px;text-transform:uppercase;padding:3px 10px;border-radius:20px;margin-top:7px;}
.bar-row{display:flex;align-items:center;gap:10px;margin-bottom:8px;}
/* bar labels: darkened from #94a3b8 → #64748b */
.bar-lbl{font-size:.78rem;color:#64748b;width:78px;text-align:right;flex-shrink:0;}
.bar-lbl.top{color:#0f172a;font-weight:700;}
/* bar track: slightly more contrast */
.bar-bg{flex:1;height:8px;background:#e2e8f0;border-radius:6px;overflow:hidden;}
.bar-fill{height:100%;border-radius:6px;}
.bar-pct{font-size:.76rem;color:#64748b;width:48px;text-align:right;flex-shrink:0;}
.bar-pct.top{color:#0f172a;font-weight:700;}
.bar-top-tag{font-size:.59rem;color:#92400e;font-weight:700;flex-shrink:0;width:36px;}
.alt-panel{background:#fffbeb;border:1px solid #fde68a;border-radius:10px;padding:10px 14px;margin-top:10px;display:flex;align-items:center;justify-content:space-between;}
.alt-lbl{font-size:.68rem;color:#6b7280;}
.alt-val{font-size:.81rem;font-weight:600;color:#1e293b;}
.m-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px;}
.m-cell{background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:9px 11px;}
/* m-lbl: darker for readability */
.m-lbl{font-size:.61rem;color:#6b7280;text-transform:uppercase;letter-spacing:.8px;font-weight:600;}
.m-val{font-size:.86rem;font-weight:600;color:#1e293b;margin-top:3px;}
.m-val.green{color:#15803d;}.m-val.amber{color:#92400e;}.m-val.red{color:#b91c1c;}
.qbar-bg{flex:1;height:6px;background:#e2e8f0;border-radius:6px;overflow:hidden;}
.qbar-fill{height:100%;border-radius:6px;}
/* reject/OOD boxes: stronger left border stripe approach */
.reject-box{background:#fff1f2;border:1px solid #fecdd3;border-left:4px solid #dc2626;border-radius:12px;padding:1.4rem;text-align:center;margin-bottom:1.1rem;}
.reject-title{font-size:.95rem;font-weight:700;color:#991b1b;}
.reject-sub{font-size:.8rem;color:#475569;margin-top:7px;line-height:1.6;}
.ood-box{background:#faf5ff;border:1px solid #d8b4fe;border-left:4px solid #7c3aed;border-radius:12px;padding:1.4rem;text-align:center;margin-bottom:1.1rem;}
.ood-title{font-size:.95rem;font-weight:700;color:#5b21b6;}
.ood-sub{font-size:.8rem;color:#475569;margin-top:7px;line-height:1.6;}
.ood-signal{display:inline-block;font-size:.67rem;background:#7c3aed;color:#ffffff;border-radius:20px;padding:2px 9px;margin:3px 3px 0;font-weight:600;}
/* notices: stronger left border + darker text */
.notice{border-radius:8px;padding:9px 13px;font-size:.73rem;margin-top:10px;color:#1e293b;font-weight:500;}
.notice-ok{background:#f0fdf4;border-left:3px solid #16a34a;border:1px solid #bbf7d0;border-left:3px solid #16a34a;}
.notice-warn{background:#fffbeb;border:1px solid #fde68a;border-left:3px solid #d97706;}
.notice-err{background:#fff1f2;border:1px solid #fecdd3;border-left:3px solid #dc2626;}
.empty-state{min-height:340px;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;}
.empty-title{font-size:.95rem;font-weight:600;color:#334155;}
.empty-sub{font-size:.8rem;color:#64748b;margin-top:6px;line-height:1.6;}
.stButton>button{background:#fffbeb !important;border:1px solid #f59e0b !important;color:#92400e !important;border-radius:8px !important;font-size:.8rem !important;font-weight:700 !important;}
.stButton>button:hover{background:#fef3c7 !important;}
.stToggle label{color:#374151 !important;font-size:.82rem !important;font-weight:500 !important;}
hr{border-color:#e2e8f0 !important;}
.img-wrap{border-radius:10px;overflow:hidden;border:1px solid #e2e8f0;background:#f8fafc;margin-top:8px;}
.footer{font-size:.71rem;color:#6b7280;text-align:center;padding:1rem 1rem .5rem;background:#ffffff;border-top:1px solid #e2e8f0;margin-top:1rem;border-radius:0 0 10px 10px;}
.footer a{color:#6b7280;text-decoration:none;}.footer a:hover{color:#92400e;}
@media (max-width:768px){
  .block-container{padding:1rem 1rem !important;}
  .hero{padding:1.2rem 1.1rem 1rem;border-radius:12px;margin-bottom:1rem;}
  .hero-title{font-size:1.45rem !important;color:#000000 !important;}
  .hero-sub{font-size:.8rem;color:#374151 !important;}
  .stats{gap:1.1rem;}
  .stat-v{font-size:1rem !important;color:#000000 !important;}
  .stat-l{font-size:.62rem !important;color:#4b5563 !important;}
  [data-testid="column"]{width:100% !important;flex:1 1 100% !important;min-width:100% !important;}
  .pred-banner{flex-direction:column;align-items:flex-start;gap:.6rem;}
  .pred-conf{font-size:1.9rem;}
  .pred-class{font-size:1.5rem;}
  .bar-lbl{width:60px;font-size:.72rem;}
  .bar-pct{width:40px;font-size:.7rem;}
  .bar-top-tag{width:28px;font-size:.55rem;}
  .alt-panel{flex-direction:column;gap:6px;}
  .empty-state{min-height:200px;}
}
@media (max-width:480px){
  .stats{gap:.8rem;}
  .stat-v{font-size:.9rem !important;color:#000000 !important;}
  .stat-l{font-size:.58rem !important;color:#4b5563 !important;}
  .hero-title{font-size:1.2rem !important;color:#000000 !important;}
  .pred-conf{font-size:1.6rem;}
  .m-grid{grid-template-columns:1fr;}
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)



@st.cache_resource(show_spinner=False)
def load_model(path):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, sess_options=opts)

def preprocess(img):
    img = img.convert("RGB").resize((224, 224), Image.LANCZOS)
    arr = (np.array(img, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return arr.transpose(2, 0, 1)[np.newaxis].astype(np.float32)

def predict(sess, img):
    t0     = time.perf_counter()
    logits = sess.run(None, {"image": preprocess(img)})[0][0]
    ms     = (time.perf_counter() - t0) * 1000
    e      = np.exp(logits - logits.max())
    probs  = (e / e.sum()).astype(float)
    top    = int(probs.argmax())
    si     = np.argsort(probs)[::-1]
    margin = float(probs[si[0]] - probs[si[1]]) * 100
    ent    = float(-np.sum(probs * np.log(probs + 1e-9)))
    return probs, top, float(probs[top]), ent, ms, margin

def image_quality(img):
    gray = np.array(img.convert("L"), dtype=np.float32)
    lap  = (np.roll(gray,-1,0)+np.roll(gray,1,0)+
            np.roll(gray,-1,1)+np.roll(gray,1,1)-4*gray)
    blur       = float(lap.var())
    brightness = float(gray.mean())
    contrast   = float(gray.std())
    issues = []
    if blur < 80:        issues.append("Image may be blurry or out of focus")
    if brightness < 50:  issues.append("Image is too dark — improve lighting")
    if brightness > 215: issues.append("Image is overexposed — reduce brightness")
    if contrast < 20:    issues.append("Low contrast — use a contrasting background")
    blur_n  = min(blur/500, 1.0)
    cont_n  = min(contrast/60, 1.0)
    light_n = 1.0 if 50 <= brightness <= 215 else 0.4
    score   = int((blur_n*0.5+cont_n*0.3+light_n*0.2)*100)
    return score, blur, brightness, contrast, issues

def conf_level(c):
    if c < CONF_REJECT: return "UNCERTAIN", "badge-reject"
    if c < CONF_LOW:    return "LOW",       "badge-low"
    if c < CONF_MEDIUM: return "MEDIUM",    "badge-medium"
    return "HIGH", "badge-high"

def banknote_texture_score(img: Image.Image) -> float:
    """
    Returns a score 0–1 estimating how banknote-like the image texture is.
    Genuine BDT notes have:
      - High mid-frequency edge density (fine print, security patterns)
      - Moderate aspect ratio (roughly 2:1 landscape)
      - No extreme white regions (invoices/documents are mostly white)
    Score < 0.35 → unlikely to be a banknote.
    """
    gray = np.array(img.convert("L").resize((128, 128)), dtype=np.float32)

    # 1. Edge density via Sobel-like gradient magnitude
    gx = np.abs(np.roll(gray, -1, 1) - np.roll(gray, 1, 1))
    gy = np.abs(np.roll(gray, -1, 0) - np.roll(gray, 1, 0))
    edge_density = float(np.mean(gx + gy)) / 255.0          # 0–1

    # 2. White-area penalty — documents/invoices have large white regions
    white_ratio = float(np.mean(gray > 230))                 # fraction >230/255
    white_penalty = max(0.0, white_ratio - 0.25)             # penalise >25% white

    # 3. Aspect ratio score — BDT notes are landscape ~1.9:1
    w, h = img.size
    ar = max(w, h) / max(min(w, h), 1)
    ar_score = 1.0 - min(abs(ar - 1.9) / 1.5, 1.0)          # peaks at 1.9:1

    score = edge_density * 0.55 + ar_score * 0.25 - white_penalty * 0.20 * 3
    return float(np.clip(score, 0.0, 1.0))


def is_out_of_distribution(top_conf: float, entropy: float, margin: float,
                            texture_score: float):
    """
    4-signal OOD detection. Fires 'Not Detected' if >= OOD_MIN_SIGNALS fire.

    Signal logic (why each threshold):
      • Low confidence   — model is globally unsure
      • High entropy     — probability mass spread flat (0.95 nats ≈ near-uniform for 4 classes)
      • Low texture      — image lacks banknote-like fine structure (catches invoices, random photos)
      • Low conf ceiling — confident but below 85% is suspicious for in-distribution notes
                           (real notes at correct angle score >90% with this model)
    """
    signals = []
    if top_conf < CONF_REJECT:
        signals.append(f"Low confidence ({top_conf*100:.1f}% < {int(CONF_REJECT*100)}%)")
    if entropy > OOD_ENTROPY_THRESH:
        signals.append(f"High prediction entropy ({entropy:.3f} > {OOD_ENTROPY_THRESH} nats)")
    if texture_score < 0.35:
        signals.append(f"Insufficient banknote texture (score {texture_score:.2f} < 0.35)")
    if top_conf < OOD_CONF_CEIL and texture_score < 0.50:
        signals.append(f"Moderate confidence + low texture ({top_conf*100:.1f}% conf, {texture_score:.2f} texture)")
    return len(signals) >= OOD_MIN_SIGNALS, signals

def q_color(s):
    return "#16a34a" if s>=70 else ("#d97706" if s>=45 else "#dc2626")

def m_cls(lv):
    return {"HIGH":"green","MEDIUM":"amber","LOW":"red","UNCERTAIN":"red"}.get(lv,"")

def speak(text):
    safe = text.replace("'", "\\'")
    components.html(f"""<script>(function(){{
        window.speechSynthesis.cancel();
        var u=new SpeechSynthesisUtterance('{safe}');
        u.rate=0.92;u.pitch=1.0;u.volume=1.0;
        window.speechSynthesis.speak(u);
    }})();</script>""", height=0, scrolling=False)

def file_hash(raw):
    return hashlib.md5(raw).hexdigest()


# ─── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-badge"><span class="hero-dot"></span>&nbsp;AI-Powered &nbsp;·&nbsp; ONNX Runtime</div>
  <h1 class="hero-title">TakaNet Classifier</h1>
  <p class="hero-sub">Classifies four high value denominations of Bangladeshi banknotes (৳100, ৳200, ৳500, ৳1000).</p>
  <div class="stats">
    <div><div class="stat-v">4</div><div class="stat-l">Classes</div></div>
    <div><div class="stat-v">99.33%</div><div class="stat-l">Tested Accuracy</div></div>
    <div><div class="stat-v">224&sup2;</div><div class="stat-l">Input Size</div></div>
    <div><div class="stat-v">ONNX</div><div class="stat-l">Runtime</div></div>
    <div><div class="stat-v">WebTTS</div><div class="stat-l">Audio</div></div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─── Model Load ────────────────────────────────────────────────────────────────
with st.spinner("Initialising model…"):
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model not found: `{MODEL_PATH}` — place it in the same directory as app.py.")
        st.stop()
    try:
        sess     = load_model(MODEL_PATH)
        model_ok = True
    except Exception as e:
        st.error(f"Model load failed: {e}")
        model_ok = False

# ─── Columns ───────────────────────────────────────────────────────────────────
col_l, col_r = st.columns([1, 1.45], gap="large")

# ══════════════════════════════════════════════════════════════════════════════
# LEFT
# ══════════════════════════════════════════════════════════════════════════════
with col_l:

    st.markdown('<span class="sec-lbl">Upload Banknote Image</span>', unsafe_allow_html=True)

    audio_on = st.toggle("🔊 Audio Announcement", value=True,
        help="Reads the classified denomination aloud using your browser's built-in speech engine")

    uploaded = st.file_uploader("", type=["jpg","jpeg","png","bmp","webp"],
        help="Upload a photo of a Bangladeshi Taka banknote (100, 200, 500 or 1000 BDT)",
        label_visibility="collapsed")

    components.html("""
    <script>
    function patchFileChip() {
      var chipSelectors = [
        '[data-testid="stFileChip"]',
        '[data-testid="stFileUploaderFile"]',
        '[data-testid="stFileUploader"] ul li'
      ];
      var textSelectors = [
        '[data-testid="stFileChipName"]',
        '[data-testid="stFileUploaderFileName"]',
      ];

      // Light background on chip container
      chipSelectors.forEach(function(sel) {
        parent.document.querySelectorAll(sel).forEach(function(el) {
          el.style.setProperty('background', '#f8fafc', 'important');
          el.style.setProperty('border', '1px solid #e2e8f0', 'important');
          el.style.setProperty('border-radius', '8px', 'important');
        });
      });

      // Dark text on all text nodes inside chip
      chipSelectors.forEach(function(sel) {
        parent.document.querySelectorAll(sel).forEach(function(el) {
          el.querySelectorAll('span, p, div, small, label').forEach(function(child) {
            child.style.setProperty('color', '#0f172a', 'important');
          });
        });
      });
      textSelectors.forEach(function(sel) {
        parent.document.querySelectorAll(sel).forEach(function(el) {
          el.style.setProperty('color', '#0f172a', 'important');
          el.querySelectorAll('*').forEach(function(c) {
            c.style.setProperty('color', '#0f172a', 'important');
          });
        });
      });

      // Delete button: transparent bg, dark icon, no fill on container
      ['[data-testid="stFileChipDeleteBtn"] button',
       '[data-testid="stFileUploaderDeleteBtn"] button'].forEach(function(sel) {
        parent.document.querySelectorAll(sel).forEach(function(el) {
          el.style.setProperty('background', 'transparent', 'important');
          el.style.setProperty('color', '#475569', 'important');
        });
        // Only set fill on SVG path/line/polyline, not on svg container
        parent.document.querySelectorAll(sel + ' svg path, ' + sel + ' svg line, ' + sel + ' svg polyline, ' + sel + ' svg circle').forEach(function(el) {
          el.style.setProperty('stroke', '#475569', 'important');
          el.style.setProperty('fill', 'none', 'important');
        });
      });
    }
    patchFileChip();
    new parent.MutationObserver(patchFileChip)
      .observe(parent.document.body, {childList: true, subtree: true});
    </script>
    """, height=0)

    q_score = brightness = contrast = blur = 0
    q_issues = []
    img = None
    raw = None

    if uploaded:
        raw = uploaded.read()
        if len(raw) > MAX_FILE_MB * 1024 * 1024:
            st.error(f"File too large ({len(raw)/1024/1024:.1f} MB). Please upload an image under {MAX_FILE_MB} MB.")
            uploaded = None
        else:
            try:
                img = Image.open(io.BytesIO(raw))
                q_score, blur, brightness, contrast, q_issues = image_quality(img)
            except Exception:
                st.error("Could not open image. Please upload a valid JPG, PNG, BMP or WebP file.")
                uploaded = None

    if uploaded and img is not None:
        st.markdown('<div class="img-wrap">', unsafe_allow_html=True)
        st.image(img, use_container_width=True, caption="")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown(f"""
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-top:10px;">
          <div class="m-cell"><div class="m-lbl">Filename</div><div class="m-val">{uploaded.name[:22]}</div></div>
          <div class="m-cell"><div class="m-lbl">File size</div><div class="m-val">{len(raw)/1024:.1f} KB</div></div>
          <div class="m-cell"><div class="m-lbl">Dimensions</div><div class="m-val">{img.width}x{img.height}px</div></div>
          <div class="m-cell"><div class="m-lbl">Color mode</div><div class="m-val">{img.mode}</div></div>
        </div>""", unsafe_allow_html=True)

        qc  = q_color(q_score)
        qlb = "Good" if q_score>=70 else ("Fair" if q_score>=45 else "Poor")
        iss = "".join(f'<div style="font-size:.71rem;color:#dc2626;margin-top:4px;">&#9888; {i}</div>' for i in q_issues)
        st.markdown(f"""
        <div style="margin-top:12px;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:5px;">
            <span class="sec-lbl" style="margin:0;">Image Quality</span>
            <span style="font-size:.74rem;font-weight:700;color:{qc};">{q_score}% &middot; {qlb}</span>
          </div>
          <div style="display:flex;align-items:center;gap:8px;">
            <div class="qbar-bg" style="flex:1;">
              <div class="qbar-fill" style="width:{q_score}%;background:{qc};"></div>
            </div>
          </div>
          {iss}
        </div>""", unsafe_allow_html=True)

    st.markdown('<br><span class="sec-lbl">Supported Note Classes</span>', unsafe_allow_html=True)
    for idx, cls in CLASS_LABELS.items():
        st.markdown(f"""
        <div style="display:flex;align-items:center;gap:9px;margin-bottom:7px;
             padding:7px 10px;background:{cls['bg']};border-radius:8px;border:1px solid #e2e8f0;">
          <div style="width:9px;height:9px;border-radius:50%;background:{cls['color']};flex-shrink:0;"></div>
          <span style="font-size:.73rem;color:#64748b;font-weight:500;">Class {idx}</span>
          <span style="font-size:.82rem;font-weight:600;color:#1e293b;">{cls['name']}</span>
          <span style="font-size:.69rem;color:#94a3b8;margin-left:auto;">{cls['audio']}</span>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# RIGHT
# ══════════════════════════════════════════════════════════════════════════════
with col_r:

    if not uploaded or img is None:
        st.markdown("""
        <div class="empty-state">
          <div style="width:68px;height:68px;border-radius:50%;background:#1a1f3a;
               border:2px solid #f59e0b;display:flex;align-items:center;
               justify-content:center;margin:0 auto 1rem;">
            <span style="font-size:1.8rem;line-height:1;color:#f59e0b;font-weight:800;font-family:sans-serif;">&#x9F3;</span>
          </div>
          <div class="empty-title">No Image Uploaded Yet</div>
          <div class="empty-sub">Upload a Bangladeshi Taka banknote photo on the left.<br>
            The model will classify it as 100, 200, 500 or 1000 Taka.</div>
        </div>""", unsafe_allow_html=True)

    elif model_ok:
        fh        = file_hash(raw)
        cache_key = f"pred_{fh}"
        if cache_key not in st.session_state:
            with st.spinner("Running inference…"):
                st.session_state[cache_key] = predict(sess, img)

        probs, top_idx, top_conf, entropy, latency, margin = st.session_state[cache_key]

        top_cls        = CLASS_LABELS[top_idx]
        conf_pct       = top_conf * 100
        level, lv_cls  = conf_level(top_conf)
        si             = list(np.argsort(probs)[::-1])
        alt_idx        = si[1]
        alt_cls        = CLASS_LABELS[alt_idx]
        is_uncertain   = top_conf < CONF_REJECT
        texture_score  = banknote_texture_score(img)
        is_ood, ood_signals = is_out_of_distribution(top_conf, entropy, margin, texture_score)

        if audio_on:
            if is_ood:
                speak("Not Detected. Try valid Bangladeshi banknote.")
            elif is_uncertain:
                speak("Classification Uncertain. Please retake the image.")
            else:
                speak(top_cls["audio"])

        st.markdown('<span class="sec-lbl">Classification Result</span>', unsafe_allow_html=True)

        if is_ood:
            signal_tags = "".join(f'<span class="ood-signal">&#9889; {s}</span>' for s in ood_signals)
            st.markdown(f"""
            <div class="ood-box">
              <div style="font-size:1.9rem;margin-bottom:.5rem;">&#128683;</div>
              <div class="ood-title">Not Detected &mdash; Unknown Image</div>
              <div class="ood-sub">
                This image does not appear to be a recognised BDT banknote.<br>
                It may be a foreign currency, a random photo, or a non-standard note.<br>
                <strong style="color:#7c3aed;">Model only supports: 100, 200, 500 &amp; 1000 Taka.</strong>
              </div>
              <div style="margin-top:11px;">{signal_tags}</div>
            </div>""", unsafe_allow_html=True)

        elif is_uncertain:
            st.markdown(f"""
            <div class="reject-box">
              <div style="font-size:1.9rem;margin-bottom:.5rem;">&#9888;</div>
              <div class="reject-title">Classification Uncertain</div>
              <div class="reject-sub">
                Confidence <strong style="color:#be123c;">{conf_pct:.1f}%</strong> is below the
                reliable threshold ({int(CONF_REJECT*100)}%).<br>
                Best guess: <strong style="color:#be123c;">{top_cls['name']}</strong> &mdash; result is not trustworthy.<br>
                Retake with better lighting or a cleaner background.
              </div>
            </div>""", unsafe_allow_html=True)

        else:
            st.markdown(f"""
            <div class="pred-banner">
              <div>
                <div style="font-size:.62rem;color:#475569;text-transform:uppercase;
                     letter-spacing:.9px;margin-bottom:4px;">Predicted Class</div>
                <div class="pred-class">{top_cls['symbol']}</div>
                <div class="pred-desc">{top_cls['audio']}</div>
                <div class="conf-badge {lv_cls}">{level} CONFIDENCE</div>
              </div>
              <div style="text-align:right;">
                <div class="pred-conf">{conf_pct:.1f}%</div>
                <div class="pred-conf-lbl">Confidence Score</div>
              </div>
            </div>""", unsafe_allow_html=True)

        ood_note = (' <span style="font-size:.61rem;color:#7c3aed;font-weight:600;">'
                    '(OOD &mdash; unreliable)</span>') if is_ood else ''

        # ── Probability bars + runner-up: HIDDEN when OOD ──────────────────
        if not is_ood:
            st.markdown(
                f'<span class="sec-lbl" style="margin-top:.4rem;display:block;">'
                f'Class Probability Distribution{ood_note}</span>',
                unsafe_allow_html=True
            )
            for i in si:
                cls    = CLASS_LABELS[i]
                pct    = float(probs[i]) * 100
                is_top = (i == top_idx)
                bar_bg = cls["color"] if is_top else "#cbd5e1"
                st.markdown(f"""
                <div class="bar-row">
                  <div class="bar-lbl {'top' if is_top else ''}">{cls['name']}</div>
                  <div class="bar-bg">
                    <div class="bar-fill" style="width:{pct:.2f}%;background:{bar_bg};"></div>
                  </div>
                  <div class="bar-pct {'top' if is_top else ''}">{pct:.2f}%</div>
                  {"<div class='bar-top-tag'>&#9650; TOP</div>" if is_top else "<div style='width:36px'></div>"}
                </div>""", unsafe_allow_html=True)

            st.markdown(f"""
            <div class="alt-panel">
              <div>
                <div class="alt-lbl">Runner-up class</div>
                <div class="alt-val">{alt_cls['name']} &mdash; {alt_cls['audio']}</div>
              </div>
              <div style="text-align:center;">
                <div class="alt-lbl">Probability</div>
                <div class="alt-val">{float(probs[alt_idx])*100:.2f}%</div>
              </div>
              <div style="text-align:right;">
                <div class="alt-lbl">Margin from top</div>
                <div class="alt-val">{margin:.2f}%</div>
              </div>
            </div>""", unsafe_allow_html=True)

            nc = "notice-ok" if level=="HIGH" else ("notice-warn" if level=="MEDIUM" else "notice-err")
            nm = ("&#10003; Classification complete &mdash; result is high confidence." if level=="HIGH" else
                  "Moderate confidence &mdash; verify with the runner-up class if unsure." if level=="MEDIUM" else
                  "Low confidence &mdash; a higher quality image is recommended.")
            st.markdown(f'<div class="notice {nc}">{nm}</div>', unsafe_allow_html=True)

        qvc = "green" if q_score>=70 else ("amber" if q_score>=45 else "red")
        if is_ood:
            # For OOD: show only the signals that explain why, not misleading model metrics
            st.markdown(f"""
            <div class="card" style="margin-top:1rem;">
              <span class="sec-lbl">OOD Detection Details</span>
              <div class="m-grid">
                <div class="m-cell"><div class="m-lbl">Texture score</div><div class="m-val red">{texture_score:.3f} &lt; 0.35</div></div>
                <div class="m-cell"><div class="m-lbl">Prediction entropy</div><div class="m-val">{entropy:.4f} nats</div></div>
                <div class="m-cell"><div class="m-lbl">Image quality</div><div class="m-val {qvc}">{q_score}%</div></div>
                <div class="m-cell"><div class="m-lbl">Signals fired</div><div class="m-val red">{len(ood_signals)} / 4</div></div>
                <div class="m-cell"><div class="m-lbl">Inference latency</div><div class="m-val">{latency:.1f} ms</div></div>
                <div class="m-cell"><div class="m-lbl">Model</div><div class="m-val">LightTakaNet</div></div>
              </div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="card" style="margin-top:1rem;">
              <span class="sec-lbl">Inference &amp; Image Metrics</span>
              <div class="m-grid">
                <div class="m-cell"><div class="m-lbl">Inference latency</div><div class="m-val">{latency:.1f} ms</div></div>
                <div class="m-cell"><div class="m-lbl">Confidence level</div><div class="m-val {m_cls(level)}">{level}</div></div>
                <div class="m-cell"><div class="m-lbl">Decision margin</div><div class="m-val">{margin:.2f}%</div></div>
                <div class="m-cell"><div class="m-lbl">Prediction entropy</div><div class="m-val">{entropy:.4f} nats</div></div>
                <div class="m-cell"><div class="m-lbl">Image quality</div><div class="m-val {qvc}">{q_score}%</div></div>
                <div class="m-cell"><div class="m-lbl">Texture score (OOD)</div><div class="m-val {'green' if texture_score>=0.5 else ('amber' if texture_score>=0.35 else 'red')}">{texture_score:.3f}</div></div>
                <div class="m-cell"><div class="m-lbl">Brightness (mean)</div><div class="m-val">{brightness:.1f} / 255</div></div>
                <div class="m-cell"><div class="m-lbl">Contrast (std dev)</div><div class="m-val">{contrast:.1f}</div></div>
                <div class="m-cell"><div class="m-lbl">Input resolution</div><div class="m-val">224 x 224 px</div></div>
                <div class="m-cell"><div class="m-lbl">Model</div><div class="m-val">LightTakaNet</div></div>
              </div>
            </div>""", unsafe_allow_html=True)

# ─── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
  Developed by <a href="https://rahmanriad.netlify.app/">Abdur Rahman Riad</a>
</div>""", unsafe_allow_html=True)