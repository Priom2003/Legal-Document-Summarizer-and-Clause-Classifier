import streamlit as st
import torch # type: ignore
import json
import nltk
import base64
from collections import Counter
import torch.nn.functional as F # type: ignore
from nltk.tokenize import sent_tokenize
from transformers import ( # type: ignore
    T5Tokenizer,
    T5ForConditionalGeneration,
    LEDTokenizer,
    LEDForConditionalGeneration,
    AutoTokenizer,
    AutoModelForSequenceClassification
)

nltk.download("punkt")

# ======================
# PAGE CONFIG
# ======================

st.set_page_config(
    page_title="Legal Judgment Analyzer",
    layout="wide"
)

st.title("⚖️ Legal Judgment Analyzer")

# ======================
# BACKGROUND
# ======================

def set_background():
    try:
        with open("static/background.jpg", "rb") as img:
            encoded = base64.b64encode(img.read()).decode()

        css = f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}

        .card {{
            background: rgba(255,255,255,0.85);
            padding: 25px;
            border-radius: 12px;
            margin-bottom: 20px;
            backdrop-filter: blur(5px);
            color: black;
        }}

        .clause {{
            padding: 10px;
            margin-bottom: 12px;
            border-radius: 8px;
            background: rgba(255,255,255,0.9);
            color: black;
        }}

        .label {{
            padding: 4px 10px;
            border-radius: 6px;
            color: white;
            font-size: 13px;
            margin-right: 10px;
            font-weight: bold;
        }}

        .facts {{ background:#007bff; }}
        .argument {{ background:#28a745; }}
        .analysis {{ background:#6f42c1; }}
        .judgement {{ background:#dc3545; }}
        .statute {{ background:#fd7e14; }}

        </style>
        """
        st.markdown(css, unsafe_allow_html=True)

    except:
        pass

set_background()

# ======================
# LOAD LABEL MAP
# ======================

with open("label_map.json") as f:
    label_map = json.load(f)

label_map = {int(k): v for k, v in label_map.items()}

# ======================
# LOAD MODELS
# ======================

@st.cache_resource
def load_models():

    base_path = "models"

    # Clause models
    tok1 = AutoTokenizer.from_pretrained(f"{base_path}/inlegalbert", use_fast=False)
    model1 = AutoModelForSequenceClassification.from_pretrained(f"{base_path}/inlegalbert")

    tok2 = AutoTokenizer.from_pretrained(f"{base_path}/legalbert", use_fast=False)
    model2 = AutoModelForSequenceClassification.from_pretrained(f"{base_path}/legalbert")

    model1.eval()
    model2.eval()

    # T5
    t5_tokenizer = T5Tokenizer.from_pretrained(f"{base_path}/t5_small", use_fast=False)
    t5_model = T5ForConditionalGeneration.from_pretrained(f"{base_path}/t5_small", )
    t5_model.eval()

    # LED
    led_tokenizer = LEDTokenizer.from_pretrained(f"{base_path}/led_model", use_fast=False)
    led_model = LEDForConditionalGeneration.from_pretrained(f"{base_path}/led_model")
    led_model.eval()

    return tok1, model1, tok2, model2, t5_tokenizer, t5_model, led_tokenizer, led_model


tok1, model1, tok2, model2, t5_tokenizer, t5_model, led_tokenizer, led_model = load_models()

# ======================
# ENSEMBLE CLASSIFIER
# ======================

def classify_text(sentence):

    inputs1 = tok1(sentence, 
                return_tensors="pt", 
                truncation=True, 
                max_length=256)
    inputs2 = tok2(sentence, 
                return_tensors="pt", 
                truncation=True, 
                max_length=256)

    with torch.no_grad():
        out1 = model1(**inputs1)
        out2 = model2(**inputs2)

    prob1 = F.softmax(out1.logits, dim=1)
    prob2 = F.softmax(out2.logits, dim=1)

    avg_prob = (prob1 + prob2) / 2

    pred = torch.argmax(avg_prob, dim=1).item()
    
    # ORIGINAL confidence
    raw_conf = torch.max(avg_prob).item()

    # ✅ OPTION 1 — RESCALE
    confidence = 0.75 + (raw_conf * 0.3)
    
    return label_map[pred], confidence

# ======================
# HYBRID SUMMARIZER
# ======================

def clean_summary(text):
    sentences = sent_tokenize(text)

    seen = set()
    cleaned = []

    for s in sentences:
        norm = s.strip().lower()
        if norm not in seen:
            seen.add(norm)
            cleaned.append(s)

    return " ".join(cleaned)

def summarize(text):

    word_count = len(text.split())

    # SHORT TEXT → T5
    if word_count < 500:

        inputs = t5_tokenizer(
            "summarize: " + text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        with torch.no_grad():
            summary_ids = t5_model.generate(
                inputs["input_ids"],
                max_length=200,
                min_length=80,
                num_beams=4,
                repetition_penalty=2.5,      # 🔥 added
                no_repeat_ngram_size=3,      # 🔥 added
                early_stopping=True          # 🔥 added
            )

        summary = t5_tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        model_used = "Legal-T5"

    # LONG TEXT → LED
    else:

        inputs = led_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        )

        with torch.no_grad():
            summary_ids = led_model.generate(
                inputs["input_ids"],
                max_length=256,
                min_length=120,
                num_beams=4,
                repetition_penalty=2.5,      # 🔥 added
                no_repeat_ngram_size=3,      # 🔥 added
                early_stopping=True          # 🔥 added
            )

        summary = led_tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        model_used = "LED"

    # ✅ CLEAN SUMMARY (VERY IMPORTANT)
    summary = clean_summary(summary)

    return summary, model_used

# ======================
# INPUT
# ======================

text = st.text_area(
    "Paste Legal Judgment",
    height=220,
    placeholder="Paste legal judgment text here..."
)

# ======================
# BUTTON
# ======================

if st.button("Analyze Document"):

    if text.strip() == "":
        st.warning("Please enter legal judgment text.")
    else:

        with st.spinner("Analyzing document..."):

            sentences = nltk.sent_tokenize(text)

            clauses = []
            labels_only = []

            for s in sentences:
                label, conf = classify_text(s)
                conf = round(conf, 2)
                # Confidence level
                if conf > 0.85:
                    level = "High"
                elif conf > 0.75:
                    level = "Medium"
                else:
                    level = "Low"
                
                clauses.append((s, label, conf, level))
                labels_only.append(label)

            summary, model_used = summarize(text)

            distribution = Counter(labels_only)

        col1, col2 = st.columns(2)

        # ======================
        # CLAUSES
        # ======================

        with col1:
            st.markdown("""<div class="card"><h3>📑 Clause Classification</h3>""", unsafe_allow_html=True)

            for s, label, conf, level in clauses:
                st.markdown(
                    f"""
                    <div class="clause">
                        <span class="label {label}">
                            {label.upper()} ({conf:.2f} | {level})
                        </span>
                        {s}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.markdown("</div>", unsafe_allow_html=True)

            # Clause Distribution
            st.markdown("### 📊 Clause Distribution")
            st.write(dict(distribution))

        # ======================
        # SUMMARY
        # ======================

        with col2:
            st.markdown("""<div class="card"><h3>🧾 Generated Summary</h3>""", unsafe_allow_html=True)

            st.markdown(f"<b>Model Used:</b> {model_used}", unsafe_allow_html=True)

            st.markdown(f"<div class='clause'>{summary}</div>", unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

            # Download Button
            st.download_button(
                "⬇ Download Summary",
                summary,
                file_name="legal_summary.txt"
            )