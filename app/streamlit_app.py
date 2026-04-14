import streamlit as st
import sys
import os

# ── Path Setup ────────────────────────────────────────────────────────────────
APP_DIR  = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(APP_DIR)
sys.path.insert(0, BASE_DIR)

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="FeedbackLens", page_icon="🔍", layout="centered")

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
body, .stApp {
    background-color: #0D0D0F;
    color: #FFFFFF;
}
.glow-title {
    text-align: center;
    font-size: 3rem;
    font-weight: bold;
    text-shadow: 0 0 10px #4F8EF7, 0 0 20px #00D4FF;
    margin-bottom: 4px;
}
.subtitle {
    text-align: center;
    color: #A0A0C0;
    margin-bottom: 20px;
}
.stTextArea textarea {
    background-color: #1A1A1E !important;
    color: #E0E0E0 !important;
    border-radius: 10px !important;
}
.stButton>button {
    background: linear-gradient(45deg, #4F8EF7, #00D4FF);
    color: white;
    border-radius: 8px;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

# ── Load Model ────────────────────────────────────────────────────────────────
models_loaded = False
predict_all   = None

try:
    from src.predict import predict_all as _predict_all

    sentiment_m_dir = os.path.join(BASE_DIR, "models", "sentiment_model")
    absa_m_dir      = os.path.join(BASE_DIR, "models", "absa_model")

    if os.path.exists(sentiment_m_dir) and os.path.exists(absa_m_dir):
        predict_all   = _predict_all
        models_loaded = True
    else:
        missing = []
        if not os.path.exists(sentiment_m_dir):
            missing.append("models/sentiment_model")
        if not os.path.exists(absa_m_dir):
            missing.append("models/absa_model")
        st.warning("⚠️ Missing model folders: " + ", ".join(missing))

except Exception as e:
    st.error("Model loading error: " + str(e))

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="glow-title">FeedbackLens 🔍</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered sentiment &amp; aspect analysis</div>', unsafe_allow_html=True)

# ── Sidebar Examples ──────────────────────────────────────────────────────────
st.sidebar.title("💡 Try an Example")

st.sidebar.markdown("**Single aspect**")
single_examples = [
    "The food was absolutely delicious.",
    "The battery life on this laptop is terrible.",
    "Delivery was super fast and on time.",
]

st.sidebar.markdown("**Multiple aspects**")
multi_examples = [
    "The food was great but the service was really slow and rude.",
    "Shipping took forever, but the quality of the product is amazing and the price is fair.",
    "The packaging was beautiful and delivery was on time, but the battery died after one day.",
]

def set_text(ex):
    st.session_state["review_input"] = ex

for ex in single_examples:
    label = ex[:52] + "..." if len(ex) > 52 else ex
    st.sidebar.button(label, on_click=set_text, args=(ex,), key="s_" + ex[:20])

for ex in multi_examples:
    label = ex[:52] + "..." if len(ex) > 52 else ex
    st.sidebar.button(label, on_click=set_text, args=(ex,), key="m_" + ex[:20])

# ── Input ─────────────────────────────────────────────────────────────────────
text_input = st.text_area(
    "Enter Review",
    key="review_input",
    placeholder="Type or paste a customer review here...",
    height=150,
)

# ── Analyze ───────────────────────────────────────────────────────────────────
if st.button("Analyze Review"):

    if not text_input.strip():
        st.error("Please enter a review.")

    elif not models_loaded or predict_all is None:
        st.error(
            "Models not loaded. Make sure these folders exist:\n"
            + "  • " + os.path.join(BASE_DIR, "models", "sentiment_model") + "\n"
            + "  • " + os.path.join(BASE_DIR, "models", "absa_model")
        )

    else:
        with st.spinner("Analyzing..."):
            try:
                results = predict_all(text_input)

                # colour maps — defined as plain dicts, no f-string escaping needed
                label_colors = {
                    "Positive": "#00E676",
                    "Negative": "#FF3D00",
                    "Neutral":  "#9E9E9E",
                }
                bg_colors = {
                    "Positive": "rgba(0,230,118,0.08)",
                    "Negative": "rgba(255,61,0,0.08)",
                    "Neutral":  "rgba(158,158,158,0.08)",
                }

                # ── Overall Sentiment ─────────────────────────────────────────
                overall    = results.get("overall", {})
                ov_label   = overall.get("label", "Unknown")
                ov_conf    = overall.get("confidence", 0.0)
                ov_color   = label_colors.get(ov_label, "#ffffff")
                ov_bg      = bg_colors.get(ov_label, "transparent")

                st.markdown(
                    "<div style='background:" + ov_bg + ";border-radius:14px;"
                    "padding:20px;text-align:center;margin-bottom:16px;'>"
                    "<div style='color:#888;margin-bottom:6px;'>Overall Sentiment</div>"
                    "<div style='color:" + ov_color + ";font-size:2.2rem;font-weight:bold;'>"
                    + ov_label.upper() +
                    "</div>"
                    "<div style='color:#aaa;font-size:1rem;margin-top:4px;'>"
                    + str(round(ov_conf * 100, 1)) + "% confidence"
                    "</div></div>",
                    unsafe_allow_html=True,
                )

                # ── Score Breakdown ───────────────────────────────────────────
                scores = overall.get("all_scores", {})
                if scores:
                    st.markdown("#### Score Breakdown")
                    cols = st.columns(3)
                    for col, (k, v) in zip(cols, scores.items()):
                        k_color = label_colors.get(k, "#ffffff")
                        col.markdown(
                            "<div style='text-align:center;'>"
                            "<div style='color:" + k_color + ";font-weight:bold;'>" + k + "</div>"
                            "<div style='font-size:1.4rem;'>" + str(round(v * 100, 1)) + "%</div>"
                            "</div>",
                            unsafe_allow_html=True,
                        )

                # ── Aspect Analysis ───────────────────────────────────────────
                st.markdown("#### Aspect-Level Breakdown")
                aspects = results.get("aspects", [])

                if not aspects:
                    st.info("No specific aspects detected in this review.")
                else:
                    for asp in aspects:
                        name    = asp.get("aspect", "Unknown")
                        a_label = asp.get("label", "Neutral")
                        a_conf  = asp.get("confidence", 0.0)
                        a_color = label_colors.get(a_label, "#ffffff")

                        st.markdown(
                            "<div style='background:#1F1F24;border-radius:10px;"
                            "padding:12px 16px;margin-bottom:10px;"
                            "display:flex;justify-content:space-between;align-items:center;'>"
                            "<span style='font-weight:bold;text-transform:uppercase;letter-spacing:1px;'>"
                            + name +
                            "</span>"
                            "<span style='color:" + a_color + ";font-weight:bold;'>"
                            + a_label +
                            " <span style='color:#888;font-size:0.85rem;'>(" + str(round(a_conf * 100, 1)) + "%)</span>"
                            "</span></div>",
                            unsafe_allow_html=True,
                        )

            except Exception as e:
                st.error("Error during prediction: " + str(e))

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    "<hr><center style='color:#555;font-size:0.8rem;'>"
    "Built with Streamlit · spaCy · HuggingFace Transformers"
    "</center>",
    unsafe_allow_html=True,
)