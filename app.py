
import streamlit as st
import joblib
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="centered",
    initial_sidebar_state="collapsed"
)

MODEL_PATH = Path(__file__).parent / "sms_spam_pipeline.joblib"


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
    .block-container {
        max-width: 850px;
        padding-top: 3rem;
        padding-bottom: 2rem;
    }

    .main-title {
        font-size: 2.5rem;
        font-weight: 750;
        text-align: center;
        margin-bottom: 0.4rem;
    }

    .subtitle {
        text-align: center;
        color: #9CA3AF;
        margin-bottom: 2rem;
        font-size: 1rem;
    }

    .section-label {
        font-size: 1rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }

    .result-box {
        padding: 1.1rem;
        border-radius: 12px;
        margin-top: 1rem;
        font-size: 1.05rem;
        font-weight: 600;
    }

    .spam {
        background-color: rgba(239, 68, 68, 0.14);
        border: 1px solid rgba(239, 68, 68, 0.45);
        color: #F87171;
    }

    .ham {
        background-color: rgba(34, 197, 94, 0.14);
        border: 1px solid rgba(34, 197, 94, 0.45);
        color: #4ADE80;
    }

    .footer {
        text-align: center;
        color: #808080;
        font-size: 0.8rem;
        margin-top: 2.5rem;
    }

    div.stButton > button {
        border-radius: 8px;
        font-weight: 600;
        min-height: 2.7rem;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# MODEL LOADING
# ==========================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


try:
    model = load_model()

except Exception as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()


# ==========================================
# SESSION STATE
# ==========================================

if "sms_input" not in st.session_state:
    st.session_state.sms_input = ""

if "prediction" not in st.session_state:
    st.session_state.prediction = None


def clear_input():
    st.session_state.sms_input = ""
    st.session_state.prediction = None


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">📩 SMS Spam Detector</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Detect unwanted spam messages using Natural Language '
    'Processing and Machine Learning.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# INPUT SECTION
# ==========================================

st.markdown(
    '<div class="section-label">Enter your SMS message</div>',
    unsafe_allow_html=True
)

sms_text = st.text_area(
    "SMS message",
    key="sms_input",
    placeholder=(
        "Example: Congratulations! You have won a free prize. "
        "Call now to claim your reward..."
    ),
    height=160,
    max_chars=5000,
    label_visibility="collapsed"
)

st.caption(f"Characters: {len(sms_text)} / 5000")


# ==========================================
# ACTION BUTTONS
# ==========================================

predict_col, clear_col = st.columns([3, 1])

with predict_col:
    predict_clicked = st.button(
        "🔍 Analyze Message",
        type="primary",
        use_container_width=True
    )

with clear_col:
    st.button(
        "↺ Clear",
        on_click=clear_input,
        use_container_width=True
    )


# ==========================================
# PREDICTION
# ==========================================

if predict_clicked:

    if not sms_text.strip():
        st.warning("Please enter an SMS message before analyzing.")

        st.session_state.prediction = None

    else:
        try:
            result = model.predict([sms_text.strip()])[0]
            st.session_state.prediction = result

        except Exception as error:
            st.session_state.prediction = None
            st.error(f"Prediction failed: {error}")


# ==========================================
# RESULT SECTION
# ==========================================

if st.session_state.prediction is not None:

    result = st.session_state.prediction

    st.divider()
    st.subheader("Analysis Result")

    if result == 1:
        st.markdown(
            '<div class="result-box spam">'
            '🚨 Spam Message Detected'
            '</div>',
            unsafe_allow_html=True
        )

        st.caption(
            "The classifier identified this message as spam."
        )

    elif result == 0:
        st.markdown(
            '<div class="result-box ham">'
            '✅ This message appears to be legitimate.'
            '</div>',
            unsafe_allow_html=True
        )

        st.caption(
            "The classifier identified this message as legitimate."
        )

    else:
        st.error(
            f"Unexpected prediction label: {result}"
        )


# ==========================================
# MODEL INFORMATION
# ==========================================

with st.expander("About this project", expanded=False):
    st.write("""
    This application uses a machine learning pipeline to classify
    SMS messages as spam or legitimate.

    **Model architecture**
    - Text representation: TF-IDF
    - Classification algorithm: Linear Support Vector Classifier
    - Prediction: Binary classification

    The complete trained pipeline performs text vectorization
    and classification during inference.

    **Note:** Predictions are automated estimates and may not
    always be correct.
    """)


# ==========================================
# FOOTER
# ==========================================

st.markdown(
    '<div class="footer">'
    'Machine Learning Project · NLP · TF-IDF · LinearSVC'
    '</div>',
    unsafe_allow_html=True
)
