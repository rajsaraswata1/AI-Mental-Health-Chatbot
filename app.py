import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="AI Mental Health Chatbot",
    page_icon="🧠",
    layout="centered"
)

# -----------------------------
# CUSTOM CSS
# -----------------------------
st.markdown("""
<style>
.main {
    padding-top: 1rem;
}

.title {
    text-align: center;
    font-size: 3rem;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #9CA3AF;
    font-size: 1.1rem;
    margin-bottom: 25px;
}

.result-box {
    padding: 15px;
    border-radius: 12px;
    background-color: #1E293B;
    border: 1px solid #334155;
}

.footer {
    text-align:center;
    color:gray;
    font-size:14px;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# LOAD MODELS
# -----------------------------
@st.cache_resource
def load_models():
    classifier = joblib.load("chatbot_model.pkl")
    embedder = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )
    return classifier, embedder

classifier, embedding_model = load_models()

# -----------------------------
# HEADER
# -----------------------------
st.markdown(
    '<div class="title">🧠 AI Mental Health Chatbot</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Analyze emotional patterns from text using AI</div>',
    unsafe_allow_html=True
)

st.info(
    "⚠️ This tool is for educational purposes only and does not provide medical diagnosis."
)

st.divider()

# -----------------------------
# CHAT INPUT
# -----------------------------
user_input = st.chat_input(
    "Tell me how you're feeling today..."
)

if user_input:

    with st.chat_message("user"):
        st.write(user_input)

    # EMBEDDING
    embedding = embedding_model.encode(
        [user_input]
    )

    # PREDICTION
    prediction = classifier.predict(
        embedding
    )[0]

    probabilities = classifier.predict_proba(
        embedding
    )[0]

    confidence = float(
        np.max(probabilities) * 100
    )

    # RESPONSES
    responses = {
        "Depression":
        "You may be experiencing symptoms associated with depression. Consider reaching out to trusted people and seeking professional support if needed.",

        "Anxiety":
        "Your message reflects anxiety-related patterns. Breathing exercises and mindfulness practices may help.",

        "Stress":
        "You appear to be under stress. Taking breaks, exercising, and managing workload can help.",

        "Normal":
        "Your message suggests a generally healthy emotional state. Keep maintaining positive habits."
    }

    bot_reply = responses.get(
        prediction,
        "Unable to determine condition."
    )

    # ASSISTANT RESPONSE
    with st.chat_message("assistant"):

        st.success(
            f"Detected Condition: {prediction}"
        )

        st.metric(
            label="Confidence Score",
            value=f"{confidence:.2f}%"
        )

        st.write(bot_reply)

    # -----------------------------
    # CONFIDENCE BAR
    # -----------------------------
    st.subheader("📊 Prediction Confidence")

    fig, ax = plt.subplots(figsize=(7,4))

    ax.bar(
        classifier.classes_,
        probabilities
    )

    ax.set_ylabel("Probability")
    ax.set_xlabel("Mental Health Category")
    ax.set_title("Classification Probabilities")

    st.pyplot(fig)

# -----------------------------
# FOOTER
# -----------------------------
st.divider()

st.markdown(
    """
    <div class="footer">
    Built with ❤️ using Python, NLP, Sentence Transformers and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)