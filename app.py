import streamlit as st
import pickle
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_LEN = 120

@st.cache_resource
def load_artifacts():
    model = load_model("model/news_rnn_model.h5")
    tokenizer = pickle.load(open("model/tokenizer.pkl", "rb"))
    encoder = pickle.load(open("model/encoder.pkl", "rb"))
    return model, tokenizer, encoder


model, tokenizer, encoder = load_artifacts()

def predict(text, top_k=3):
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=MAX_LEN)

    probs = model.predict(padded)[0]

    top_idx = probs.argsort()[-top_k:][::-1]
    labels = encoder.inverse_transform(top_idx)
    confidences = probs[top_idx]

    return list(zip(labels, confidences))


st.set_page_config(
    page_title="News Classifier",
    page_icon="📰",
    layout="centered"
)

st.title("📰 News Category Classifier")

st.caption(
    "Classify news headlines into categories using a trained Recurrent Neural Network."
)

st.divider()

text = st.text_area(
    "Headline",
    placeholder="Enter a news headline...",
    height=80,
)

predict_button = st.button(
    "Predict Category",
    use_container_width=True
)

if predict_button:

    if text.strip() == "":
        st.warning("Enter a headline first.")
        st.stop()

    with st.spinner("Analyzing headline..."):
        results = predict(text)

    top_label, top_conf = results[0]

    st.divider()

    st.subheader("Prediction")

    col1, col2 = st.columns([3, 1])

    with col1:
        st.markdown(f"### {top_label}")

    with col2:
        st.metric("Confidence", f"{top_conf:.1%}")

    st.progress(float(top_conf))

    st.subheader("Other Possible Categories")

    for label, prob in results[1:]:
        col1, col2 = st.columns([3,1])

        with col1:
            st.write(label)

        with col2:
            st.write(f"{prob:.1%}")

        st.progress(float(prob))