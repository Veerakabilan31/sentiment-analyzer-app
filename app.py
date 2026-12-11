import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Sentiment Analyzer", page_icon="💬")

@st.cache_resource
def load_model():
    return pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    )

classifier = load_model()

st.title("💬 Sentiment Analyzer")
st.write("Type a review or sentence and the model will tell you if it sounds positive or negative.")

text = st.text_area("Your text:", height=120)

if st.button("Analyze"):
    if text.strip() == "":
        st.warning("Please type some text first.")
    else:
        result = classifier(text, truncation=True)[0]
        label = result["label"]
        score = result["score"]
        if score < 0.75:
            st.info(f"🤔 Unsure: leaning {label.lower()} ({score:.1%})")
        elif label == "POSITIVE":
            st.success(f"😊 Positive ({score:.1%} confident)")
        else:
            st.error(f"😞 Negative ({score:.1%} confident)")
        st.progress(float(score))
        st.caption("The bar shows the model's confidence in its label.")

st.caption("Model: DistilBERT fine-tuned on movie reviews (SST-2). It only knows positive or negative, so neutral text is forced into one side, and sarcasm can fool it.")