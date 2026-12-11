# Sentiment Analyzer (Live App)

**[Try the live app](https://veera-sentiment-analyzer.streamlit.app/)**

Classifies text as positive or negative using a pretrained DistilBERT model from Hugging Face, served with Streamlit.

## How it works
- Model: distilbert/distilbert-base-uncased-finetuned-sst-2-english (trained on movie reviews)
- Predictions below 75% confidence are shown as "Unsure"

## What I found when I tried to break it
- Handled negation ("not bad at all") correctly
- Fooled by sarcasm: "what a surprise, the train is late again" was labelled positive (87.8%)
- Cannot say "neutral": a plain factual sentence was forced to positive (98.3%)

## Limitations
- Only two labels (positive or negative)
- Trained on movie reviews, so it may be weaker on other kinds of text
- Confidence is not accuracy: wrong answers can still score high

## Run locally
pip install -r requirements.txt
streamlit run app.py

## Tools
Python, Hugging Face Transformers, PyTorch, Streamlit
