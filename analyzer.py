from transformers import pipeline

SENTIMENT_MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

sentiment_pipe = pipeline("sentiment-analysis", model=SENTIMENT_MODEL)


def analyze_sentiment(text):
    """문장의 긍정/부정 라벨과 점수를 반환"""
    result = sentiment_pipe(text, truncation=True)[0]
    return result["label"], result["score"]