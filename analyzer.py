import re
from transformers import pipeline

SENTIMENT_MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
NER_MODEL = "dbmdz/bert-large-cased-finetuned-conll03-english"

# 마스킹할 개체 종류: 사람, 기관, 장소
MASK_TARGETS = {"PER", "ORG", "LOC"}

EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_PATTERN = re.compile(
    r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{2,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{4}"
)

sentiment_pipe = pipeline("sentiment-analysis", model=SENTIMENT_MODEL)
ner_pipe = pipeline("ner", model=NER_MODEL, aggregation_strategy="simple")


def analyze_sentiment(text):
    """문장의 긍정/부정 라벨과 점수를 반환"""
    result = sentiment_pipe(text, truncation=True)[0]
    return result["label"], result["score"]


def mask_pattern(text):
    """이메일, 전화번호를 정규표현식으로 가림"""
    text = EMAIL_PATTERN.sub("[EMAIL]", text)
    text = PHONE_PATTERN.sub("[PHONE]", text)
    return text


def mask_entities(text):
    """NER로 찾은 이름, 기관, 장소를 가림"""
    entities = ner_pipe(text)
    # 뒤에서부터 바꿔야 앞쪽 글자 위치가 밀리지 않음
    for e in sorted(entities, key=lambda x: x["start"], reverse=True):
        if e["entity_group"] in MASK_TARGETS:
            text = text[:e["start"]] + f"[{e['entity_group']}]" + text[e["end"]:]
    return text


def mask_text(text):
    """이메일/전화번호 → 이름/기관/장소 순서로 모두 가림"""
    return mask_entities(mask_pattern(text))