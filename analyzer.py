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


def _overlaps(start, end, spans):
    """(start, end)가 spans 중 하나와 겹치는지 확인"""
    return any(start < s_end and end > s_start for s_start, s_end, _ in spans)


def mask_text(text):
    """원본 문장 기준으로 가릴 구간을 모아 한 번에 치환 (이메일/전화번호가 우선)"""
    # 1) 정규표현식 구간: 이메일 먼저, 전화번호는 이메일과 겹치지 않는 것만
    email_spans = [(m.start(), m.end(), "[EMAIL]") for m in EMAIL_PATTERN.finditer(text)]
    phone_spans = [
        (m.start(), m.end(), "[PHONE]")
        for m in PHONE_PATTERN.finditer(text)
        if not _overlaps(m.start(), m.end(), email_spans)
    ]
    regex_spans = email_spans + phone_spans

    # 2) NER 구간: 정규표현식 구간과 겹치지 않는 것만
    ner_spans = [
        (e["start"], e["end"], f"[{e['entity_group']}]")
        for e in ner_pipe(text)
        if e["entity_group"] in MASK_TARGETS
        and not _overlaps(e["start"], e["end"], regex_spans)
    ]

    # 3) 뒤에서부터 치환해야 앞쪽 글자 위치가 밀리지 않음
    spans = sorted(regex_spans + ner_spans, key=lambda s: s[0], reverse=True)
    for start, end, tag in spans:
        text = text[:start] + tag + text[end:]
    return text