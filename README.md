# Text Privacy & Sentiment Analyzer

영어 문장을 입력하면 **감정(긍정/부정)을 분석**하고, 문장 속 **개인정보(이름, 기관, 장소, 이메일, 전화번호)를 자동으로 가려주는** 프로그램입니다.

## 데모

![demo](images/demo.png)

## 사용한 패키지와 버전

| 패키지 | 버전 |
|---|---|
| Python | 3.13 (Google Colab 기준) |
| transformers | 5.24.1 |
| torch | 2.14.1 |

설치:

```bash
pip install -r requirements.txt
```

## 실행 방법

```bash
# 문장을 직접 입력 (q를 입력하면 종료)
python main.py

# 파일(한 줄에 한 문장)을 한 번에 처리
python main.py sample.txt
```

Google Colab에서도 실행할 수 있습니다.

```python
!git clone https://github.com/rkdwlgh0714/text-privacy-sentiment.git
%cd text-privacy-sentiment
!pip install transformers
!python main.py sample.txt
```

## 동작 방식

1. `distilbert-base-uncased-finetuned-sst-2-english` 모델로 감정 분석
2. 정규표현식으로 이메일, 전화번호를 찾아 `[EMAIL]`, `[PHONE]`으로 대체
3. `bert-large-cased-finetuned-conll03-english` 모델(NER)로 사람, 기관, 장소를 찾아 `[PER]`, `[ORG]`, `[LOC]`으로 대체
4. 원본 문장 기준으로 구간을 모아 한 번에 치환하며, 겹치는 구간은 이메일/전화번호를 우선 처리

## 한계

- 영어 문장만 지원합니다.
- NER 모델이 일부 이름이나 기관을 놓칠 수 있습니다.
- 감정 분석 모델은 긍정/부정만 분류하므로, 중립적인 문장도 한쪽으로 분류될 수 있습니다.

## 참고 자료

- Open Source SW 수업 Lecture 12 (Huggingface), JaKeoung Koo, Gachon University
- Hugging Face Transformers 문서: https://huggingface.co/docs/transformers
- 감정 분석 모델: https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english
- NER 모델: https://huggingface.co/dbmdz/bert-large-cased-finetuned-conll03-english