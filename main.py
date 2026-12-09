import sys
from analyzer import analyze_sentiment, mask_text


def process(text):
    label, score = analyze_sentiment(text)
    print(f"Sentiment : {label} ({score:.4f})")
    print(f"Masked    : {mask_text(text)}")


def main():
    # 파일 경로를 인자로 주면 한 줄씩 처리
    if len(sys.argv) > 1:
        with open(sys.argv[1], "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    print(f"Input     : {line}")
                    process(line)
                    print()
    # 인자가 없으면 직접 입력
    else:
        print("Enter an English sentence (type 'q' to quit)")
        while True:
            text = input("> ").strip()
            if text.lower() == "q":
                break
            if text:
                process(text)


if __name__ == "__main__":
    main()