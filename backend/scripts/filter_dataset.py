"""Dataset kalite filtresi - sadece anlamli ornekleri tut."""
import json
import re
from pathlib import Path

JSONL_IN = Path(r"C:\Coding\VsCode\Education\docker\project_is_kanunu\training\dataset.jsonl")
JSONL_OUT = Path(r"C:\Coding\VsCode\Education\docker\project_is_kanunu\training\dataset_clean.jsonl")


def is_valid_example(ex: dict) -> tuple[bool, str]:
    """Ornek anlamli mi kontrol et."""
    user_content = ex["messages"][1]["content"]
    asst_content = ex["messages"][2]["content"]

    # Soru ayikla
    if "SORU:" not in user_content or "ALINAN BELGELER:" not in user_content:
        return False, "format hatasi"

    parts = user_content.split("ALINAN BELGELER:", 1)
    question = parts[0].replace("SORU:", "").strip()
    docs = parts[1].strip()

    # Soru en az 20 karakter
    if len(question) < 20:
        return False, f"soru cok kisa ({len(question)} kar)"

    # Doküman en az 100 karakter
    if len(docs) < 100:
        return False, f"doküman cok kisa ({len(docs)} kar)"

    # Soru soru isareti veya soru sozcugu icermeli
    question_lower = question.lower()
    question_markers = ["?", "ne", "nasil", "kac", "kim", "neden", "hangi", "ne zaman", "nasıl", "kaç"]
    if not any(m in question_lower for m in question_markers):
        return False, "soru formunda degil"

    # Soru Türkçe karakterli en az 1 kelime
    if len(question.split()) < 3:
        return False, "soru cok az kelime"

    return True, "ok"


def main():
    examples = []
    with open(JSONL_IN, "r", encoding="utf-8") as f:
        for line in f:
            examples.append(json.loads(line))

    print(f"Toplam: {len(examples)}")

    valid = []
    invalid_reasons = {}
    for ex in examples:
        ok, reason = is_valid_example(ex)
        if ok:
            valid.append(ex)
        else:
            invalid_reasons[reason] = invalid_reasons.get(reason, 0) + 1

    print(f"  Gecerli: {len(valid)}")
    print(f"  Gecersiz: {len(examples) - len(valid)}")
    print("\nGecersiz nedenler:")
    for r, c in sorted(invalid_reasons.items(), key=lambda x: -x[1]):
        print(f"  {r}: {c}")

    # Kaydet
    with open(JSONL_OUT, "w", encoding="utf-8") as f:
        for ex in valid:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"\nTemiz veri kaydedildi: {JSONL_OUT}")
    print(f"  Dosya: {JSONL_OUT.stat().st_size / 1024:.1f} KB")
    print(f"  Satir: {len(valid)}")

    # YETERLI/YETERSIZ dengesi
    yeterli = sum(1 for e in valid if "YETERLI" in e["messages"][2]["content"] and "YETERSIZ" not in e["messages"][2]["content"])
    yetersiz = len(valid) - yeterli
    print(f"  YETERLI: {yeterli}, YETERSIZ: {yetersiz}")


if __name__ == "__main__":
    main()
