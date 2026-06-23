"""Dataset kalite kontrolu."""
import json
import sys
from pathlib import Path

JSONL = Path(r"C:\Coding\VsCode\Education\docker\project_is_kanunu\training\dataset.jsonl")

examples = []
with open(JSONL, "r", encoding="utf-8") as f:
    for line in f:
        examples.append(json.loads(line))

print(f"Toplam ornek: {len(examples)}\n")
print("Ilk 3 ornek (YETERLI):\n" + "=" * 60)

yeterli_count = 0
yetersiz_count = 0
for ex in examples:
    if "YETERLI" in ex["messages"][2]["content"]:
        yeterli_count += 1
    else:
        yetersiz_count += 1

print(f"YETERLI: {yeterli_count}")
print(f"YETERSIZ: {yetersiz_count}")
print(f"Denge: {yeterli_count / len(examples) * 100:.0f}% / {yetersiz_count / len(examples) * 100:.0f}%\n")

shown = 0
for i, ex in enumerate(examples):
    if shown >= 3:
        break
    if "YETERLI" not in ex["messages"][2]["content"]:
        continue
    print(f"\n--- Ornek {i+1} ---")
    user_content = ex["messages"][1]["content"]
    asst_content = ex["messages"][2]["content"]
    # Soru ve dokümanı ayir
    if "SORU:" in user_content:
        parts = user_content.split("ALINAN BELGELER:", 1)
        print(f"SORU: {parts[0].replace('SORU:', '').strip()[:150]}")
        print(f"  DOCS: {parts[1].strip()[:200]}...")
    print(f"  ETIKET: {asst_content}")
    shown += 1

print("\n\nIlk 2 ornek (YETERSIZ):\n" + "=" * 60)
shown = 0
for i, ex in enumerate(examples):
    if shown >= 2:
        break
    if "YETERSIZ" not in ex["messages"][2]["content"]:
        continue
    print(f"\n--- Ornek {i+1} ---")
    user_content = ex["messages"][1]["content"]
    asst_content = ex["messages"][2]["content"]
    if "SORU:" in user_content:
        parts = user_content.split("ALINAN BELGELER:", 1)
        print(f"SORU: {parts[0].replace('SORU:', '').strip()[:150]}")
        print(f"  DOCS: {parts[1].strip()[:200]}...")
    print(f"  ETIKET: {asst_content}")
    shown += 1

print(f"\n\n=== Toplam: {len(examples)} ornek, fine-tune icin hazir ===")
