"""Test dataset generation on small batch."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.generate_dataset import build_training_example, get_kanun_chunks
import json


if __name__ == "__main__":
    pdf = sys.argv[1] if len(sys.argv) > 1 else r"..\1.5.4857.pdf"
    pdf = str(Path(pdf).resolve())

    print(f"PDF: {pdf}")
    chunks = get_kanun_chunks(pdf)
    print(f"{len(chunks)} madde bulundu\n")

    print("Ilk 5 maddeden ornek uretiliyor (test)...")
    all_examples = []
    for i in range(min(5, len(chunks))):
        print(f"\n--- Madde {chunks[i]['article']} ---")
        examples = build_training_example(chunks, i)
        if examples:
            all_examples.extend(examples)
            for j, ex in enumerate(examples, 1):
                user_msg = ex["messages"][1]["content"]
                asst_msg = ex["messages"][2]["content"]
                print(f"\n[Ornek {j}] {asst_msg[:50]}")
                print(f"  USER: {user_msg[:300]}...")
                print(f"  ASSISTANT: {asst_msg}")

    print(f"\n\n=== Ozet: {len(all_examples)} ornek uretildi ===")

    # İlk örneği JSON olarak göster
    if all_examples:
        print("\nIlk ornek (JSONL formatinda):")
        print(json.dumps(all_examples[0], ensure_ascii=False))
