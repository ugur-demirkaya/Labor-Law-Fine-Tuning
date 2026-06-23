"""Debug single example generation."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.generate_dataset import (
    build_training_example, get_kanun_chunks, generate_with_ollama, parse_response
)

pdf = r"..\1.5.4857.pdf"
chunks = get_kanun_chunks(pdf)
print(f"{len(chunks)} chunk")
print(f"İlk chunk: Madde {chunks[0]['article']}, {len(chunks[0]['content'])} karakter")
print(f"İçerik önizleme: {chunks[0]['content'][:200]}")

# Direkt Ollama'dan iste
prompt = f"""KANUN MADDESI (Madde {chunks[0]['article']}):
{chunks[0]['content'][:500]}

Bu maddeye dayanarak bir soru ve cevap uret. JSON formatinda:
{{
  "question": "Bu maddeyle ilgili spesifik bir soru",
  "sufficient_docs": "Soruyu cevaplayacak kanun metni",
  "insufficient_docs": "Alakasiz baska bir konu metni"
}}"""

print("\n--- Ollama cagiriliyor ---")
raw = generate_with_ollama(prompt)
print(f"Ham cevap uzunlugu: {len(raw)}")
print(f"Ham cevap (ilk 500 karakter): {raw[:500]}")

print("\n--- Parse ediliyor ---")
parsed = parse_response(raw)
print(f"Parse sonucu: {json.dumps(parsed, ensure_ascii=False, indent=2) if parsed else 'None'}")
