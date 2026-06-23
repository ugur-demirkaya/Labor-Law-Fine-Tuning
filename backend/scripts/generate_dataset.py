"""Sentetik eğitim verisi üret — fine-tune için.

Ollama qwen2.5:7b ile İş Kanunu maddelerinden:
- Soru + cevaplanabilen belgeler (YETERLI)
- Soru + alakasız belgeler (YETERSIZ)

Üretir: training/dataset.jsonl
"""
import json
import re
import time
from pathlib import Path

import httpx

from app.config import settings
from app.ingestion.embedder import get_embeddings, get_qdrant_client
from app.ingestion.chunker import chunk_with_article_detection
from app.ingestion.loader import extract_text_from_pdf


DATA_GENERATION_PROMPT = """Sen Türk İş Kanunu (4857 sayılı) üzerine uzman bir hukuk asistanısın.

Verilen KANUN MADDESİ'ne dayanarak şu JSON'ı üret:
{
  "question": "Bu maddeyle doğrudan ilgili, kullanıcının sorabileceği gerçekçi bir soru (Türkçe)",
  "sufficient_docs": "Soruyu eksiksiz cevaplayacak şekilde, kanun maddesinden ilgili kısımların aynısı (3-4 paragraf)",
  "insufficient_docs": "Soruyu cevaplamaya YETMEYEN, alakasız başka bir kanun maddesinden alıntı (2-3 paragraf)"
}

Kurallar:
1. Sadece JSON döndür.
2. Soru spesifik olsun, "kıdem tazminatı nasıl hesaplanır" gibi.
3. sufficient_docs gerçekten cevabı içersin.
4. insufficient_docs alakasız olsun (başka bir konu hakkında).
5. Türkçe karakterler korunsun."""


def get_kanun_chunks(pdf_path: str) -> list[dict]:
    """PDF'ten kanun maddelerini çıkarır."""
    text = extract_text_from_pdf(pdf_path)
    docs = chunk_with_article_detection(text)

    chunks = []
    for doc in docs:
        article = doc.metadata.get("article", "")
        if article and doc.page_content.strip():
            chunks.append({
                "article": article,
                "content": doc.page_content.strip(),
            })
    return chunks


def generate_with_ollama(prompt: str, model: str = None) -> str:
    """Ollama API ile tek bir completion yapar.

    Default olarak qwen2.5:1.5b kullanır (veri üretimi için yeterli, hızlı).
    """
    if model is None:
        model = "qwen2.5:1.5b"

    response = httpx.post(
        f"{settings.ollama_url}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.7,
                "num_predict": 1024,
            },
        },
        timeout=120.0,
    )
    response.raise_for_status()
    data = response.json()
    return data.get("response", "")


def parse_response(raw: str) -> dict | None:
    """JSON parse eder, hata durumunda None."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    json_match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", cleaned, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass
    return None


def _to_text(value) -> str:
    """LLM çıktısı string, dict veya list olabilir; her durumda text'e çevir."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return " ".join(_to_text(v) for v in value).strip()
    if isinstance(value, dict):
        # Nested dict ise değerlerini birleştir
        parts = []
        for k, v in value.items():
            text = _to_text(v)
            if text:
                parts.append(f"{k}: {text}")
        return "\n".join(parts).strip()
    return str(value).strip()


def build_training_example(chunks: list[dict], idx: int) -> dict | None:
    """Tek bir madde için 1-2 eğitim örneği üretir.

    Hem YETERLI hem YETERSIZ varyasyonu üretebilir.
    """
    base_chunk = chunks[idx]
    base_article = base_chunk["article"]
    base_content = base_chunk["content"]

    # Farklı bir madde seç (YETERSIZ için)
    other_idx = (idx + len(chunks) // 2) % len(chunks)
    other_chunk = chunks[other_idx]
    other_article = other_chunk["article"]
    other_content = other_chunk["content"]

    # Prompt: LLM'in insufficient_docs üretmesini zorla
    prompt = f"""ANA KANUN MADDESİ (Madde {base_article}) - BU MADDEDEN SORU ÜRET:
{base_content}

DİĞER MADDE (Madde {other_article}) - ALAKASIZ, sadece insufficient_docs için:
{other_content}

GÖREV:
1. "question": ANA MADDEDEN (Madde {base_article}) türetilen, spesifik ve gerçekçi bir Türkçe hukuk sorusu. SORU MUTLAKA Madde {base_article} ile ilgili olmalı.
2. "sufficient_docs": ANA MADDENİN TAM METNİNİ kopyala. Bu belge soruyu cevaplamaya YETER.
3. "insufficient_docs": DİĞER MADDENİN TAM METNİNİ kopyala. Bu belge soruyu cevaplamaya YETMEZ.

Sadece şu JSON'ı döndür:
{{"question": "Madde {base_article} ile ilgili spesifik soru", "sufficient_docs": "Madde {base_article} tam metni", "insufficient_docs": "Madde {other_article} tam metni"}}"""

    raw = generate_with_ollama(prompt)
    parsed = parse_response(raw)

    if not parsed:
        return None

    question = _to_text(parsed.get("question"))
    sufficient = _to_text(parsed.get("sufficient_docs"))
    insufficient = _to_text(parsed.get("insufficient_docs"))

    # Fallback: insufficient_docs boşsa otomatik doldur
    if not insufficient or len(insufficient) < 50:
        insufficient = other_content

    if not (question and sufficient and insufficient):
        return None

    if len(sufficient) < 50 or len(insufficient) < 50:
        return None

    # YETERLI örneği
    yeterli = {
        "messages": [
            {
                "role": "system",
                "content": "Sen bir retrieval kalite değerlendiricisin. Verilen SORU ve ALINAN BELGELERİ değerlendir. Cevabın 'YETERLI: açıklama' veya 'YETERSIZ: açıklama' formatında olsun."
            },
            {
                "role": "user",
                "content": f"SORU: {question}\n\nALINAN BELGELER:\n1. {sufficient[:1500]}"
            },
            {
                "role": "assistant",
                "content": "YETERLI: Belgeler soruyu eksiksiz cevaplayacak düzeyde bilgi içeriyor."
            }
        ]
    }

    # YETERSIZ örneği
    yetersiz = {
        "messages": [
            {
                "role": "system",
                "content": "Sen bir retrieval kalite değerlendiricisin. Verilen SORU ve ALINAN BELGELERİ değerlendir. Cevabın 'YETERLI: açıklama' veya 'YETERSIZ: açıklama' formatında olsun."
            },
            {
                "role": "user",
                "content": f"SORU: {question}\n\nALINAN BELGELER:\n1. {insufficient[:1500]}"
            },
            {
                "role": "assistant",
                "content": "YETERSIZ: Belgeler soruyla ilgisiz, cevaplamak için gerekli bilgiyi içermiyor."
            }
        ]
    }

    return [yeterli, yetersiz]


def main(
    pdf_path: str = None,
    output_path: str = "training/dataset.jsonl",
    target_examples: int = 500,
    max_articles: int = 250,
):
    if pdf_path is None:
        pdf_path = "data/1.5.4857.pdf"

    print(f"[dataset] PDF: {pdf_path}")
    chunks = get_kanun_chunks(pdf_path)
    print(f"[dataset] {len(chunks)} madde bulundu, {target_examples} örnek hedefleniyor")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    examples_per_article = max(1, target_examples // (len(chunks) * 2))
    print(f"[dataset] Madde başına ~{examples_per_article} örnek")

    all_examples: list[dict] = []
    failed = 0
    start = time.time()

    for i, chunk in enumerate(chunks[:max_articles]):
        if len(all_examples) >= target_examples:
            break

        try:
            examples = build_training_example(chunks, i)
            if examples:
                all_examples.extend(examples)
                elapsed = time.time() - start
                rate = len(all_examples) / elapsed * 60 if elapsed > 0 else 0
                print(
                    f"[dataset] {i+1}/{min(max_articles, len(chunks))} "
                    f"Madde {chunk['article']} → +{len(examples)} örnek "
                    f"(toplam: {len(all_examples)}, hız: {rate:.1f}/dk)"
                )
            else:
                failed += 1
        except Exception as e:
            failed += 1
            print(f"[dataset] HATA Madde {chunk['article']}: {e}")

    # Kaydet
    with open(output_path, "w", encoding="utf-8") as f:
        for ex in all_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    elapsed = time.time() - start
    print(f"\n[dataset] Bitti!")
    print(f"  Toplam örnek: {len(all_examples)}")
    print(f"  Başarısız: {failed}")
    print(f"  Süre: {elapsed/60:.1f} dakika")
    print(f"  Kayıt: {output_path}")


if __name__ == "__main__":
    import sys

    pdf = sys.argv[1] if len(sys.argv) > 1 else "data/1.5.4857.pdf"
    output = sys.argv[2] if len(sys.argv) > 2 else "training/dataset.jsonl"
    target = int(sys.argv[3]) if len(sys.argv) > 3 else 500

    main(pdf_path=pdf, output_path=output, target_examples=target)
