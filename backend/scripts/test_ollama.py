"""Quick Ollama API test."""
import json
import httpx


def test_generate():
    prompt = """Sen bir Türk hukuk asistanısın. Şu JSON'ı üret: {"question": "test soru", "sufficient_docs": "yeterli belge metni", "insufficient_docs": "yetersiz belge metni"}"""

    print("Ollama'ya istek atiliyor...")
    r = httpx.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "qwen2.5:7b",
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.5, "num_predict": 512},
        },
        timeout=120.0,
    )
    print(f"Status: {r.status_code}")
    data = r.json()
    print(f"Response: {json.dumps(data, ensure_ascii=False, indent=2)[:1500]}")


if __name__ == "__main__":
    test_generate()
