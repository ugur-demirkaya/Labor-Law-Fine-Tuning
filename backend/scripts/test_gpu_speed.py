"""GPU inference speed test."""
import httpx
import time

print("GPU inference hiz testi (3 deneme)...")

prompt = "Türk İş Kanunu'nda kıdem tazminatı hesaplamasını 2 cümlede açıkla."

for i in range(1, 4):
    t0 = time.time()
    r = httpx.post(
        "http://localhost:11434/api/generate",
        json={"model": "qwen2.5:1.5b", "prompt": prompt, "stream": False},
        timeout=120.0,
    )
    wall = time.time() - t0
    data = r.json()
    total_s = data["total_duration"] / 1e9
    load_s = data["load_duration"] / 1e9
    eval_ms = data["eval_duration"] / 1e6
    tokens = data["eval_count"]
    tps = tokens / (eval_ms / 1000) if eval_ms > 0 else 0
    print(f"Test {i}: {wall:.2f}s wall, {total_s:.2f}s total, {load_s:.2f}s load, {tokens} tokens, {eval_ms:.0f}ms eval, {tps:.1f} tok/s")

print("\nVRAM durumu:")
r = httpx.get("http://localhost:11434/api/ps", timeout=5)
for m in r.json().get("models", []):
    print(f"  {m['name']}: size={m['size']/1e9:.2f}GB, vram={m.get('size_vram', 0)/1e9:.2f}GB, expires={m.get('expires_at', 'never')}")
