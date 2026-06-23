"""Quick API smoke test - 3 farkli soru."""
import json
import time
import httpx

API = "http://localhost:8000"

queries = [
    "Fazla mesai ucreti nasil hesaplanir?",
    "Ihbar sureleri ne kadardir?",
    "Yillik iznin kac gun oldugunu soyler misin?",
]

for i, q in enumerate(queries, 1):
    print(f"\n{'='*60}")
    print(f"TEST {i}: {q}")
    print("="*60)

    t0 = time.time()
    r = httpx.post(
        f"{API}/ask",
        json={"query": q, "stream": False},
        timeout=180.0,
    )
    elapsed = time.time() - t0

    if r.status_code != 200:
        print(f"HTTP {r.status_code}: {r.text[:300]}")
        continue

    j = r.json()
    print(f"Sure: {elapsed:.1f}s")
    print(f"Retry: {j.get('retry_count')}")
    print(f"Nodes: {' -> '.join(j.get('nodes_executed', []))}")
    print(f"Citations: {', '.join(j.get('citations', [])[:6])}")
    print(f"\nCevap ({len(j.get('answer',''))} kar):")
    answer = j.get('answer', '')
    print(answer[:600])
    if len(answer) > 600:
        print("...")
