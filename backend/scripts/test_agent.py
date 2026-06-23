"""Agent smoke test — 10 İş Kanunu sorusu ile agent'ı test et."""
import asyncio
import json
import time

from app.agent.graph import build_graph, graph_visualization
from app.agent.state import make_initial_state


TEST_QUERIES = [
    "Kıdem tazminatına nasıl hak kazanılır?",
    "İhbar süreleri ne kadardır?",
    "Fazla mesai ücreti nasıl hesaplanır?",
    "Yıllık izin hakkı kaç gündür?",
    "İşveren haklı fesih nedenleri nelerdir?",
    "İşçi hangi durumlarda iş sözleşmesini haklı nedenle feshedebilir?",
    "Asgari ücret nasıl belirlenir?",
    "İş kazası durumunda işverenin yükümlülükleri nelerdir?",
    "Sosyal haklar ve yan haklar nelerdir?",
    "Çalışma süreleri haftalık kaç saattir?",
]


async def run_query(graph, query: str, idx: int) -> dict:
    """Tek bir sorgu çalıştırır, sonucu döner."""
    print(f"\n{'#' * 70}")
    print(f"# TEST {idx}: {query}")
    print("#" * 70)

    initial_state = make_initial_state(query)

    t0 = time.time()
    final_state = await graph.ainvoke(initial_state)
    elapsed = time.time() - t0

    answer = final_state.get("final_answer", "")
    citations = final_state.get("citations", [])
    retry = final_state.get("retry_count", 0)
    nodes = final_state.get("nodes_executed", [])

    print(f"\n{'─' * 70}")
    print(f"SONUÇ (süre: {elapsed:.1f}s, retry: {retry})")
    print(f"Çalışan node'lar: {' → '.join(nodes)}")
    print(f"Citation sayısı: {len(citations)}")
    if citations:
        print(f"Citations: {', '.join(citations[:8])}")
    print(f"\nCEVAP:\n{answer[:500]}{'...' if len(answer) > 500 else ''}")

    return {
        "query": query,
        "elapsed_s": round(elapsed, 1),
        "retry_count": retry,
        "nodes_executed": nodes,
        "citation_count": len(citations),
        "citations": citations,
        "answer_length": len(answer),
        "answer_preview": answer[:200],
    }


async def main():
    print(graph_visualization())

    print("[setup] Graph derleniyor...")
    graph = build_graph()
    print("[setup] Graph hazır")

    # İlk 3 sorguyu çalıştır (hızlı test)
    results = []
    for i, q in enumerate(TEST_QUERIES[:3], 1):
        try:
            result = await run_query(graph, q, i)
            results.append(result)
        except Exception as e:
            print(f"\n[test {i}] HATA: {e}")
            results.append({"query": q, "error": str(e)})

    # Özet
    print(f"\n\n{'=' * 70}")
    print("ÖZET")
    print("=" * 70)
    for r in results:
        if "error" in r:
            print(f"  ✗ HATA: {r['query'][:50]} — {r['error']}")
        else:
            status = "✓" if r["citation_count"] > 0 else "✗"
            print(
                f"  {status} {r['query'][:50]:<50} | "
                f"{r['elapsed_s']}s | "
                f"retry={r['retry_count']} | "
                f"cite={r['citation_count']}"
            )

    # Sonuçları kaydet
    with open("agent_test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[sonuçlar] agent_test_results.json'e yazıldı")


if __name__ == "__main__":
    asyncio.run(main())
