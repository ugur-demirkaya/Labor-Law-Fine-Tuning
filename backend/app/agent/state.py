"""LangGraph state — agent'ın hafıza şeması.

Her node bu state'i okur/yazar, LangGraph state transitions yönetir.
"""
from typing import TypedDict


class ResearchState(TypedDict, total=False):
    """Agent state — tüm node'lar bu dict üzerinde çalışır.

    Field'lar Optional (total=False) çünkü initial state'te sadece
    'query' dolu, diğerleri node'lar tarafından doldurulur.
    """

    # --- Input ---
    query: str                       # Kullanıcının orijinal sorusu
    session_id: str                  # Oturum ID (Phase 4'te kullanılacak)

    # --- plan node output ---
    sub_queries: list[str]           # Sorguyu parçalara ayır (2-4 adet)
    planning_reasoning: str          # Plan açıklaması

    # --- search node output ---
    docs_by_query: dict              # {sub_query: [Document, ...]}
    all_docs: list                   # Flatten: tüm retrieve edilen dökümanlar
    search_round: int                # Kaçıncı arama turu (0, 1, 2, 3)

    # --- evaluate node output ---
    sufficiency: bool                # Yeterli mi?
    sufficiency_reason: str          # Neden yeterli/yetersiz?
    feedback: str                    # Yetersizse search'e ne araması gerektiği

    # --- synthesize node output ---
    final_answer: str                # Üretilen cevap
    citations: list[str]             # Kaynak maddeler (örn: ["Madde 17", "Madde 41"])

    # --- Control flow ---
    retry_count: int                 # Şu ana kadar kaç retry yapıldı (max 3)
    nodes_executed: list[str]        # Çalıştırılan node'lar (debug için)

    # --- Meta ---
    error: str                       # Hata durumunda


def make_initial_state(query: str, session_id: str = "default") -> ResearchState:
    """Yeni sorgu için initial state oluşturur."""
    return {
        "query": query,
        "session_id": session_id,
        "sub_queries": [],
        "planning_reasoning": "",
        "docs_by_query": {},
        "all_docs": [],
        "search_round": 0,
        "sufficiency": False,
        "sufficiency_reason": "",
        "feedback": "",
        "final_answer": "",
        "citations": [],
        "retry_count": 0,
        "nodes_executed": [],
        "error": "",
    }
