"""synthesize_node — Son cevabı üretir.

Tüm retrieve edilen dökümanları kullanarak, kaynaklı (citation'lı) cevap üretir.
"""
import re

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.state import ResearchState
from app.config import settings


SYNTHESIZE_SYSTEM_PROMPT = """Sen Türk İş Kanunu (4857 sayılı) üzerine uzman bir hukuk asistanısın.

Görevin: Kullanıcının sorusunu, sana verilen İŞ KANUNU MADDELERİ'ne dayanarak cevaplamak.

Kurallar:
1. Cevap Türkçe, profesyonel ve net olsun.
2. Her hukuki iddianın sonunda parantez içinde kaynak maddeyi belirt, örn: (Madde 17).
3. Sadece verilen maddelere dayan, dış bilgi ekleme.
4. Belirsiz durumlarda "Bu konuda kanun açık değildir" de.
5. Cevap düz metin olsun, JSON veya madde madde listeleme yapma.
6. Hukuki tavsiye değil, bilgilendirme yap."""


def get_synth_llm() -> ChatOllama:
    """Synthesize node için Ollama LLM."""
    return ChatOllama(
        model=settings.ollama_plan_model,
        base_url=settings.ollama_url,
        temperature=0.3,
        num_predict=1024,
    )


def format_docs_for_synth(docs: list, max_chars: int = 6000) -> str:
    """Dökümanları synth için formatlar."""
    parts: list[str] = []
    total = 0
    for i, doc in enumerate(docs, 1):
        article = doc.metadata.get("article", "?")
        content = doc.page_content.strip()
        snippet = f"\n[Madde {article}]\n{content}"
        if total + len(snippet) > max_chars:
            parts.append(f"\n... (+{len(docs) - i} döküman daha, kısaltıldı)")
            break
        parts.append(snippet)
        total += len(snippet)
    return "".join(parts)


def extract_citations(answer: str) -> list[str]:
    """Cevaptaki "(Madde X)" referanslarını çıkarır."""
    pattern = r"Madde\s+(\d+[a-z]?)"
    found = re.findall(pattern, answer)
    # Tekilleştir ve sırayı koru
    seen: set = set()
    citations: list[str] = []
    for c in found:
        if c not in seen:
            seen.add(c)
            citations.append(f"Madde {c}")
    return citations


async def synthesize_node(state: ResearchState) -> ResearchState:
    """Retrieve edilen dökümanlardan kaynaklı cevap üretir."""
    query = state["query"]
    docs = state.get("all_docs", [])
    retry = state.get("retry_count", 0)

    print(f"\n[synthesize] {len(docs)} dökümandan cevap üretiliyor (retry={retry})")

    if not docs:
        state["final_answer"] = "İlgili kanun maddesi bulunamadı."
        state["citations"] = []
        state["nodes_executed"] = state.get("nodes_executed", []) + ["synthesize"]
        return state

    llm = get_synth_llm()
    docs_text = format_docs_for_synth(docs)

    user_prompt = f"""SORU: {query}

İŞ KANUNU MADDELERİ:
{docs_text}

Bu maddelere dayanarak soruyu cevapla. Her hukuki bilgi için (Madde X) şeklinde kaynak belirt."""

    try:
        response = await llm.ainvoke(
            [
                SystemMessage(content=SYNTHESIZE_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        )
        answer = response.content if isinstance(response.content, str) else str(response.content)
        answer = answer.strip()

        # Yetersizse uyarı ekle
        if not state.get("sufficiency", True) and retry >= 3:
            answer = f"[UYARI: Yeterli bilgi bulunamadı, mevcut maddelere göre en iyi cevap]\n\n{answer}"

        citations = extract_citations(answer)
        # Dökümanlardaki makaleleri de ekle (cavabın atıfta bulunmadığı ama kullanılan)
        doc_articles = [f"Madde {d.metadata.get('article', '?')}" for d in docs if d.metadata.get("article")]
        for da in doc_articles:
            if da not in citations:
                citations.append(da)

        state["final_answer"] = answer
        state["citations"] = citations
        state["nodes_executed"] = state.get("nodes_executed", []) + ["synthesize"]

        print(f"[synthesize] Cevap üretildi ({len(answer)} karakter, {len(citations)} citation)")

    except Exception as e:
        print(f"[synthesize] HATA: {e}")
        state["final_answer"] = f"Cevap üretilemedi: {e}"
        state["citations"] = []
        state["error"] = f"synthesize_node: {e}"
        state["nodes_executed"] = state.get("nodes_executed", []) + ["synthesize"]

    return state
