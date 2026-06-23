"""plan_node — Kullanıcı sorusunu alt sorgulara böler.

Ollama qwen2.5:7b kullanır (planlama için yeterli kapasite, Türkçe güçlü).
"""
import json
import re

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.state import ResearchState
from app.config import settings


PLAN_SYSTEM_PROMPT = """Sen bir Türk hukuku araştırma asistanısın. Kullanıcının sorusunu analiz edip, İş Kanunu (4857 sayılı) üzerinden araştırma yapmak için 2-4 alt sorguya bölersin.

Kurallar:
1. Her alt sorgu kısa, net ve bağımsız olmalı (tek bir hukuki kavramı sormalı).
2. Alt sorgular Türkçe olmalı, yasal terminoloji kullanmalı.
3. Sorular birbirini tamamlamalı, çakışmamalı.
4. Gereksiz sorgu üretme; 2-4 arası yeterli.
5. Sadece JSON döndür, başka açıklama ekleme.

JSON formatı:
{
  "reasoning": "Soruyu neden bu şekilde parçaladığının kısa açıklaması",
  "sub_queries": ["alt sorgu 1", "alt sorgu 2", ...]
}"""


def get_plan_llm() -> ChatOllama:
    """Plan node için Ollama LLM."""
    return ChatOllama(
        model=settings.ollama_plan_model,
        base_url=settings.ollama_url,
        temperature=0.2,
        num_predict=1024,
        format="json",
    )


def parse_plan_response(raw: str) -> dict:
    """LLM çıktısından JSON parse eder, hata durumunda fallback."""
    # Markdown code block temizle
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    # Direkt parse dene
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # JSON bloğunu bul
    json_match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", cleaned, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass

    # Fallback
    return {
        "reasoning": "Plan parse edilemedi, sorgu olduğu gibi kullanılıyor.",
        "sub_queries": [],
    }


async def plan_node(state: ResearchState) -> ResearchState:
    """Kullanıcı sorusunu 2-4 alt sorguya böler.

    Eğer plan başarısız olursa veya boş dönerse, orijinal sorgu tek alt sorgu
    olarak kullanılır.
    """
    print(f"\n[plan] Sorgu: '{state['query']}'")

    llm = get_plan_llm()

    user_prompt = f"SORU: {state['query']}\n\nBu soruyu 2-4 alt sorguya böl."

    try:
        response = await llm.ainvoke(
            [
                SystemMessage(content=PLAN_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        )
        raw = response.content if isinstance(response.content, str) else str(response.content)
        print(f"[plan] Ham çıktı: {raw[:200]}")

        parsed = parse_plan_response(raw)
        sub_queries = parsed.get("sub_queries", [])
        reasoning = parsed.get("reasoning", "")

        # Boş dönerse orijinal sorguyu kullan
        if not sub_queries:
            sub_queries = [state["query"]]

        # Maksimum 4 alt sorgu
        sub_queries = sub_queries[:4]

        print(f"[plan] Alt sorgular ({len(sub_queries)}):")
        for i, sq in enumerate(sub_queries, 1):
            print(f"  {i}. {sq}")

        state["sub_queries"] = sub_queries
        state["planning_reasoning"] = reasoning
        state["nodes_executed"] = state.get("nodes_executed", []) + ["plan"]

    except Exception as e:
        print(f"[plan] HATA: {e}")
        # Fallback: orijinal sorgu
        state["sub_queries"] = [state["query"]]
        state["planning_reasoning"] = f"Plan hatası: {e}"
        state["error"] = f"plan_node: {e}"
        state["nodes_executed"] = state.get("nodes_executed", []) + ["plan"]

    return state
