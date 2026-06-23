"""evaluate_node — Retrieval yeterliliğini değerlendirir.

Phase 3: Fine-tuned qwen-legal-eval (Ollama) kullanır.
FT model text formatında eğitilmiş: "YETERLI: açıklama" / "YETERSIZ: açıklama"

Fallback mekanizması:
  - FT model "YETERLI" derse → yeterli (güvenli karar)
  - FT model "YETERSIZ" derse → döküman sayısına göre ikinci karar:
    - >= 5 döküman varsa → yeterli kabul et (FT model over-conservative)
    - < 5 döküman varsa → gerçekten yetersiz, retry
"""
import re

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.state import ResearchState
from app.config import settings


EVAL_SYSTEM_PROMPT = """Sen bir retrieval kalite değerlendiricisin. Verilen SORU ve ALINAN BELGELERİ değerlendir. Cevabın 'YETERLI: açıklama' veya 'YETERSIZ: açıklama' formatında olsun."""

MIN_DOCS_FOR_OVERRIDE = 2


def get_eval_llm() -> ChatOllama:
    """Evaluate node için Ollama LLM (fine-tuned qwen-legal-eval)."""
    return ChatOllama(
        model=settings.ollama_eval_model,
        base_url=settings.ollama_url,
        temperature=0.1,
        num_predict=128,
    )


def format_docs_for_eval(docs: list, max_chars: int = 4000) -> str:
    """Dökümanları eval için formatlar, max uzunluk sınırı."""
    parts: list[str] = []
    total = 0
    for i, doc in enumerate(docs, 1):
        article = doc.metadata.get("article", "?")
        content = doc.page_content.strip().replace("\n", " ")
        snippet = f"[{i}] Madde {article}: {content[:300]}"
        if total + len(snippet) > max_chars:
            parts.append(f"... (+{len(docs) - i} döküman daha, kısaltıldı)")
            break
        parts.append(snippet)
        total += len(snippet)
    return "\n".join(parts)


def parse_eval_response(raw: str) -> dict:
    """FT model text çıktısını parse eder.

    Format: "YETERLI: açıklama" veya "YETERSIZ: açıklama"
    """
    raw = raw.strip()

    # "YETERLI" ara (prefix)
    yeterli_match = re.search(r"\bYETERLI\b", raw, re.IGNORECASE)
    yetersiz_match = re.search(r"\bYETERSIZ\b", raw, re.IGNORECASE)

    # İkisi de varsa, önce gelen kazanır
    if yeterli_match and yetersiz_match:
        if yeterli_match.start() < yetersiz_match.start():
            yeterli = True
            reason_start = yeterli_match.end()
        else:
            yeterli = False
            reason_start = yetersiz_match.end()
    elif yeterli_match:
        yeterli = True
        reason_start = yeterli_match.end()
    elif yetersiz_match:
        yeterli = False
        reason_start = yetersiz_match.end()
    else:
        # Hiçbiri yoksa, JSON dene (eski format)
        import json
        try:
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
                cleaned = re.sub(r"\s*```$", "", cleaned)
            parsed = json.loads(cleaned)
            return {
                "yeterli": bool(parsed.get("yeterli", False)),
                "sebep": parsed.get("sebep", "JSON parse edildi"),
            }
        except (json.JSONDecodeError, Exception):
            # Son fallback: yeterli kabul et
            return {"yeterli": True, "sebep": "Format taninmadi, yeterli kabul edildi"}

    # Sebep kısmını çıkar (":" sonrası)
    reason = raw[reason_start:].strip().lstrip(":").strip()
    if not reason:
        reason = "Sebep belirtilmedi"

    return {"yeterli": yeterli, "sebep": reason[:200]}


async def evaluate_node(state: ResearchState) -> ResearchState:
    """Retrieval yeterliliğini değerlendirir.

    Yeterliyse → synthesize'a gider
    Yetersizse → feedback ile tekrar search'e gider (max 3 retry)

    Fallback: FT model "YETERSIZ" derse ama >= MIN_DOCS_FOR_OVERRIDE döküman
    varsa, yeterli kabul et (FT model over-conservative eğilimli).
    """
    query = state["query"]
    docs = state.get("all_docs", [])
    retry = state.get("retry_count", 0)

    print(f"\n[evaluate] {len(docs)} döküman değerlendiriliyor (retry={retry})")
    print(f"[evaluate] Model: {settings.ollama_eval_model}")

    if not docs:
        print("[evaluate] HİÇ döküman yok → yetersiz")
        state["sufficiency"] = False
        state["sufficiency_reason"] = "Hiç döküman retrieve edilemedi"
        state["feedback"] = state["query"]
        state["nodes_executed"] = state.get("nodes_executed", []) + ["evaluate"]
        return state

    llm = get_eval_llm()
    docs_text = format_docs_for_eval(docs)

    user_prompt = f"""SORU: {query}

ALINAN BELGELER ({len(docs)} adet):
{docs_text}

Bu belgeler asıl soruyu cevaplamak için yeterli mi?"""

    try:
        response = await llm.ainvoke(
            [
                SystemMessage(content=EVAL_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        )
        raw = response.content if isinstance(response.content, str) else str(response.content)
        print(f"[evaluate] Ham çıktı: {raw[:150]}")

        parsed = parse_eval_response(raw)
        yeterli = parsed["yeterli"]
        sebep = parsed["sebep"]

        # Fallback: FT model over-consitive olabilir
        # "YETERSIZ" derse ama yeterli döküman varsa, retry sonrası yeterli kabul et
        if not yeterli and len(docs) >= MIN_DOCS_FOR_OVERRIDE and retry >= 1:
            print(f"[evaluate] [FALLBACK] FT model yetersiz dedi ama {len(docs)} döküman var (retry={retry}), yeterli kabul ediliyor")
            yeterli = True
            sebep = f"FT yetersiz dedi, {len(docs)} döküman var → fallback: yeterli"

        state["sufficiency"] = yeterli
        state["sufficiency_reason"] = sebep
        state["nodes_executed"] = state.get("nodes_executed", []) + ["evaluate"]

        if yeterli:
            print(f"[evaluate] [OK] YETERLI: {sebep}")
        else:
            # Feedback: orijinal soruyu farklı formda sor
            state["feedback"] = query
            state["retry_count"] = retry + 1
            print(f"[evaluate] [X] YETERSIZ: {sebep}")
            print(f"[evaluate]   Retry #{state['retry_count']}")

    except Exception as e:
        print(f"[evaluate] HATA: {e}")
        # Hata durumunda döküman varsa yeterli kabul et
        state["sufficiency"] = len(docs) >= 3
        state["sufficiency_reason"] = f"Evaluate hatası, döküman sayısına göre karar: {e}"
        state["error"] = f"evaluate_node: {e}"
        state["nodes_executed"] = state.get("nodes_executed", []) + ["evaluate"]

    return state
