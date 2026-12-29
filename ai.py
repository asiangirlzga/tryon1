"""Optional Claude layer: explains the rule-based signal in plain language. It never changes the signal or the levels."""
from __future__ import annotations

import json
import os
from typing import Optional

DEFAULT_MODEL = "claude-sonnet-5-5"

SYSTEM = """You are an F&O (futures and options) analyst assistant inside a screening app for Indian markets (NSE).
You receive JSON computed by a deterministic rule engine from the latest end-of-day bhavcopy. Your job is to explain it.
Rules:
- Use ONLY the numbers in the JSON. Never invent prices, news, earnings, targets or probabilities.
- The engine's action (BUY / SELL / WAIT), stop-loss and target are fixed; explain and sanity-check them, do not replace them.
- Mention what would invalidate the idea, and at least one risk (leverage, gap risk, expiry effects, IV).
- Be concrete and brief. No guarantees, no hype. This is education, not personalised advice.
- Reply in {language}. Use short paragraphs or a few bullets. Finish with one line: "Educational analysis, not investment advice." (translated if needed)."""


def idea_context(row: dict, checks: list[dict]) -> dict:
    keep = ["symbol", "name", "type", "trade_date", "spot", "lot", "contract_value", "fut_expiry", "fut_close", "fut_chg_pct", "fut_oi_chg_pct",
            "buildup", "ann_basis_pct", "opt_expiry", "days_to_exp", "pcr_oi", "max_pain", "atm_strike", "atm_iv", "straddle",
            "support", "resistance", "score", "bias", "stop", "target", "rr"]
    ctx = {k: _clean(row.get(k)) for k in keep}
    ctx["engine_action"] = {"bullish": "BUY (long futures / buy CE / bull call spread)",
                            "bearish": "SELL (short futures / buy PE / bear put spread)"}.get(row.get("bias"), "WAIT (no clear direction)")
    ctx["signals"] = [{k: _clean(v) for k, v in c.items()} for c in checks]
    return ctx


def brief_context(buys: list[dict], sells: list[dict], date: str) -> dict:
    slim = lambda r: {k: _clean(r.get(k)) for k in ["symbol", "type", "spot", "score", "buildup", "pcr_oi", "support", "resistance", "stop", "target", "rr", "conviction", "contract_value"]}
    return {"trade_date": date, "top_buy_ideas": [slim(r) for r in buys], "top_sell_ideas": [slim(r) for r in sells]}


def _clean(v):
    try:
        import math
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
        if hasattr(v, "item"):
            v = v.item()
        return round(v, 4) if isinstance(v, float) else v
    except Exception:
        return None if v is None else str(v)


def ask_claude(payload: dict, task: str, api_key: str, language: str = "English", model: Optional[str] = None, client=None) -> str:
    """task: instruction for this call. `client` can be injected for tests."""
    if client is None:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(
        model=model or os.environ.get("ANTHROPIC_MODEL") or DEFAULT_MODEL,
        max_tokens=900,
        system=SYSTEM.format(language=language),
        messages=[{"role": "user", "content": f"{task}\n\n<engine_output>\n{json.dumps(payload, ensure_ascii=False)}\n</engine_output>"}],
    )
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
