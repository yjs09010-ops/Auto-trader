"""
LLM 어드바이저 — 무료 티어 LLM 을 '판단 보조'로만 붙인다.

역할 (딱 두 가지, 그 이상은 하지 않는다)
  1) 시장 레짐 / 뉴스 리스크 점검: 학습된 정책이 지금 진입하려는 방향에 대해
     "지금은 위험하다"는 **거부권(veto)** 만 행사할 수 있다.
     → 포지션 크기·레버리지·손절·익절을 절대 키우거나 바꾸지 않는다.
  2) 트레이드 저널 설명: 체결 직후/청산 후 왜 그런 판단이 나왔는지 사람이 읽을 문장으로 남긴다.

지원 (모두 OpenAI 호환 Chat Completions, 무료 티어)
  · Groq        : GROQ_API_KEY          (기본 모델 openai/gpt-oss-120b, 대안 qwen/qwen3.8-27b)
  · Google Gemini Flash-Lite : GEMINI_API_KEY
  · OpenRouter  : OPENROUTER_API_KEY    (모델명에 :free 붙은 무료 모델)

원칙
  · 키가 없으면 enabled=False 로 조용히 꺼진다 (예외 없음, 봇은 그대로 동작).
  · 호출 실패·타임아웃·파싱 실패 → **fail-open**(거부권 없음) 으로 진행하고 로그만 남긴다.
  · 백테스트/워크포워드(auto_train, paper_sim)는 이 모듈을 절대 호출하지 않는다.
  · 프롬프트에는 가격·지표 요약만 넣는다 (계좌번호·API 키 등 비밀 없음).

CLI
  python3 llm_advisor.py --status
  python3 llm_advisor.py --check BTCUSDT
  python3 llm_advisor.py --journal
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
JOURNAL = ROOT / "logs" / "trade_journal.md"

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

DEFAULT_MODELS = {
    "groq": os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
    "groq_alt": os.environ.get("GROQ_MODEL_ALT", "qwen/qwen3.8-27b"),
    "gemini": os.environ.get("GEMINI_MODEL", "gemini-2.5-flash-lite"),
    "openrouter": os.environ.get("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free"),
}

SYSTEM = (
    "You are a risk-sanity reviewer for an automated crypto futures bot. "
    "You never give trade signals or position sizes. You only answer whether an "
    "immediate new entry looks unsafe given the supplied market state. "
    "Be conservative: veto only on clear evidence (extreme funding, one-sided "
    "liquidation cascade, obvious news shock, illiquid/thin conditions). "
    "Reply with strict JSON: {\"allow\": true|false, \"confidence\": 0-1, \"reason\": \"<= 40 words\"}."
)


@dataclass
class AdvisorResult:
    allow: bool = True
    confidence: float = 0.0
    reason: str = ""
    source: str = "disabled"
    raw: str = ""


class LLMAdvisor:
    def __init__(self, timeout: int = 12, max_tokens: int = 220):
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.providers = self._detect()
        self.enabled = bool(self.providers) and os.environ.get("LLM_ADVISOR", "0") == "1"
        self.last_error = ""

    # ---------------------------------------------------------------- setup
    @staticmethod
    def _detect() -> list[dict]:
        out = []
        if os.environ.get("GROQ_API_KEY"):
            out.append(dict(name="groq", url=GROQ_URL, model=DEFAULT_MODELS["groq"],
                            key=os.environ["GROQ_API_KEY"], header="Authorization"))
            out.append(dict(name="groq_alt", url=GROQ_URL, model=DEFAULT_MODELS["groq_alt"],
                            key=os.environ["GROQ_API_KEY"], header="Authorization"))
        if os.environ.get("GEMINI_API_KEY"):
            out.append(dict(name="gemini", url=GEMINI_URL, model=DEFAULT_MODELS["gemini"],
                            key=os.environ["GEMINI_API_KEY"], header="Authorization"))
        if os.environ.get("OPENROUTER_API_KEY"):
            out.append(dict(name="openrouter", url=OPENROUTER_URL, model=DEFAULT_MODELS["openrouter"],
                            key=os.environ["OPENROUTER_API_KEY"], header="Authorization"))
        return out

    def status(self) -> str:
        if not self.providers:
            return "disabled (키 없음: GROQ_API_KEY / GEMINI_API_KEY / OPENROUTER_API_KEY)"
        names = ", ".join(f"{p['name']}:{p['model']}" for p in self.providers)
        state = "enabled" if self.enabled else "keys found, LLM_ADVISOR=0 (꺼짐)"
        return f"{state} · {names}"

    # ---------------------------------------------------------------- core
    def chat(self, user: str, system: str = SYSTEM, temperature: float = 0.2) -> tuple[str | None, str]:
        if not self.enabled:
            return None, "disabled"
        for p in self.providers:
            try:
                r = requests.post(
                    p["url"],
                    headers={"Authorization": f"Bearer {p['key']}", "Content-Type": "application/json"},
                    json={"model": p["model"], "temperature": temperature,
                          "max_tokens": self.max_tokens,
                          "messages": [{"role": "system", "content": system},
                                       {"role": "user", "content": user}]},
                    timeout=self.timeout)
                if r.status_code != 200:
                    self.last_error = f"{p['name']} HTTP {r.status_code}: {r.text[:160]}"
                    continue
                js = r.json()
                txt = js["choices"][0]["message"]["content"]
                return txt, p["name"]
            except Exception as e:  # noqa: BLE001
                self.last_error = f"{p['name']} {type(e).__name__}: {e}"
                continue
        return None, f"error:{self.last_error}"

    @staticmethod
    def _parse(txt: str) -> dict | None:
        if not txt:
            return None
        s = txt.strip()
        if s.startswith("```"):
            s = s.strip("`")
            s = s.split("\n", 1)[-1] if "\n" in s else s
        i, j = s.find("{"), s.rfind("}")
        if i < 0 or j < 0:
            return None
        try:
            return json.loads(s[i:j + 1])
        except Exception:  # noqa: BLE001
            return None

    # ---------------------------------------------------------------- 1) veto
    def regime_check(self, symbol: str, direction: int, context: dict) -> AdvisorResult:
        if not self.enabled:
            return AdvisorResult(source="disabled")
        side = "LONG" if direction > 0 else "SHORT"
        prompt = (
            f"Symbol: {symbol}. Proposed new entry: {side}.\n"
            f"Market state (recent, causal):\n{json.dumps(context, ensure_ascii=False, default=str)}\n"
            "Decide if this immediate entry should be blocked."
        )
        txt, src = self.chat(prompt)
        js = self._parse(txt or "")
        if js is None:
            return AdvisorResult(allow=True, source=f"fail-open({src})", raw=txt or "")
        allow = bool(js.get("allow", True))
        return AdvisorResult(allow=allow, confidence=float(js.get("confidence", 0) or 0),
                             reason=str(js.get("reason", ""))[:300], source=src, raw=txt or "")

    # ---------------------------------------------------------------- 2) journal
    def explain_trade(self, record: dict, context: dict | None = None) -> str:
        if not self.enabled:
            return ""
        prompt = (
            "Write 2 short Korean sentences explaining this automated trade to its owner. "
            "No advice, no predictions. State what the learned policy did and the outcome.\n"
            f"Trade: {json.dumps(record, ensure_ascii=False, default=str)}\n"
            f"Context: {json.dumps(context or {}, ensure_ascii=False, default=str)}"
        )
        txt, src = self.chat(prompt, system="You are a concise trade journal writer. Answer in Korean.")
        if txt:
            self.append_journal(record, txt.strip(), src)
            return txt.strip()
        return ""

    @staticmethod
    def append_journal(record: dict, note: str, source: str):
        JOURNAL.parent.mkdir(parents=True, exist_ok=True)
        new = not JOURNAL.exists()
        with open(JOURNAL, "a") as f:
            if new:
                f.write("# 자동매매 저널 (LLM 설명)\n\n")
            f.write(f"- **{record.get('ts','')} · {record.get('symbol','')} "
                    f"{record.get('action','')} {record.get('dir','')}** "
                    f"@ {record.get('price','')} ({record.get('reason','')}) · `{source}`\n")
            f.write(f"  {note}\n\n")


def market_context(df, policy_desc: str, edge: float, extra: dict | None = None) -> dict:
    """LLM 에 넘길 가격·지표 요약 (비밀 정보 없음)."""
    import numpy as np
    last = df.iloc[-1]
    def pct(n):
        if len(df) <= n:
            return None
        return round(float(df["close"].iloc[-1] / df["close"].iloc[-1 - n] - 1) * 100, 2)
    ctx = {
        "policy": policy_desc,
        "model_edge_atr_units": round(float(edge), 3),
        "last_price": round(float(last["close"]), 4),
        "return_1d_pct": pct(24),
        "return_7d_pct": pct(24 * 7),
        "atr_pct": round(float(last.get("atr_pct", np.nan)) * 100, 3) if "atr_pct" in df else None,
        "realized_vol_24": round(float(last.get("rv24", np.nan)), 5) if "rv24" in df else None,
        "volume_z": round(float(last.get("vol_z", np.nan)), 2) if "vol_z" in df else None,
        "funding_rate": round(float(last.get("funding", 0)), 6),
        "funding_z": round(float(last.get("funding_z", np.nan)), 2) if "funding_z" in df else None,
        "fear_greed": float(last.get("fng", 50)),
        "oi_change_1d": round(float(last.get("oi_chg", np.nan)), 4) if "oi_chg" in df else None,
        "long_short_top_z": round(float(last.get("ls_top_z", np.nan)), 2) if "ls_top_z" in df else None,
        "bar_time_utc": str(last.get("ts", "")),
    }
    if extra:
        ctx.update(extra)
    return ctx


if __name__ == "__main__":
    import argparse
    import sys

    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--check", default=None)
    ap.add_argument("--journal", action="store_true")
    a = ap.parse_args()
    adv = LLMAdvisor()
    if a.status or not (a.check or a.journal):
        print("LLM advisor:", adv.status())
        print("last_error:", adv.last_error or "-")
        sys.exit(0)
    if a.check:
        demo = {"symbol": a.check, "last_price": 0, "note": "CLI 점검용 최소 컨텍스트"}
        r = adv.regime_check(a.check, 1, demo)
        print(r)
    if a.journal:
        print("journal:", JOURNAL, "exists" if JOURNAL.exists() else "없음")
