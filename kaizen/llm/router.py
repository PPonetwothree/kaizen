"""Model router (PRD: Non-functional requirements -> Model routing).

Per call it picks a tier from task type, data sensitivity and the monthly cloud budget:
  * local  - Qwen3-4B via Ollama: extraction, redaction, tagging, templated narrative, brief writing
  * cloud  - Claude via the Anthropic SDK: orchestration, cross-area reasoning, critic checks
  * template - no model; callers fall back to deterministic text (always available, used offline)

Raw personal data is never routed to the cloud: sensitivity="pii" forces local or template.
Cloud payloads are logged in the run log for audit.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime

from ..config import Settings

TASK_TIERS = {
    "extraction": "local", "sku_matching": "local", "redaction": "local", "tagging": "local",
    "inventory_narrative": "local", "brief_writing": "local",
    "orchestration": "cloud", "cross_area": "cloud", "critic": "cloud", "answer": "cloud",
}
# Claude Opus 5.5 list prices, USD per million tokens
CLOUD_PRICE_USD = {"input": 4.00, "output": 20.00}


@dataclass
class LLMResult:
    text: str | None
    tier: str                 # local | cloud | template
    tokens_in: int = 0
    tokens_out: int = 0
    cost_inr: float = 0.0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.text is not None


class ModelRouter:
    def __init__(self, settings: Settings | None = None, spent_this_month_inr: float = 0.0):
        self.s = settings or Settings()
        self.spent = spent_this_month_inr
        self._local_ok: bool | None = None
        self._cloud_ok: bool | None = None
        self._client = None

    # ---- availability -------------------------------------------------------
    def local_available(self) -> bool:
        if self.s.llm_mode == "offline":
            return False
        if self._local_ok is None:
            try:
                url = self.s.ollama_url.replace("://localhost", "://127.0.0.1")   # avoid slow IPv6 fallback on Windows
                with urllib.request.urlopen(f"{url}/api/tags", timeout=1.0) as r:
                    tags = json.loads(r.read().decode())
                names = {m.get("name", "") for m in tags.get("models", [])}
                self._local_ok = any(n.startswith(self.s.local_model.split(":")[0]) for n in names)
            except Exception:
                self._local_ok = False
        return self._local_ok

    def cloud_available(self) -> bool:
        if self.s.llm_mode in ("offline", "local"):
            return False
        if self.spent >= self.s.monthly_budget_inr:
            return False
        if self._cloud_ok is None:
            try:
                import anthropic
                self._client = anthropic.Anthropic(max_retries=2, timeout=120.0)
                # env key/token, an `ant auth login` profile, or workload identity federation
                self._cloud_ok = any(getattr(self._client, a, None) is not None
                                     for a in ("api_key", "auth_token", "credentials"))
            except Exception:
                self._cloud_ok = False
        return self._cloud_ok

    def route(self, task: str, sensitivity: str = "aggregate") -> str:
        preferred = TASK_TIERS.get(task, "local")
        if sensitivity == "pii":
            return "local" if self.local_available() else "template"
        order = [preferred, "cloud" if preferred == "local" else "local"]
        for tier in order:
            if tier == "local" and self.local_available():
                return "local"
            if tier == "cloud" and self.cloud_available():
                return "cloud"
        return "template"

    def status(self) -> dict:
        return {"mode": self.s.llm_mode, "local": self.local_available(), "cloud": self.cloud_available(),
                "cloud_model": self.s.cloud_model, "local_model": self.s.local_model,
                "spent_inr": round(self.spent, 2), "budget_inr": self.s.monthly_budget_inr}

    # ---- calls --------------------------------------------------------------
    def complete(self, task: str, system: str, prompt: str, json_schema: dict | None = None,
                 sensitivity: str = "aggregate", effort: str = "low", max_tokens: int = 4000) -> LLMResult:
        tier = self.route(task, sensitivity)
        if tier == "template":
            return LLMResult(None, "template")
        if tier == "local":
            res = self._local(system, prompt, json_schema)
            if res.ok or sensitivity == "pii" or not self.cloud_available():
                return res
            return self._cloud(system, prompt, json_schema, effort, max_tokens)
        res = self._cloud(system, prompt, json_schema, effort, max_tokens)
        if not res.ok and self.local_available():
            return self._local(system, prompt, json_schema)
        return res

    def _local(self, system: str, prompt: str, json_schema: dict | None) -> LLMResult:
        body = {"model": self.s.local_model, "stream": False, "options": {"temperature": 0},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        if json_schema:
            body["format"] = json_schema
        req = urllib.request.Request(f"{self.s.ollama_url}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                data = json.loads(r.read().decode())
            text = data.get("message", {}).get("content", "")
            return LLMResult(text, "local", data.get("prompt_eval_count", 0), data.get("eval_count", 0))
        except Exception as e:  # local model down -> caller falls back
            self._local_ok = False
            return LLMResult(None, "local", error=str(e))

    def _cloud(self, system: str, prompt: str, json_schema: dict | None, effort: str, max_tokens: int) -> LLMResult:
        import anthropic

        output_config: dict = {"effort": effort}
        if json_schema:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
        try:
            resp = self._client.beta.messages.create(
                model=self.s.cloud_model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                thinking={"type": "adaptive"},
                output_config=output_config,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.AuthenticationError as e:
            self._cloud_ok = False
            return LLMResult(None, "cloud", error=f"auth: {e.message}")
        except anthropic.RateLimitError as e:
            return LLMResult(None, "cloud", error=f"rate limited: {e.message}")
        except anthropic.APIStatusError as e:
            return LLMResult(None, "cloud", error=f"api {e.status_code}: {e.message}")
        except anthropic.APIConnectionError as e:
            self._cloud_ok = False
            return LLMResult(None, "cloud", error=f"connection: {e}")
        except anthropic.AnthropicError as e:          # e.g. no credentials configured
            self._cloud_ok = False
            return LLMResult(None, "cloud", error=f"client: {e}")
        tin, tout = resp.usage.input_tokens, resp.usage.output_tokens
        cost = (tin * CLOUD_PRICE_USD["input"] + tout * CLOUD_PRICE_USD["output"]) / 1e6 * self.s.usd_inr
        self.spent += cost
        if resp.stop_reason == "refusal":
            return LLMResult(None, "cloud", tin, tout, cost, error="refusal")
        text = "".join(b.text for b in resp.content if b.type == "text")
        return LLMResult(text or None, "cloud", tin, tout, cost)


def month_spend(wh) -> float:
    start = datetime.now().replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    v = wh.scalar("SELECT COALESCE(SUM(cost_inr), 0) FROM run_log WHERE started_at >= ?", [start])
    return float(v or 0.0)


def timed(fn, *a, **kw):
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    return out, int((time.perf_counter() - t0) * 1000)
