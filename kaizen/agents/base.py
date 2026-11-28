"""Shared agent plumbing: the JSON handoff contract, run log and context."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from ..config import BusinessProfile, Settings
from ..llm.router import ModelRouter
from ..tools.metrics import Figure
from ..tools.service import Calc, ToolService
from ..warehouse.db import Warehouse, dumps, new_id

CONFIDENCE_LEVELS = ["low", "medium", "high"]


def downgrade(level: str) -> str:
    i = CONFIDENCE_LEVELS.index(level)
    return CONFIDENCE_LEVELS[max(0, i - 1)]


@dataclass
class Finding:
    """Handoff contract between agents: {claim, evidence_ids, calculation_ids, confidence, recommended_action}.

    Claims and actions are templates whose {placeholders} are filled only from `figures`, each of which is
    bound to a calc_id. That keeps the critic's checks mechanical.
    """
    agent: str
    area: str
    kind: str
    claim_template: str
    action_template: str
    figures: list[Figure]
    impact_key: str | None = None          # figure key holding the rupee impact used for ranking
    confidence: str = "high"
    confidence_reason: str = "Computed from complete, fresh source data"
    owner: str = "Founder"
    evidence_ids: list[str] = field(default_factory=list)
    extra_calc_ids: list[str] = field(default_factory=list)
    status: str = "draft"
    critic_notes: list[str] = field(default_factory=list)
    finding_id: str = field(default_factory=lambda: new_id("fnd"))
    due: date | None = None
    signals: dict = field(default_factory=dict)   # machine-readable flags for alert rules (not shown to users)

    def _ctx(self) -> dict[str, str]:
        return {f.key: f.display for f in self.figures}

    @property
    def claim(self) -> str:
        return self.claim_template.format(**self._ctx())

    @property
    def recommended_action(self) -> str:
        return self.action_template.format(**self._ctx())

    @property
    def calculation_ids(self) -> list[str]:
        ids = [f.calc_id for f in self.figures] + self.extra_calc_ids
        return list(dict.fromkeys(ids))

    @property
    def impact_inr(self) -> float:
        if not self.impact_key:
            return 0.0
        for f in self.figures:
            if f.key == self.impact_key and not isinstance(f.value, str):
                return float(f.value)
        return 0.0

    def handoff(self) -> dict:
        return {"finding_id": self.finding_id, "agent": self.agent, "area": self.area, "kind": self.kind,
                "claim": self.claim, "evidence_ids": self.evidence_ids, "calculation_ids": self.calculation_ids,
                "confidence": self.confidence, "confidence_reason": self.confidence_reason,
                "recommended_action": self.recommended_action, "owner": self.owner,
                "impact_inr": round(self.impact_inr, 2), "status": self.status,
                "figures": [f.to_dict() for f in self.figures], "critic_notes": self.critic_notes}


def fig(calc: Calc, key: str, kind: str, alias: str | None = None, source: str = "output") -> Figure:
    container = calc.output if source == "output" else calc.inputs
    return Figure(alias or key, container[key], kind, calc.calc_id, f"{source}.{key}")


@dataclass
class AgentOutput:
    agent: str
    findings: list[Finding] = field(default_factory=list)
    tables: dict[str, list[dict]] = field(default_factory=dict)
    tool_calls: list[str] = field(default_factory=list)
    error: str | None = None


class RunLog:
    def __init__(self, wh: Warehouse, run_id: str):
        self.wh, self.run_id = wh, run_id
        self._n = 0
        self._lock = threading.Lock()

    def step(self, agent: str, action: str, inputs: Any = None, tools: Any = None, outputs: Any = None,
             tier: str = "tools", tokens_in: int = 0, tokens_out: int = 0, cost_inr: float = 0.0,
             started: float | None = None) -> None:
        with self._lock:
            self._n += 1
            n = self._n
        dur = int((time.perf_counter() - started) * 1000) if started else 0
        self.wh.insert_row("run_log", {
            "run_id": self.run_id, "step_no": n, "agent": agent, "action": action, "inputs": dumps(inputs),
            "tools": dumps(tools or []), "outputs": dumps(outputs), "model_tier": tier, "tokens_in": tokens_in,
            "tokens_out": tokens_out, "cost_inr": round(cost_inr, 4), "started_at": datetime.now(), "duration_ms": dur,
        })


@dataclass
class AgentContext:
    wh: Warehouse
    profile: BusinessProfile
    settings: Settings
    router: ModelRouter
    run_id: str
    as_of: date
    log: RunLog
    tools: ToolService

    @classmethod
    def create(cls, wh: Warehouse, settings: Settings | None = None, profile: BusinessProfile | None = None,
               router: ModelRouter | None = None, as_of: date | None = None) -> "AgentContext":
        from ..llm.router import month_spend

        settings = settings or Settings()
        profile = profile or BusinessProfile.load(settings.profile_path)
        router = router or ModelRouter(settings, spent_this_month_inr=month_spend(wh))
        run_id = new_id("run")
        tools = ToolService(wh, profile, run_id)
        return cls(wh, profile, settings, router, run_id, as_of or tools.as_of(), RunLog(wh, run_id), tools)


class BaseAgent:
    name = "base"
    area = "general"

    def run(self, ctx: AgentContext, task: dict) -> AgentOutput:  # pragma: no cover - interface
        raise NotImplementedError

    def safe_run(self, ctx: AgentContext, task: dict) -> AgentOutput:
        t0 = time.perf_counter()
        before = len(ctx.tools.calls)
        try:
            out = self.run(ctx, task)
        except Exception as e:  # an agent failure must never take the whole run down
            out = AgentOutput(self.name, error=f"{type(e).__name__}: {e}")
        out.tool_calls = ctx.tools.calls[before:]
        ctx.log.step(self.name, "analyse", {"task": task}, out.tool_calls[:50],
                     {"findings": [f.handoff()["claim"] for f in out.findings], "error": out.error,
                      "tool_call_count": len(out.tool_calls)}, "tools", started=t0)
        return out
