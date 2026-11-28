"""Settings (from environment) and the business profile (set once by the founder, FR-06)."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    llm_mode: str = field(default_factory=lambda: _env("KAIZEN_LLM_MODE", "hybrid"))
    cloud_model: str = field(default_factory=lambda: _env("KAIZEN_CLOUD_MODEL", "claude-opus-5-5"))
    monthly_budget_inr: float = field(default_factory=lambda: float(_env("KAIZEN_MONTHLY_BUDGET_INR", "2000")))
    usd_inr: float = field(default_factory=lambda: float(_env("KAIZEN_USD_INR", "88")))
    ollama_url: str = field(default_factory=lambda: _env("KAIZEN_OLLAMA_URL", "http://localhost:11434"))
    local_model: str = field(default_factory=lambda: _env("KAIZEN_LOCAL_MODEL", "qwen3:4b"))
    data_dir: Path = field(default_factory=lambda: (ROOT / _env("KAIZEN_DATA_DIR", "data")).resolve())

    @property
    def db_path(self) -> Path:
        return self.data_dir / "kaizen.duckdb"

    @property
    def profile_path(self) -> Path:
        return self.data_dir / "business_profile.json"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"


@dataclass
class BusinessProfile:
    brand_name: str = "Glow & Co (synthetic demo brand)"
    categories: list[str] = field(default_factory=lambda: ["beauty_personal_care"])
    target_cm_pct: float = 25.0            # target contribution margin, % of net revenue
    default_lead_time_days: int = 21
    supplier_lead_times: dict[str, int] = field(default_factory=dict)  # sku_id -> days
    service_level_z: float = 1.65          # ~95% service level for safety stock
    review_period_days: int = 30           # reorder quantity covers lead time + this
    credit_lines: list[dict] = field(default_factory=lambda: [
        {"lender": "Working-capital line (synthetic)", "limit_inr": 2500000, "drawn_inr": 1000000, "emi_inr": 120000}
    ])
    competitors: list[str] = field(default_factory=lambda: ["DermaLeaf", "SkinVeda", "PureRoot"])
    alert_thresholds: dict[str, float] = field(default_factory=lambda: {
        "competitor_price_cut_pct": 10.0,
        "runway_weeks": 8.0,
        "dead_stock_cover_days": 120.0,
    })

    @classmethod
    def load(cls, path: Path) -> "BusinessProfile":
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
            return cls(**known)
        return cls()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")

    def lead_time(self, sku_id: str, fallback: int | None = None) -> int:
        if sku_id in self.supplier_lead_times:
            return int(self.supplier_lead_times[sku_id])
        return int(fallback if fallback else self.default_lead_time_days)
