"""
KroneForge v2.0 - Per-Session Token Cost & Budget Enforcer
Feature Reference: Feature 100 (Per-Session Token Cost & Budget Enforcer)

Tracks per-tenant and per-session token expenditures across local and cloud providers,
enforces hard/soft budget quotas, and maintains an immutable billing audit ledger.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("krone.telemetry.cost_tracker")


class BudgetExhaustedError(Exception):
    """Raised when an operation breaches the hard spend quota."""
    pass


@dataclass
class ModelPricing:
    input_cost_per_million: float
    output_cost_per_million: float
    cached_input_cost_per_million: float = 0.0


@dataclass
class CostRecord:
    session_id: str
    tenant_id: str
    model_id: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    cost_usd: float
    timestamp: float = field(default_factory=time.time)


@dataclass
class BudgetConfig:
    soft_budget_usd: float = 10.0
    hard_budget_usd: float = 50.0
    force_local_fallback_on_breach: bool = True


# Canonical pricing reference (USD per 1,000,000 tokens)
DEFAULT_PRICING: Dict[str, ModelPricing] = {
    # Local models: $0.00 API cost
    "krone-coder-14b-q4": ModelPricing(0.0, 0.0),
    "krone-coder-7b-q4": ModelPricing(0.0, 0.0),
    "default_local": ModelPricing(0.0, 0.0),
    # Cloud providers
    "claude-3-7-sonnet": ModelPricing(3.00, 15.00, 0.30),
    "claude-3-5-haiku": ModelPricing(0.80, 4.00, 0.08),
    "gemini-2.5-pro": ModelPricing(1.25, 5.00, 0.30),
    "gemini-2.5-flash": ModelPricing(0.075, 0.30, 0.01875),
    "gpt-4o": ModelPricing(2.50, 10.00, 1.25),
}


class TokenCostTracker:
    """
    Accounting and financial budget supervisor for inference workflows.
    Maintains session ledgers and halts executions that breach spend limits.
    """

    def __init__(
        self,
        ledger_path: Optional[str | Path] = None,
        default_budget: Optional[BudgetConfig] = None,
    ) -> None:
        self._ledger_path = Path(
            ledger_path or Path.home() / ".kroneforge" / "telemetry" / "cost_ledger.jsonl"
        ).resolve()
        self.default_budget = default_budget or BudgetConfig()

        self._session_costs: Dict[str, float] = {}
        self._tenant_costs: Dict[str, float] = {}
        self._custom_budgets: Dict[str, BudgetConfig] = {}
        self._lock = asyncio.Lock()
        self._initialized = False

    async def initialize(self) -> None:
        """Initializes directory structure and reads historical ledger totals."""
        async with self._lock:
            if self._initialized:
                return

            await asyncio.to_thread(self._ledger_path.parent.mkdir, parents=True, exist_ok=True)
            await asyncio.to_thread(self._read_ledger_sync)
            self._initialized = True
            logger.info("Cost tracker initialized. Recorded ledger entries at %s", self._ledger_path)

    def _read_ledger_sync(self) -> None:
        if not self._ledger_path.exists():
            return

        try:
            with open(self._ledger_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    sid = rec.get("session_id", "default")
                    tid = rec.get("tenant_id", "default")
                    cost = float(rec.get("cost_usd", 0.0))

                    self._session_costs[sid] = self._session_costs.get(sid, 0.0) + cost
                    self._tenant_costs[tid] = self._tenant_costs.get(tid, 0.0) + cost
        except Exception as e:
            logger.error("Failed to read cost ledger: %s", e)

    def calculate_cost(
        self,
        model_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
    ) -> float:
        """Calculates exact dollar cost for a token transaction."""
        pricing = DEFAULT_PRICING.get(model_id, DEFAULT_PRICING["default_local"])
        prompt_cost = (prompt_tokens / 1_000_000.0) * pricing.input_cost_per_million
        comp_cost = (completion_tokens / 1_000_000.0) * pricing.output_cost_per_million
        cache_cost = (cached_tokens / 1_000_000.0) * pricing.cached_input_cost_per_million
        return prompt_cost + comp_cost + cache_cost

    async def record_usage(
        self,
        session_id: str,
        tenant_id: str,
        model_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
    ) -> CostRecord:
        """Records token usage, verifies budget limits, and appends to ledger."""
        await self.initialize()
        cost = self.calculate_cost(model_id, prompt_tokens, completion_tokens, cached_tokens)

        async with self._lock:
            current_session_spend = self._session_costs.get(session_id, 0.0) + cost
            current_tenant_spend = self._tenant_costs.get(tenant_id, 0.0) + cost

            budget = self._custom_budgets.get(tenant_id, self.default_budget)

            # Check Hard Cap
            if current_session_spend > budget.hard_budget_usd or current_tenant_spend > budget.hard_budget_usd:
                msg = (
                    f"Hard budget cap exceeded: spend ${current_session_spend:.4f} > "
                    f"${budget.hard_budget_usd:.2f} for session {session_id}"
                )
                logger.error(msg)
                raise BudgetExhaustedError(msg)

            # Check Soft Cap warning
            if current_session_spend > budget.soft_budget_usd:
                logger.warning(
                    "Soft budget cap reached: spend $%.4f > $%.2f for session %s",
                    current_session_spend,
                    budget.soft_budget_usd,
                    session_id,
                )

            self._session_costs[session_id] = current_session_spend
            self._tenant_costs[tenant_id] = current_tenant_spend

        record = CostRecord(
            session_id=session_id,
            tenant_id=tenant_id,
            model_id=model_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            cost_usd=cost,
        )

        def _append_sync() -> None:
            with open(self._ledger_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(record)) + "\n")

        await asyncio.to_thread(_append_sync)
        return record

    async def get_session_spend(self, session_id: str) -> float:
        await self.initialize()
        async with self._lock:
            return self._session_costs.get(session_id, 0.0)

    async def get_tenant_spend(self, tenant_id: str) -> float:
        await self.initialize()
        async with self._lock:
            return self._tenant_costs.get(tenant_id, 0.0)
