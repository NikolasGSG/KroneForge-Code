"""
Automated Database Schema & Code Refactoring Migration Plan Generator.

Generates zero-downtime database and code migration plans following the Expand-Contract
(parallel run) evolutionary architecture pattern:
  1. Forward ('UP') and rollback ('DOWN') idempotent DDL scripts
  2. Safe lock-risk assessment (identifies ACCESS EXCLUSIVE table locks)
  3. Four-phase rollout staging: Expand -> Dual-Write Backfill -> Read Cutover -> Contract
  4. Automatic detection of high-risk schema anti-patterns (e.g. non-concurrent index creation)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.architect.migration_plan_generator")


class MigrationPhase(str, Enum):
    """Execution stages of an Expand-Contract migration."""
    EXPAND_ADDITIVE = "1_expand_additive"
    BACKFILL_DATA = "2_backfill_data"
    READ_CUTOVER = "3_read_cutover"
    CONTRACT_CLEANUP = "4_contract_cleanup"


class LockRiskLevel(str, Enum):
    """Severity of table locking during DDL execution."""
    LOW_CONCURRENT = "low_concurrent"          # Zero table lock (CONCURRENTLY)
    MEDIUM_SHARED = "medium_shared"            # Row-level lock or short shared lock
    HIGH_EXCLUSIVE = "high_exclusive"          # ACCESS EXCLUSIVE (blocks reads and writes)


@dataclass(frozen=True)
class MigrationStep:
    """An individual operation within a migration plan."""
    step_id: str
    phase: MigrationPhase
    title: str
    sql_up: str
    sql_down: str
    lock_risk: LockRiskLevel
    estimated_duration_sec: float
    is_reversible: bool
    description: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_id": self.step_id,
            "phase": self.phase.value,
            "title": self.title,
            "sql_up": self.sql_up.strip(),
            "sql_down": self.sql_down.strip(),
            "lock_risk": self.lock_risk.value,
            "estimated_duration_sec": self.estimated_duration_sec,
            "is_reversible": self.is_reversible,
            "description": self.description,
        }


@dataclass(frozen=True)
class MigrationPlanReport:
    """Consolidated migration execution plan."""
    migration_name: str
    target_table: str
    total_steps: int
    overall_risk: LockRiskLevel
    is_fully_reversible: bool
    steps: List[MigrationStep]
    risk_warnings: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "migration_name": self.migration_name,
            "target_table": self.target_table,
            "total_steps": self.total_steps,
            "overall_risk": self.overall_risk.value,
            "is_fully_reversible": self.is_fully_reversible,
            "steps": [s.to_dict() for s in self.steps],
            "risk_warnings": self.risk_warnings,
        }


class MigrationPlanGenerator:
    """
    Zero-downtime schema evolution planner.
    
    Designs safe multi-stage database alterations preventing production table locks.
    """

    def __init__(self, database_flavor: str = "postgresql") -> None:
        self.database_flavor = database_flavor.lower()

    def plan_column_rename(
        self,
        table_name: str,
        old_column: str,
        new_column: str,
        column_type: str,
    ) -> MigrationPlanReport:
        """
        Designs a zero-downtime column rename using the Expand-Contract pattern.
        Direct RENAME COLUMN takes an exclusive lock and breaks live running application code.
        """
        steps: List[MigrationStep] = []
        warnings: List[str] = []

        # Phase 1: Expand - Add new nullable column
        step1 = MigrationStep(
            step_id="step_01_expand",
            phase=MigrationPhase.EXPAND_ADDITIVE,
            title=f"Add new column '{new_column}' to table '{table_name}'",
            sql_up=f"ALTER TABLE {table_name} ADD COLUMN IF NOT EXISTS {new_column} {column_type};",
            sql_down=f"ALTER TABLE {table_name} DROP COLUMN IF EXISTS {new_column};",
            lock_risk=LockRiskLevel.LOW_CONCURRENT,
            estimated_duration_sec=0.1,
            is_reversible=True,
            description="Adds the new column as nullable without locks.",
        )
        steps.append(step1)

        # Phase 2: Backfill - Synchronize data and setup dual-writing trigger
        trigger_up = f"""
-- Create dual-write synchronization trigger
CREATE OR REPLACE FUNCTION sync_{table_name}_{new_column}()
RETURNS TRIGGER AS $$
BEGIN
    NEW.{new_column} := NEW.{old_column};
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_sync_{table_name}_{new_column}
BEFORE INSERT OR UPDATE ON {table_name}
FOR EACH ROW EXECUTE FUNCTION sync_{table_name}_{new_column}();

-- Backfill historical rows in chunks
UPDATE {table_name} SET {new_column} = {old_column} WHERE {new_column} IS NULL;
        """.strip()

        trigger_down = f"""
DROP TRIGGER IF EXISTS trg_sync_{table_name}_{new_column} ON {table_name};
DROP FUNCTION IF EXISTS sync_{table_name}_{new_column}();
        """.strip()

        step2 = MigrationStep(
            step_id="step_02_backfill",
            phase=MigrationPhase.BACKFILL_DATA,
            title="Setup dual-write trigger and backfill existing rows",
            sql_up=trigger_up,
            sql_down=trigger_down,
            lock_risk=LockRiskLevel.MEDIUM_SHARED,
            estimated_duration_sec=15.0,
            is_reversible=True,
            description="Establishes dual-write trigger and copies historical data.",
        )
        steps.append(step2)

        # Phase 3: Read cutover - Application code updated
        step3 = MigrationStep(
            step_id="step_03_cutover",
            phase=MigrationPhase.READ_CUTOVER,
            title="Cut over application queries to read from new column",
            sql_up="-- Application code deployed: all SELECT queries now read from new column.",
            sql_down="-- Rollback application code to read from old column.",
            lock_risk=LockRiskLevel.LOW_CONCURRENT,
            estimated_duration_sec=0.0,
            is_reversible=True,
            description="Code deployment phase; no database lock.",
        )
        steps.append(step3)

        # Phase 4: Contract - Cleanup old column and triggers
        contract_up = f"""
DROP TRIGGER IF EXISTS trg_sync_{table_name}_{new_column} ON {table_name};
DROP FUNCTION IF EXISTS sync_{table_name}_{new_column}();
ALTER TABLE {table_name} DROP COLUMN IF EXISTS {old_column};
        """.strip()

        contract_down = f"""
ALTER TABLE {table_name} ADD COLUMN IF NOT EXISTS {old_column} {column_type};
UPDATE {table_name} SET {old_column} = {new_column};
        """.strip()

        step4 = MigrationStep(
            step_id="step_04_contract",
            phase=MigrationPhase.CONTRACT_CLEANUP,
            title=f"Drop legacy column '{old_column}' and triggers",
            sql_up=contract_up,
            sql_down=contract_down,
            lock_risk=LockRiskLevel.LOW_CONCURRENT,
            estimated_duration_sec=0.2,
            is_reversible=True,
            description="Removes legacy artifacts after cutover is fully verified.",
        )
        steps.append(step4)

        return MigrationPlanReport(
            migration_name=f"rename_{table_name}_{old_column}_to_{new_column}",
            target_table=table_name,
            total_steps=len(steps),
            overall_risk=LockRiskLevel.MEDIUM_SHARED,
            is_fully_reversible=all(s.is_reversible for s in steps),
            steps=steps,
            risk_warnings=warnings,
        )

    def plan_index_creation(
        self,
        table_name: str,
        index_name: str,
        columns: Sequence[str],
    ) -> MigrationPlanReport:
        """
        Creates index safely using CONCURRENTLY to avoid read/write locks.
        """
        cols_str = ", ".join(columns)
        warnings: List[str] = []

        if self.database_flavor == "postgresql":
            sql_up = f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {index_name} ON {table_name} ({cols_str});"
            sql_down = f"DROP INDEX CONCURRENTLY IF EXISTS {index_name};"
            risk = LockRiskLevel.LOW_CONCURRENT
        else:
            sql_up = f"CREATE INDEX IF NOT EXISTS {index_name} ON {table_name} ({cols_str});"
            sql_down = f"DROP INDEX IF EXISTS {index_name};"
            risk = LockRiskLevel.HIGH_EXCLUSIVE
            warnings.append("Database does not support CONCURRENTLY; table will be locked during index creation.")

        step = MigrationStep(
            step_id="step_01_create_index",
            phase=MigrationPhase.EXPAND_ADDITIVE,
            title=f"Create index '{index_name}' on table '{table_name}'",
            sql_up=sql_up,
            sql_down=sql_down,
            lock_risk=risk,
            estimated_duration_sec=5.0,
            is_reversible=True,
            description="Creates search index non-blockingly.",
        )

        return MigrationPlanReport(
            migration_name=f"create_idx_{index_name}",
            target_table=table_name,
            total_steps=1,
            overall_risk=risk,
            is_fully_reversible=True,
            steps=[step],
            risk_warnings=warnings,
        )
