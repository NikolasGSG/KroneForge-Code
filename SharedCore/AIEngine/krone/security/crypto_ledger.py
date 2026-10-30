"""
Python Cryptographic Audit Trail and Merkle Verification Prover.
Feature 64: High-level tamper-evident audit ledger generating Merkle inclusion proofs
and validating cryptographic hash-chain continuity across all AI operations.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.security.crypto_ledger")


@dataclass
class LedgerEvent:
    event_id: str
    event_type: str
    actor: str
    resource: str
    payload_hash: str
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def compute_leaf_hash(self) -> str:
        raw = f"{self.event_id}:{self.event_type}:{self.actor}:{self.resource}:{self.payload_hash}:{self.timestamp}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LedgerBlock:
    index: int
    timestamp: float
    previous_hash: str
    merkle_root: str
    events: List[LedgerEvent]
    block_hash: str = ""

    def compute_block_hash(self) -> str:
        raw = f"{self.index}:{self.timestamp}:{self.previous_hash}:{self.merkle_root}:{len(self.events)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "timestamp": self.timestamp,
            "previous_hash": self.previous_hash,
            "merkle_root": self.merkle_root,
            "block_hash": self.block_hash,
            "event_count": len(self.events),
            "events": [e.to_dict() for e in self.events],
        }


class CryptographicAuditTrail:
    """
    Manages immutable append-only audit trail with Merkle root computation,
    tamper verification, and inclusion proof generation.
    """

    GENESIS_HASH = "0000000000000000000000000000000000000000000000000000000000000000"

    def __init__(self, ledger_file: Optional[Path] = None) -> None:
        self.ledger_file = ledger_file or Path(".krone/security/audit_ledger.jsonl")
        self._chain: List[LedgerBlock] = []
        self._pending_events: List[LedgerEvent] = []
        self._lock = asyncio.Lock()
        self._init_genesis()

    def _init_genesis(self) -> None:
        if not self._chain:
            genesis = LedgerBlock(
                index=0,
                timestamp=1700000000.0,
                previous_hash=self.GENESIS_HASH,
                merkle_root=self.GENESIS_HASH,
                events=[],
            )
            genesis.block_hash = genesis.compute_block_hash()
            self._chain.append(genesis)

    @staticmethod
    def compute_merkle_root(leaves: List[str]) -> str:
        """Calculates binary Merkle tree root hash from leaf hashes."""
        if not leaves:
            return CryptographicAuditTrail.GENESIS_HASH
        if len(leaves) == 1:
            return leaves[0]

        current = list(leaves)
        while len(current) > 1:
            next_level: List[str] = []
            for i in range(0, len(current), 2):
                if i + 1 < len(current):
                    combined = current[i] + current[i + 1]
                else:
                    combined = current[i] + current[i]
                next_level.append(hashlib.sha256(combined.encode("utf-8")).hexdigest())
            current = next_level

        return current[0]

    async def append_event(
        self,
        event_type: str,
        actor: str,
        resource: str,
        payload_data: Any,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Records an auditable event with cryptographic payload hash."""
        async with self._lock:
            payload_str = json.dumps(payload_data, sort_keys=True, default=str)
            p_hash = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()

            event = LedgerEvent(
                event_id=f"evt_{int(time.time())}_{uuid.uuid4().hex[:6]}",
                event_type=event_type,
                actor=actor,
                resource=resource,
                payload_hash=p_hash,
                timestamp=time.time(),
                metadata=metadata or {},
            )
            self._pending_events.append(event)
            return event.event_id

    async def seal_block(self) -> Optional[LedgerBlock]:
        """Seals accumulated pending events into a new cryptographic block."""
        async with self._lock:
            if not self._pending_events:
                return None

            events = list(self._pending_events)
            self._pending_events.clear()

            leaves = [e.compute_leaf_hash() for e in events]
            root = self.compute_merkle_root(leaves)

            prev_block = self._chain[-1]
            block = LedgerBlock(
                index=prev_block.index + 1,
                timestamp=time.time(),
                previous_hash=prev_block.block_hash,
                merkle_root=root,
                events=events,
            )
            block.block_hash = block.compute_block_hash()

            self._chain.append(block)

            # Persist to disk asynchronously
            await self._persist_block_async(block)
            logger.info("Sealed Audit Block #%d with %d events (Hash: %s)",
                        block.index, len(events), block.block_hash[:8])
            return block

    async def _persist_block_async(self, block: LedgerBlock) -> None:
        def _write() -> None:
            self.ledger_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.ledger_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(block.to_dict()) + "\n")

        await asyncio.to_thread(_write)

    async def verify_chain_integrity(self) -> Tuple[bool, str]:
        """Validates all block hashes, previous hash pointers, and Merkle roots."""
        async with self._lock:
            for idx, block in enumerate(self._chain):
                # Verify block hash
                comp_hash = block.compute_block_hash()
                if comp_hash != block.block_hash:
                    return False, f"Block #{block.index} hash mismatch (tampered block header)"

                # Verify previous pointer
                if idx > 0:
                    prev = self._chain[idx - 1]
                    if block.previous_hash != prev.block_hash:
                        return False, f"Block #{block.index} broken link to previous block #{prev.index}"

                # Verify Merkle root
                if block.events:
                    leaves = [e.compute_leaf_hash() for e in block.events]
                    comp_root = self.compute_merkle_root(leaves)
                    if comp_root != block.merkle_root:
                        return False, f"Block #{block.index} Merkle root mismatch (tampered event data)"

            return True, f"Audit chain verified intact ({len(self._chain)} blocks)"

    async def generate_inclusion_proof(self, event_id: str) -> Optional[Dict[str, Any]]:
        """Generates Merkle inclusion proof path for a specific event."""
        async with self._lock:
            target_block: Optional[LedgerBlock] = None
            target_index = -1

            for block in self._chain:
                for idx, ev in enumerate(block.events):
                    if ev.event_id == event_id:
                        target_block = block
                        target_index = idx
                        break
                if target_block:
                    break

            if not target_block or target_index == -1:
                return None

            leaves = [e.compute_leaf_hash() for e in target_block.events]
            target_leaf = leaves[target_index]

            # Generate binary sibling path
            proof: List[Tuple[str, str]] = []  # (sibling_hash, direction "left" | "right")
            current = list(leaves)
            curr_idx = target_index

            while len(current) > 1:
                next_level: List[str] = []
                for i in range(0, len(current), 2):
                    sibling_idx = i + 1 if i + 1 < len(current) else i
                    if i == curr_idx:
                        proof.append((current[sibling_idx], "right"))
                    elif sibling_idx == curr_idx:
                        proof.append((current[i], "left"))

                    combined = current[i] + current[sibling_idx]
                    next_level.append(hashlib.sha256(combined.encode("utf-8")).hexdigest())

                curr_idx = curr_idx // 2
                current = next_level

            return {
                "event_id": event_id,
                "block_index": target_block.index,
                "leaf_hash": target_leaf,
                "merkle_root": target_block.merkle_root,
                "proof_path": proof,
            }
