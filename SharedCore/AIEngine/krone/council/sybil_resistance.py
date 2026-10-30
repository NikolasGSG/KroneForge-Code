"""
KroneForge v2.0 - Cryptographic Sybil-Resistance & Stake-Weighted Peer Validator
Feature Reference: Feature 118 (Cryptographic Sybil-Resistance & Stake-Weighted Peer Validator)

Defends decentralized P2P agent swarms against Sybil attacks through Proof-of-Work (PoW)
handshake puzzles, historical contribution staking, and peer endorsement quorums.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import secrets
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set

logger = logging.getLogger("krone.council.sybil_resistance")


class SybilValidationError(Exception):
    """Raised when a node fails Sybil-resistance validation."""
    pass


@dataclass
class PowChallenge:
    challenge_id: str
    difficulty_bits: int
    prefix: str
    expires_at: float


@dataclass
class ValidatedPeer:
    node_id: str
    stake_score: float
    difficulty_solved: int
    attested_by: List[str]
    registered_at: float = field(default_factory=time.time)
    is_active: bool = True

    @property
    def effective_voting_weight(self) -> float:
        # Bounded weight: base 1.0 + stake scaling
        return max(0.5, min(10.0, 1.0 + self.stake_score / 100.0))


class SybilResistanceValidator:
    """
    Validates joining peer nodes and computes stake-weighted voting power
    to prevent identity proliferation in decentralized swarms.
    """

    def __init__(
        self,
        default_difficulty_bits: int = 16,
        challenge_ttl_sec: float = 60.0,
        required_attestations: int = 2,
    ) -> None:
        self.default_difficulty_bits = default_difficulty_bits
        self.challenge_ttl_sec = challenge_ttl_sec
        self.required_attestations = required_attestations

        self._active_challenges: Dict[str, PowChallenge] = {}
        self._peers: Dict[str, ValidatedPeer] = {}
        self._lock = asyncio.Lock()

    def generate_challenge(self) -> PowChallenge:
        """Issues a fresh Proof-of-Work puzzle for node onboarding."""
        c = PowChallenge(
            challenge_id=f"syb_{secrets.token_hex(8)}",
            difficulty_bits=self.default_difficulty_bits,
            prefix=secrets.token_hex(16),
            expires_at=time.time() + self.challenge_ttl_sec,
        )
        self._active_challenges[c.challenge_id] = c
        return c

    def verify_pow_solution(
        self,
        challenge_id: str,
        node_id: str,
        nonce: int,
    ) -> bool:
        """Verifies if the submitted nonce solves the hash difficulty puzzle."""
        c = self._active_challenges.get(challenge_id)
        if not c or time.time() > c.expires_at:
            return False

        candidate_data = f"{c.prefix}:{node_id}:{nonce}".encode("utf-8")
        hash_digest = hashlib.sha256(candidate_data).digest()

        # Check required leading zero bits
        needed_zero_bytes = c.difficulty_bits // 8
        remaining_bits = c.difficulty_bits % 8

        if hash_digest[:needed_zero_bytes] != b"\x00" * needed_zero_bytes:
            return False

        if remaining_bits > 0:
            next_byte = hash_digest[needed_zero_bytes]
            if (next_byte >> (8 - remaining_bits)) != 0:
                return False

        # Solution verified; consume challenge
        self._active_challenges.pop(challenge_id, None)
        return True

    async def register_node(
        self,
        challenge_id: str,
        node_id: str,
        nonce: int,
        attesting_peer_ids: Optional[List[str]] = None,
    ) -> ValidatedPeer:
        """Validates PoW and peer attestations, admitting node into the verified swarm."""
        async with self._lock:
            if not self.verify_pow_solution(challenge_id, node_id, nonce):
                raise SybilValidationError(f"Node '{node_id}' failed Proof-of-Work challenge.")

            attestations = attesting_peer_ids or []
            # Check attestation requirement if existing peer network is established
            if len(self._peers) >= 3 and len(attestations) < self.required_attestations:
                raise SybilValidationError(
                    f"Node '{node_id}' requires {self.required_attestations} attestations, got {len(attestations)}."
                )

            peer = ValidatedPeer(
                node_id=node_id,
                stake_score=10.0,  # Starting stake
                difficulty_solved=self.default_difficulty_bits,
                attested_by=attestations,
            )
            self._peers[node_id] = peer
            logger.info("Validated and admitted node '%s' (weight: %.2f)", node_id, peer.effective_voting_weight)
            return peer

    async def get_voting_weight(self, node_id: str) -> float:
        """Returns the bounded voting weight for a registered node."""
        async with self._lock:
            p = self._peers.get(node_id)
            if not p or not p.is_active:
                return 0.0
            return p.effective_voting_weight

    async def reward_stake(self, node_id: str, points: float) -> None:
        """Rewards node stake for verified computations."""
        async with self._lock:
            if node_id in self._peers:
                self._peers[node_id].stake_score += points

    async def slash_stake(self, node_id: str, penalty: float) -> None:
        """Slashes node stake for protocol infractions or rogue votes."""
        async with self._lock:
            if node_id in self._peers:
                self._peers[node_id].stake_score = max(0.0, self._peers[node_id].stake_score - penalty)
                logger.warning("Slashed node '%s' stake by %.1f (New stake: %.1f)", node_id, penalty, self._peers[node_id].stake_score)
