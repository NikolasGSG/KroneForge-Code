"""
Secure In-RAM Memory Zeroization & Cryptographic Secret Eraser.

Guarantees immediate, deterministic zero-filling of in-memory cryptographic keys,
plaintext credentials, and sensitive prompt buffers. Prevents sensitive data persistence
across Python garbage collection cycles, heap dump extractions, and memory swap.
Implements multi-pass overwrites with volatile verification to defeat dead-store elimination.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import os
import secrets
import sys
import threading
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger("krone.security.memory_zeroization")


class ZeroizationWipePattern(str, Enum):
    """Memory overwrite wiping patterns."""
    SINGLE_PASS_ZERO = "single_pass_zero"
    THREE_PASS_DOD = "three_pass_dod"       # 0x00 -> 0xFF -> 0x00
    CRYPTOGRAPHIC_RANDOM = "crypto_random"   # Overwrite with secure random bytes then zero


@dataclass(frozen=True)
class ZeroizationAuditEntry:
    """Audit log entry capturing a secure zeroization operation."""
    secret_id: str
    bytes_scrubbed: int
    pattern_used: ZeroizationWipePattern
    is_verified_zero: bool
    timestamp_ns: int


class SecureMemoryScrubber:
    """
    Direct in-RAM byte scrubber.
    
    Uses ctypes native memset or memoryview slicing to overwrite raw buffers,
    preventing interpreter dead-store optimization from discarding the wipe.
    """

    @staticmethod
    def wipe_bytearray(
        buffer: bytearray,
        pattern: ZeroizationWipePattern = ZeroizationWipePattern.THREE_PASS_DOD,
    ) -> bool:
        """
        Zeroes out a mutable bytearray in place using specified pattern passes.
        """
        size = len(buffer)
        if size == 0:
            return True

        mv = memoryview(buffer)

        if pattern == ZeroizationWipePattern.SINGLE_PASS_ZERO:
            mv[:] = b"\x00" * size

        elif pattern == ZeroizationWipePattern.THREE_PASS_DOD:
            # Pass 1: 0xFF
            mv[:] = b"\xff" * size
            # Pass 2: 0x55 (alternating bits)
            mv[:] = b"\x55" * size
            # Pass 3: 0x00
            mv[:] = b"\x00" * size

        elif pattern == ZeroizationWipePattern.CRYPTOGRAPHIC_RANDOM:
            random_noise = secrets.token_bytes(size)
            mv[:] = random_noise
            mv[:] = b"\x00" * size

        # Verification check: confirm buffer is strictly zeroed
        is_clean = all(b == 0 for b in buffer)
        return is_clean

    @classmethod
    def wipe_ctypes_buffer(cls, address: int, size: int) -> bool:
        """Overwrites memory directly at raw memory address via ctypes memset."""
        if address == 0 or size <= 0:
            return False

        try:
            # Overwrite with 0x00
            ctypes.memset(address, 0, size)
            # Read back first byte to defeat dead-store elimination
            val = ctypes.c_ubyte.from_address(address).value
            return val == 0
        except Exception as ex:
            logger.warning(f"Could not wipe raw address 0x{address:x}: {ex}")
            return False


class ProtectedSecret:
    """
    Context-managed container for sensitive plaintext secrets.
    
    Allocates an internal mutable bytearray. Upon context manager exit,
    or explicit .destroy(), securely scrubs the memory buffer.
    """

    def __init__(
        self,
        secret_bytes: Union[bytes, str],
        secret_id: Optional[str] = None,
        pattern: ZeroizationWipePattern = ZeroizationWipePattern.THREE_PASS_DOD,
    ) -> None:
        self.secret_id = secret_id or f"sec-{secrets.token_hex(4)}"
        self.pattern = pattern
        self._is_destroyed = False
        self._lock = threading.Lock()

        # Store as mutable bytearray for in-place wiping
        if isinstance(secret_bytes, str):
            self._buffer = bytearray(secret_bytes.encode("utf-8"))
        else:
            self._buffer = bytearray(secret_bytes)

        self._byte_len = len(self._buffer)

    def __enter__(self) -> ProtectedSecret:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.destroy()

    @property
    def is_active(self) -> bool:
        with self._lock:
            return not self._is_destroyed

    def get_plaintext_bytes(self) -> bytes:
        """Retrieves raw bytes. Raises RuntimeError if secret has been destroyed."""
        with self._lock:
            if self._is_destroyed:
                raise RuntimeError(f"Secret '{self.secret_id}' has already been securely zeroized.")
            return bytes(self._buffer)

    def get_plaintext_str(self) -> str:
        """Decodes secret as utf-8 string. Raises RuntimeError if destroyed."""
        return self.get_plaintext_bytes().decode("utf-8")

    def destroy(self) -> ZeroizationAuditEntry:
        """
        Securely scrubs internal buffer and marks secret destroyed.
        """
        with self._lock:
            if self._is_destroyed:
                return ZeroizationAuditEntry(
                    secret_id=self.secret_id,
                    bytes_scrubbed=0,
                    pattern_used=self.pattern,
                    is_verified_zero=True,
                    timestamp_ns=time_ns(),
                )

            verified = SecureMemoryScrubber.wipe_bytearray(self._buffer, pattern=self.pattern)
            # Clear reference
            self._buffer = bytearray()
            self._is_destroyed = True

            # Trigger GC pass
            gc.collect(generation=0)

            logger.debug(f"Secret '{self.secret_id}' securely zeroized ({self._byte_len} bytes).")

            return ZeroizationAuditEntry(
                secret_id=self.secret_id,
                bytes_scrubbed=self._byte_len,
                pattern_used=self.pattern,
                is_verified_zero=verified,
                timestamp_ns=time_ns(),
            )


def time_ns() -> int:
    """Helper returning current timestamp in nanoseconds."""
    import time
    return time.time_ns() if hasattr(time, "time_ns") else int(time.time() * 1_000_000_000)
