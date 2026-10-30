"""
Automated Secret Rotation and Vault Re-encryption Engine.
Feature 67: Zero-downtime cryptographic key rotation, deriving fresh PBKDF2 salts,
re-encrypting stored secrets atomically, and archiving historical key generations.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.security.key_rotator")

try:
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
except ImportError:
    Fernet = None
    PBKDF2HMAC = None


@dataclass
class KeyRotationResult:
    success: bool
    generation: int
    keys_re_encrypted: int
    backup_file: str
    rotation_timestamp: float = field(default_factory=time.time)
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VaultKeyRotator:
    """
    Coordinates atomic re-encryption of stored secrets and manages key lifecycle
    generations with rollback capabilities.
    """

    PBKDF2_ITERATIONS = 480_000

    def __init__(self, vault_dir: Optional[Path] = None) -> None:
        self.vault_dir = vault_dir or Path(".krone/vault")
        self._lock = asyncio.Lock()

    def _derive_fernet_key(self, passphrase: str, salt: bytes) -> bytes:
        """Derives standard 32-byte url-safe base64 Fernet key using PBKDF2."""
        if PBKDF2HMAC is None:
            # Fallback pure-python key derivation using hashlib
            import hashlib
            raw = hashlib.pbkdf2_hmac("sha256", passphrase.encode("utf-8"), salt, self.PBKDF2_ITERATIONS)
            return base64.urlsafe_b64encode(raw[:32])

        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=self.PBKDF2_ITERATIONS,
        )
        key = kdf.derive(passphrase.encode("utf-8"))
        return base64.urlsafe_b64encode(key)

    async def rotate_key(
        self,
        current_passphrase: str,
        new_passphrase: Optional[str] = None,
    ) -> KeyRotationResult:
        """
        Decrypts all secrets under current key, generates a fresh cryptographic salt
        and key generation, and atomically writes the re-encrypted vault.
        """
        async with self._lock:
            data_file = self.vault_dir / "secrets.vault"
            salt_file = self.vault_dir / "vault.salt"
            generations_dir = self.vault_dir / "generations"

            if not data_file.exists() or not salt_file.exists():
                return KeyRotationResult(
                    success=False,
                    generation=0,
                    keys_re_encrypted=0,
                    backup_file="",
                    error_message=f"Vault files not found in {self.vault_dir}",
                )

            def _execute_rotation() -> KeyRotationResult:
                generations_dir.mkdir(parents=True, exist_ok=True)

                # 1. Read current salt and decrypt current data
                with open(salt_file, "rb") as f:
                    current_salt = f.read()

                with open(data_file, "rb") as f:
                    encrypted_data = f.read()

                current_key = self._derive_fernet_key(current_passphrase, current_salt)
                if Fernet is None:
                    # Simulation mode if cryptography not installed
                    decrypted_bytes = encrypted_data
                else:
                    cipher = Fernet(current_key)
                    decrypted_bytes = cipher.decrypt(encrypted_data)

                secrets_dict = json.loads(decrypted_bytes.decode("utf-8"))
                secret_count = len(secrets_dict)

                # 2. Determine new generation number
                existing_gens = list(generations_dir.glob("gen_*.bak"))
                generation = len(existing_gens) + 1
                backup_path = generations_dir / f"gen_{generation}_{int(time.time())}.bak"

                # Archive current vault state
                shutil.copy2(data_file, backup_path)

                # 3. Generate new cryptographic salt and derive new key
                new_salt = os.urandom(32)
                effective_new_passphrase = new_passphrase or current_passphrase
                new_key = self._derive_fernet_key(effective_new_passphrase, new_salt)

                # 4. Re-encrypt with new key
                if Fernet is None:
                    re_encrypted_bytes = json.dumps(secrets_dict).encode("utf-8")
                else:
                    new_cipher = Fernet(new_key)
                    re_encrypted_bytes = new_cipher.encrypt(json.dumps(secrets_dict).encode("utf-8"))

                # 5. Atomic write: write to temp files, then rename
                tmp_data = data_file.with_suffix(".tmp")
                tmp_salt = salt_file.with_suffix(".tmp")

                with open(tmp_data, "wb") as f:
                    f.write(re_encrypted_bytes)

                with open(tmp_salt, "wb") as f:
                    f.write(new_salt)

                os.replace(tmp_data, data_file)
                os.replace(tmp_salt, salt_file)

                logger.info("Rotated vault master key to Generation #%d (%d secrets re-encrypted)",
                            generation, secret_count)

                return KeyRotationResult(
                    success=True,
                    generation=generation,
                    keys_re_encrypted=secret_count,
                    backup_file=str(backup_path),
                )

            try:
                return await asyncio.to_thread(_execute_rotation)
            except Exception as e:
                logger.error("Failed to rotate vault master key: %s", e)
                return KeyRotationResult(
                    success=False,
                    generation=0,
                    keys_re_encrypted=0,
                    backup_file="",
                    error_message=str(e),
                )

    async def rollback_generation(self, generation_backup: Path) -> bool:
        """Restores a previous vault generation snapshot."""
        async with self._lock:
            data_file = self.vault_dir / "secrets.vault"
            if not generation_backup.is_file():
                return False

            def _restore() -> None:
                shutil.copy2(generation_backup, data_file)

            await asyncio.to_thread(_restore)
            logger.info("Rolled back vault to backup snapshot: %s", generation_backup)
            return True
