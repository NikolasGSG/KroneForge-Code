import os
import json
import base64
import shutil
import secrets
import logging
import threading
from pathlib import Path
from typing import Dict, Any, Optional

from config import settings

logger = logging.getLogger("SecureVault")

try:
    import keyring
except ImportError:
    keyring = None
    logger.warning("Keyring module not installed. Native OS Credential Manager integration disabled.")

try:
    from cryptography.fernet import Fernet, InvalidToken
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
except ImportError:
    Fernet = None
    logger.error("Cryptography module missing. Install 'cryptography' to enable secure vault operations.")

class SecureVault:
    """
    Cryptographic vault managing sensitive configuration and vertical secrets.
    Enforces per-installation salts, dynamic master keys, atomic file writes,
    concurrency locks, and corruption recovery backups.
    """
    _instance = None
    SERVICE_NAME = "KroneForge_Secure_Vault"
    KEY_ACCOUNT = "master_key"

    def __init__(self):
        self._lock = threading.Lock()
        self.vault_dir = Path(settings.WORKSPACE_ROOT) / ".krone" / "vault"
        self.data_file = self.vault_dir / "secrets.vault"
        self.salt_file = self.vault_dir / "vault.salt"
        self.backup_dir = self.vault_dir / "backups"

        # Ensure vault directories exist
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.backup_dir.mkdir(parents=True, exist_ok=True)

        self.fernet = self._initialize_crypto()

    @classmethod
    def get_instance(cls) -> 'SecureVault':
        if cls._instance is None:
            cls._instance = SecureVault()
        return cls._instance

    def _get_or_create_salt(self) -> bytes:
        """
        Retrieves or initializes a per-machine cryptographic salt.
        Eliminates the CVE-grade static hardcoded salt.
        """
        if self.salt_file.exists():
            try:
                raw_salt = self.salt_file.read_bytes()
                if len(raw_salt) >= 16:
                    return raw_salt
            except Exception as e:
                logger.warning(f"Failed to read existing vault salt: {e}")

        new_salt = secrets.token_bytes(32)
        try:
            self.salt_file.write_bytes(new_salt)
            if os.name != "nt":
                os.chmod(self.salt_file, 0o600)
            logger.info("Initialized unique machine-specific cryptographic salt for SecureVault.")
        except Exception as e:
            logger.error(f"Failed to persist vault salt: {e}")
        return new_salt

    def _initialize_crypto(self) -> Any:
        """
        Initializes Fernet cipher engine using OS Keyring or hardened PBKDF2HMAC KDF
        with 600,000 rounds and a per-machine random salt.
        """
        if Fernet is None:
            raise RuntimeError("The 'cryptography' library is strictly required for SecureVault.")

        # 1. Attempt OS Keyring retrieval
        if keyring is not None:
            try:
                stored_key_b64 = keyring.get_password(self.SERVICE_NAME, self.KEY_ACCOUNT)
                if stored_key_b64:
                    return Fernet(stored_key_b64.encode('utf-8'))
                
                # Generate new key for Keyring
                new_key = Fernet.generate_key()
                keyring.set_password(self.SERVICE_NAME, self.KEY_ACCOUNT, new_key.decode('utf-8'))
                logger.info("Master encryption key generated and secured in OS Credential Manager.")
                return Fernet(new_key)
            except Exception as e:
                logger.warning(f"OS Credential Manager unavailable ({e}). Falling back to PBKDF2HMAC derivation.")

        # 2. Hardened PBKDF2HMAC derivation using dynamic master key + unique machine salt
        master_password = settings.get_master_key()
        salt = self._get_or_create_salt()

        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=600000,
        )
        derived_key = base64.urlsafe_b64encode(kdf.derive(master_password.encode('utf-8')))
        return Fernet(derived_key)

    def _create_corruption_backup(self) -> Optional[Path]:
        """Creates a timestamped backup copy when vault decryption fails."""
        if self.data_file.exists():
            import time
            backup_path = self.backup_dir / f"secrets.vault.corrupt.{int(time.time())}"
            try:
                shutil.copy2(self.data_file, backup_path)
                logger.critical(f"Corrupted vault file preserved at: {backup_path}")
                return backup_path
            except Exception as e:
                logger.error(f"Failed to create corruption backup: {e}")
        return None

    def _read_vault(self) -> Dict[str, Any]:
        """Reads and decrypts secrets with thread synchronization and corruption safeguards."""
        with self._lock:
            if not self.data_file.exists():
                return {}

            try:
                encrypted_data = self.data_file.read_bytes()
                if not encrypted_data:
                    return {}
                decrypted_bytes = self.fernet.decrypt(encrypted_data)
                return json.loads(decrypted_bytes.decode('utf-8'))
            except (InvalidToken, Exception) as e:
                backup = self._create_corruption_backup()
                logger.critical(
                    f"Decryption failed for {self.data_file}. Possible key mismatch or data corruption: {e}. "
                    f"Backup staged at {backup}."
                )
                raise RuntimeError(
                    f"Vault integrity failure: unable to decrypt secrets.vault with the active key. "
                    f"Backup preserved at {backup}."
                )

    def _write_vault(self, data: Dict[str, Any]) -> bool:
        """Atomically persists encrypted secrets via temporary file replacement."""
        with self._lock:
            try:
                json_bytes = json.dumps(data, indent=2).encode('utf-8')
                encrypted_bytes = self.fernet.encrypt(json_bytes)

                # Write to temp file then atomic rename
                temp_file = self.data_file.with_suffix('.tmp')
                temp_file.write_bytes(encrypted_bytes)
                if os.name != "nt":
                    os.chmod(temp_file, 0o600)
                
                # Atomic swap
                temp_file.replace(self.data_file)
                return True
            except Exception as e:
                logger.error(f"Failed to write encrypted vault file: {e}", exc_info=True)
                return False

    def store_secret(self, key: str, value: str, vertical: str = "general") -> bool:
        """Stores a namespaced secret safely within vertical boundaries."""
        if not key or value is None:
            logger.warning("store_secret rejected empty key or None value.")
            return False

        data = self._read_vault()
        namespaced_key = f"{vertical}:{key}"
        data[namespaced_key] = value
        
        success = self._write_vault(data)
        if success:
            logger.info(f"Secret '{namespaced_key}' encrypted and persisted.")
        return success

    def get_secret(self, key: str, vertical: str = "general") -> Optional[str]:
        """Retrieves and decrypts a secret."""
        if not key:
            return None

        data = self._read_vault()
        namespaced_key = f"{vertical}:{key}"
        return data.get(namespaced_key)

    def delete_secret(self, key: str, vertical: str = "general") -> bool:
        """Permanently deletes a namespaced secret."""
        if not key:
            return False

        data = self._read_vault()
        namespaced_key = f"{vertical}:{key}"
        if namespaced_key in data:
            del data[namespaced_key]
            success = self._write_vault(data)
            if success:
                logger.info(f"Secret '{namespaced_key}' successfully revoked.")
            return success
        return False

# Global singleton instance
vault_instance = SecureVault.get_instance()
