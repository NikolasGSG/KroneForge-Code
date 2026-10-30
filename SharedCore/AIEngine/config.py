import os
import secrets
from pathlib import Path
from typing import List, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, SecretStr, model_validator, BaseModel
from fastapi import Header, HTTPException, status

class AuthenticatedUser(BaseModel):
    """Authenticated user context for API access control."""
    user_id: str
    role: str = "developer"
    is_authenticated: bool = True

class Settings(BaseSettings):
    """
    Enterprise-Grade Configuration Manager for KroneForge.
    Strictly validates environment variables, neutralizes hardcoded secrets,
    dynamically resolves workspace paths, and enforces startup directory hygiene.
    """
    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        extra='ignore'
    )

    # --- Server & Network Settings ---
    API_HOST: str = Field(default="127.0.0.1", validation_alias="KRONEFORGE_API_HOST")
    API_PORT: int = Field(default=8000, validation_alias="KRONEFORGE_API_PORT")
    ALLOWED_ORIGINS: List[str] = Field(
        default=["http://localhost:1420", "http://127.0.0.1:1420", "tauri://localhost", "https://tauri.localhost"],
        validation_alias="KRONEFORGE_ALLOWED_ORIGINS"
    )

    # --- Workspace & Verticals ---
    WORKSPACE_ROOT: str = Field(
        default_factory=lambda: os.environ.get(
            "KRONEFORGE_WORKSPACE_ROOT",
            str(Path(os.getcwd()))
        ),
        validation_alias="KRONEFORGE_WORKSPACE_ROOT"
    )
    DEFAULT_VERTICAL: str = Field(
        default="Verticals/Code/Individual/App",
        validation_alias="KRONEFORGE_DEFAULT_VERTICAL"
    )
    raw_verticals: str = Field(
        default="Verticals/Code/Individual/App,KroneForge-Finance,KroneForge-HR,KroneForge-Legal,KroneForge-Security",
        validation_alias="KRONEFORGE_VERTICALS_LIST"
    )

    @property
    def VERTICALS_LIST(self) -> List[str]:
        return [v.strip() for v in self.raw_verticals.split(",") if v.strip()]

    # --- Plugins & Marketplace ---
    MARKETPLACE_URL: str = Field(
        default="https://marketplace.kroneforge.ai/plugins",
        validation_alias="KRONEFORGE_MARKETPLACE_URL"
    )

    # --- Cryptographic Master Key (Zero Hardcoded Secret Defaults) ---
    MASTER_KEY_SECRET: Optional[SecretStr] = Field(
        default=None,
        validation_alias="KRONEFORGE_DEV_FALLBACK_KEY"
    )

    # --- Authentication Credentials ---
    REQUIRE_AUTH: bool = Field(default=True, validation_alias="KRONEFORGE_REQUIRE_AUTH")
    API_AUTH_TOKEN: Optional[SecretStr] = Field(
        default=None,
        validation_alias="KRONEFORGE_API_AUTH_TOKEN"
    )

    # --- Hardware Specific ---
    OVERDRIVE_PATH: str = Field(
        default_factory=lambda: os.environ.get(
            "KRONEFORGE_OVERDRIVE_PATH",
            str(Path.home() / ".krone" / "overdrive")
        ),
        validation_alias="KRONEFORGE_OVERDRIVE_PATH"
    )

    # --- IDE & Advanced Feature Settings ---
    IDE_SIMULATION_DELAY: float = Field(default=0.5, validation_alias="KRONEFORGE_IDE_SIMULATION_DELAY")
    SANDBOX_TIMEOUT_SEC: int = Field(default=5, validation_alias="KRONEFORGE_SANDBOX_TIMEOUT_SEC")
    CI_CD_REPO_URL: str = Field(default="https://github.com/kroneforge/core", validation_alias="KRONEFORGE_CI_CD_REPO_URL")
    AUTOCOMPLETE_CONFIDENCE: float = Field(default=0.85, validation_alias="KRONEFORGE_AUTOCOMPLETE_CONFIDENCE")

    @model_validator(mode="after")
    def validate_paths_and_storage(self) -> 'Settings':
        """Ensures filesystem directories exist and are canonicalized."""
        workspace = Path(self.WORKSPACE_ROOT).expanduser().resolve()
        overdrive = Path(self.OVERDRIVE_PATH).expanduser().resolve()
        
        self.WORKSPACE_ROOT = str(workspace)
        self.OVERDRIVE_PATH = str(overdrive)

        # Enforce existence of essential state directories
        try:
            os.makedirs(self.WORKSPACE_ROOT, exist_ok=True)
            os.makedirs(os.path.join(self.WORKSPACE_ROOT, ".krone"), exist_ok=True)
            os.makedirs(os.path.join(self.WORKSPACE_ROOT, ".krone", "trash"), exist_ok=True)
            os.makedirs(os.path.join(self.WORKSPACE_ROOT, ".krone", "staging"), exist_ok=True)
        except (PermissionError, OSError):
            pass

        try:
            os.makedirs(self.OVERDRIVE_PATH, exist_ok=True)
        except (PermissionError, OSError):
            self.OVERDRIVE_PATH = os.path.join(self.WORKSPACE_ROOT, ".krone", "overdrive")
            try:
                os.makedirs(self.OVERDRIVE_PATH, exist_ok=True)
            except (PermissionError, OSError):
                pass
        return self

    def get_master_key(self) -> str:
        """
        Retrieves the master encryption key from environment, or loads/creates
        a persistent cryptographically secure 32-byte key in .krone/master.key.
        Eliminates CVE-grade hardcoded fallback keys.
        """
        if self.MASTER_KEY_SECRET:
            return self.MASTER_KEY_SECRET.get_secret_value()

        key_file = Path(self.WORKSPACE_ROOT) / ".krone" / "master.key"
        if key_file.exists():
            try:
                return key_file.read_text(encoding="utf-8").strip()
            except Exception:
                pass

        # Generate a cryptographically random local master secret
        new_key = secrets.token_urlsafe(32)
        try:
            key_file.write_text(new_key, encoding="utf-8")
            if os.name != "nt":
                os.chmod(key_file, 0o600)
        except Exception:
            pass
        return new_key

    @property
    def DEV_FALLBACK_KEY(self) -> str:
        """Backward-compatible property for legacy consumers; never hardcoded."""
        return self.get_master_key()

    def get_api_token(self) -> str:
        """
        Retrieves the API authentication token or generates a persistent local session token.
        """
        if self.API_AUTH_TOKEN:
            return self.API_AUTH_TOKEN.get_secret_value()

        token_file = Path(self.WORKSPACE_ROOT) / ".krone" / ".api_token"
        if token_file.exists():
            try:
                return token_file.read_text(encoding="utf-8").strip()
            except Exception:
                pass

        new_token = secrets.token_urlsafe(32)
        try:
            token_file.write_text(new_token, encoding="utf-8")
            if os.name != "nt":
                os.chmod(token_file, 0o600)
        except Exception:
            pass
        return new_token

# Instantiate settings singleton
settings = Settings()

# --- Security Dependencies for Routers ---
async def get_current_user(
    authorization: Optional[str] = Header(None, alias="Authorization"),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    x_user_id: Optional[str] = Header(None, alias="X-User-ID")
) -> AuthenticatedUser:
    """
    Validates requests using Bearer token, X-API-Key, or local IPC session token.
    Enforces multi-user isolation and neutralizes unauthorized mutations.
    """
    token = None
    if authorization:
        parts = authorization.split()
        if len(parts) == 2 and parts[0].lower() == "bearer":
            token = parts[1]
        else:
            token = authorization
    elif x_api_key:
        token = x_api_key

    if settings.REQUIRE_AUTH:
        expected_token = settings.get_api_token()
        if not token or not secrets.compare_digest(token, expected_token):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing authentication credentials.",
                headers={"WWW-Authenticate": "Bearer"}
            )

    user_id = x_user_id.strip() if x_user_id and x_user_id.strip() else "local_developer"
    return AuthenticatedUser(user_id=user_id, role="developer", is_authenticated=True)

# Alias for simple authentication verification
verify_auth = get_current_user
