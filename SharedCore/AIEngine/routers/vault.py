import logging
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, status, Query
from pydantic import BaseModel, Field

from config import settings, verify_auth, AuthenticatedUser

logger = logging.getLogger("VaultRouter")

def get_vault():
    """Lazy dependency injection for SecureVault singleton."""
    try:
        from krone.security.vault import SecureVault
        return SecureVault.get_instance()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Secure vault storage engine unavailable: {e}"
        )

router = APIRouter(prefix="/api/vault", tags=["vault"])

class VaultSetPayload(BaseModel):
    key: str = Field(min_length=1, max_length=128, pattern=r'^[a-zA-Z0-9_\-\.]+$')
    value: str = Field(min_length=1)
    vertical: str = Field(default="general", min_length=1, max_length=64, pattern=r'^[a-zA-Z0-9_\-\.]+$')

@router.get("/has/{key}")
def has_vault_secret(
    key: str,
    vertical: str = Query(default="general", pattern=r'^[a-zA-Z0-9_\-\.]+$'),
    vault = Depends(get_vault),
    current_user: AuthenticatedUser = Depends(verify_auth)
):
    """
    Checks secret existence with authenticated access and audit logging.
    Prevents unauthenticated key enumeration.
    """
    secret = vault.get_secret(key, vertical)
    exists = bool(secret)
    logger.info(f"AUDIT: User '{current_user.user_id}' checked secret existence for '{vertical}:{key}' -> {exists}")
    return {"key": key, "vertical": vertical, "exists": exists}

@router.get("/{key}")
def get_vault_secret(
    key: str,
    vertical: str = Query(default="general", pattern=r'^[a-zA-Z0-9_\-\.]+$'),
    vault = Depends(get_vault),
    current_user: AuthenticatedUser = Depends(verify_auth)
):
    """
    Retrieves and decrypts a secret respecting vertical boundaries.
    Requires verified authentication and generates audit telemetry.
    """
    secret = vault.get_secret(key, vertical)
    if secret is None:
        logger.warning(f"AUDIT: User '{current_user.user_id}' requested missing secret '{vertical}:{key}'")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Secret '{key}' not found in vertical '{vertical}'."
        )
    logger.info(f"AUDIT: User '{current_user.user_id}' retrieved secret '{vertical}:{key}'")
    return {"key": key, "vertical": vertical, "value": secret}

@router.post("/set")
def set_vault_secret(
    payload: VaultSetPayload,
    vault = Depends(get_vault),
    current_user: AuthenticatedUser = Depends(verify_auth)
):
    """
    Encrypts and persists a secret within the designated vertical boundary.
    Enforces authentication and records audit trail.
    """
    success = vault.store_secret(payload.key, payload.value, payload.vertical)
    if not success:
        logger.error(f"AUDIT: Failed to store secret for '{payload.vertical}:{payload.key}' by user '{current_user.user_id}'")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to persist encrypted secret into secure vault."
        )
    logger.info(f"AUDIT: User '{current_user.user_id}' stored secret '{payload.vertical}:{payload.key}'")
    return {"success": True, "vertical": payload.vertical, "key": payload.key}

@router.delete("/{key}")
def delete_vault_secret(
    key: str,
    vertical: str = Query(default="general", pattern=r'^[a-zA-Z0-9_\-\.]+$'),
    vault = Depends(get_vault),
    current_user: AuthenticatedUser = Depends(verify_auth)
):
    """
    Revokes and permanently removes a secret from the vault.
    Requires verified authentication and generates audit telemetry.
    """
    success = vault.delete_secret(key, vertical)
    if not success:
        logger.warning(f"AUDIT: User '{current_user.user_id}' attempted to delete non-existent secret '{vertical}:{key}'")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Secret '{key}' not found in vertical '{vertical}' or could not be removed."
        )
    logger.info(f"AUDIT: User '{current_user.user_id}' deleted secret '{vertical}:{key}'")
    return {"success": True, "vertical": vertical, "key": key}
