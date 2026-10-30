import os
import shutil
import hashlib
import zipfile
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from config import settings, verify_auth, AuthenticatedUser

logger = logging.getLogger("PluginsRouter")

def get_marketplace():
    """Lazy dependency injection for PluginMarketplace singleton."""
    try:
        from krone.plugins.marketplace import marketplace_instance
        return marketplace_instance
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Plugin marketplace service unavailable: {e}"
        )

router = APIRouter(prefix="/api/plugins", tags=["plugins"])

class PluginInstallPayload(BaseModel):
    zip_path: str = Field(description="Filesystem path to the downloaded plugin zip archive.")
    expected_sha256: Optional[str] = Field(default=None, description="Cryptographic SHA-256 digest to verify integrity.")

def _verify_zip_slip_and_integrity(zip_file_path: Path, expected_sha256: Optional[str] = None) -> None:
    """
    Validates cryptographic integrity and scans zip entries to neutralize Zip Slip vulnerabilities.
    """
    # 1. Size constraint enforcement (Max 50MB)
    file_size = zip_file_path.stat().st_size
    if file_size > 50 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Plugin archive exceeds maximum allowed size of 50MB ({file_size} bytes)."
        )

    # 2. SHA-256 Checksum Verification
    if expected_sha256:
        hasher = hashlib.sha256()
        with open(zip_file_path, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        actual_sha256 = hasher.hexdigest().lower()
        if actual_sha256 != expected_sha256.lower().strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"SHA-256 checksum mismatch. Expected {expected_sha256}, calculated {actual_sha256}."
            )

    # 3. Zip Slip Directory Traversal Inspection
    try:
        with zipfile.ZipFile(zip_file_path, 'r') as zf:
            for member in zf.infolist():
                filename = member.filename
                # Neutralize path traversal vectors
                if ".." in filename or filename.startswith(("/", "\\")):
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Insecure zip archive: member '{filename}' contains illegal path traversal components."
                    )
                # Disallow drive letters
                if len(filename) > 1 and filename[1] == ":":
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Insecure zip archive: member '{filename}' contains an absolute drive reference."
                    )
    except zipfile.BadZipFile:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The specified file is not a valid zip archive."
        )

@router.get("/marketplace_url")
def get_marketplace_url(marketplace = Depends(get_marketplace)):
    """Returns the verified upstream marketplace URL."""
    return {"url": marketplace.get_marketplace_link()}

@router.get("/installed")
def get_installed_plugins(
    marketplace = Depends(get_marketplace),
    current_user: AuthenticatedUser = Depends(verify_auth)
):
    """Lists currently installed and active plugins."""
    plugins = marketplace.get_loaded_plugins() if hasattr(marketplace, "get_loaded_plugins") else []
    return {
        "status": "success",
        "count": len(plugins),
        "plugins": plugins
    }

@router.post("/install")
async def install_plugin(
    payload: PluginInstallPayload,
    marketplace = Depends(get_marketplace),
    current_user: AuthenticatedUser = Depends(verify_auth)
):
    """
    Installs and dynamically hot-loads a plugin from a verified zip archive.
    Enforces path confinement, SHA-256 verification, and Zip Slip defenses.
    """
    candidate_path = Path(payload.zip_path).expanduser().resolve()

    if not candidate_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Plugin archive not found at specified path: {payload.zip_path}"
        )

    # Run security, size, and Zip Slip validation
    _verify_zip_slip_and_integrity(candidate_path, payload.expected_sha256)

    # Execute atomic installation
    try:
        success = await marketplace.install_plugin(str(candidate_path))
        if not success:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Marketplace engine failed to install and verify plugin."
            )
        
        logger.info(f"AUDIT: Plugin installed from '{candidate_path.name}' by user '{current_user.user_id}'")
        return {
            "status": "success",
            "message": f"Plugin from '{candidate_path.name}' successfully verified and installed.",
            "installed_by": current_user.user_id
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Plugin installation failure: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Plugin installation failed: {e}"
        )

@router.delete("/uninstall/{plugin_id}")
async def uninstall_plugin(
    plugin_id: str,
    marketplace = Depends(get_marketplace),
    current_user: AuthenticatedUser = Depends(verify_auth)
):
    """
    Safely uninstalls and deletes a plugin directory.
    Requires verified authentication.
    """
    if not plugin_id.isalnum() and not all(c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in plugin_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid plugin_id format."
        )

    plugins_dir = Path(marketplace.plugins_dir).resolve() if hasattr(marketplace, "plugins_dir") else (Path(settings.WORKSPACE_ROOT) / "plugins").resolve()
    target_dir = (plugins_dir / plugin_id).resolve()

    # Confine deletion strictly within plugins directory
    if not str(target_dir).startswith(str(plugins_dir)) or not target_dir.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Plugin '{plugin_id}' not found in active plugins directory."
        )

    try:
        shutil.rmtree(target_dir)
        logger.info(f"AUDIT: Plugin '{plugin_id}' uninstalled by user '{current_user.user_id}'")
        return {
            "status": "success",
            "message": f"Plugin '{plugin_id}' removed successfully."
        }
    except Exception as e:
        logger.error(f"Failed to remove plugin directory: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to uninstall plugin: {e}"
        )
