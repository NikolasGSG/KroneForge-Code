import re
import logging
from typing import Dict, Any
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from config import settings, get_current_user, AuthenticatedUser

logger = logging.getLogger("UsersRouter")

def get_preferences_service():
    """Lazy dependency injection for Preferences singleton."""
    try:
        from krone.users.preferences import prefs_instance
        return prefs_instance
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"User preferences subsystem unavailable: {e}"
        )

router = APIRouter(prefix="/api/users", tags=["users"])

class PreferencesPayload(BaseModel):
    user_id: str = Field(min_length=1, max_length=64, pattern=r'^[a-zA-Z0-9_\-\.]+$')
    preferences: Dict[str, Any] = Field(description="Dictionary of user preferences and theme settings.")

@router.get("/preferences/{user_id}")
async def get_preferences(
    user_id: str,
    prefs = Depends(get_preferences_service),
    current_user: AuthenticatedUser = Depends(get_current_user)
):
    """
    Retrieves user preferences. Enforces identity verification to eliminate IDOR.
    Users may only read their own preferences unless possessing administrator privileges.
    """
    if not re.match(r'^[a-zA-Z0-9_\-\.]+$', user_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid user_id format."
        )

    # Enforce IDOR protection
    if current_user.user_id != user_id and current_user.role != "admin":
        logger.warning(f"IDOR Violation attempt: user '{current_user.user_id}' requested preferences for '{user_id}'")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: You cannot access preferences belonging to another identity."
        )

    try:
        user_prefs = await prefs.get_preference(user_id)
        return {"status": "success", "user_id": user_id, "preferences": user_prefs or {}}
    except Exception as e:
        logger.error(f"Failed to fetch preferences for '{user_id}': {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve user preferences."
        )

@router.post("/preferences")
async def set_preferences(
    payload: PreferencesPayload,
    prefs = Depends(get_preferences_service),
    current_user: AuthenticatedUser = Depends(get_current_user)
):
    """
    Persists user preferences. Enforces IDOR protection preventing arbitrary preference overwriting.
    """
    if current_user.user_id != payload.user_id and current_user.role != "admin":
        logger.warning(f"IDOR Violation attempt: user '{current_user.user_id}' attempted to overwrite preferences for '{payload.user_id}'")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: You cannot mutate preferences belonging to another identity."
        )

    try:
        await prefs.set_preference(payload.user_id, payload.preferences)
        logger.info(f"AUDIT: Updated preferences for user '{payload.user_id}'")
        return {"status": "success", "user_id": payload.user_id}
    except Exception as e:
        logger.error(f"Failed to set preferences for '{payload.user_id}': {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to persist user preferences."
        )

@router.get("/persona/{persona_name}")
async def get_persona(
    persona_name: str,
    prefs = Depends(get_preferences_service),
    current_user: AuthenticatedUser = Depends(get_current_user)
):
    """
    Retrieves system persona configuration for cognitive switching.
    Validates input parameters and sanitizes errors.
    """
    if not re.match(r'^[a-zA-Z0-9_\-\.]+$', persona_name):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid persona_name format."
        )

    try:
        persona = await prefs.get_persona_config(persona_name)
        if not persona:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Persona '{persona_name}' not found."
            )
        return {"status": "success", "persona_name": persona_name, "persona": persona}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to load persona '{persona_name}': {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve persona configuration for '{persona_name}'."
        )
