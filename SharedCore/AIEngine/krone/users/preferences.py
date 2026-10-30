"""
User Preferences & AI Twin Persona Engine for KroneForge.
Persists custom prompts, Soh-Aegis tuning parameters, and engineering directives
to an isolated SQLite database anchored within .krone/data/preferences.db.
"""

import asyncio
import json
import logging
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Optional

from config import settings

logger = logging.getLogger(__name__)

USER_ID_REGEX = re.compile(r"^[a-zA-Z0-9_\-\.]{1,128}$")


def _sanitize_user_id(user_id: str) -> str:
    cleaned = (user_id or "").strip()
    if not cleaned or not USER_ID_REGEX.match(cleaned):
        raise ValueError(f"Invalid user_id format: {cleaned!r}. Must match regex {USER_ID_REGEX.pattern}")
    return cleaned


class UserPreferences:
    """
    User Preference & Persona Sync / AI Twin Persona Engine.
    Saves custom prompts, 'Soh-Aegis' tuning parameters (temperature, top-p),
    and preferred coding styles to a persistent sqlite3 database.
    """

    def __init__(self, db_path: Optional[str] = None):
        if db_path:
            self.db_path = Path(db_path).resolve()
        else:
            self.db_path = (Path(settings.WORKSPACE_ROOT) / ".krone" / "data" / "preferences.db").resolve()

        self._lock = asyncio.Lock()

        # Default Personas
        self._personas: Dict[str, Dict[str, Any]] = {
            "creative_architect": {
                "system_prompt": "You are Soh-Aegis: Creative Architect. Focus on brainstorming, grand designs, and innovative patterns.",
                "temperature": 0.9,
                "top_p": 0.95,
            },
            "ruthless_auditor": {
                "system_prompt": "You are Soh-Aegis: Ruthless Auditor. Focus on security flaws, memory leaks, and strict compliance.",
                "temperature": 0.1,
                "top_p": 0.5,
            },
        }

        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_db(self) -> None:
        try:
            with self._get_connection() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS user_prefs (
                        user_id TEXT PRIMARY KEY,
                        prefs_json TEXT NOT NULL
                    )
                    """
                )
                conn.commit()
            logger.info("Preferences DB initialized at %s", self.db_path)
        except Exception as e:
            logger.critical("Failed to initialize preferences DB at %s: %s", self.db_path, e, exc_info=True)

    def _sync_set_preference(self, user_id: str, prefs: Dict[str, Any]) -> None:
        valid_user_id = _sanitize_user_id(user_id)
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT prefs_json FROM user_prefs WHERE user_id = ?", (valid_user_id,))
            row = cursor.fetchone()

            current_prefs: Dict[str, Any] = {}
            if row and row[0]:
                try:
                    current_prefs = json.loads(row[0])
                except json.JSONDecodeError:
                    current_prefs = {}

            current_prefs.update(prefs)

            cursor.execute(
                """
                INSERT OR REPLACE INTO user_prefs (user_id, prefs_json)
                VALUES (?, ?)
                """,
                (valid_user_id, json.dumps(current_prefs)),
            )
            conn.commit()
            logger.info("Updated preferences for user: %s", valid_user_id)

    async def set_preference(self, user_id: str, prefs: Dict[str, Any]) -> None:
        if not user_id:
            logger.warning("Attempted to set preference with empty user_id")
            return

        async with self._lock:
            try:
                await asyncio.to_thread(self._sync_set_preference, user_id, prefs)
            except Exception as e:
                logger.error("Failed to set preference for %s: %s", user_id, e, exc_info=True)

    def _sync_get_preference(self, user_id: str) -> Dict[str, Any]:
        valid_user_id = _sanitize_user_id(user_id)
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT prefs_json FROM user_prefs WHERE user_id = ?", (valid_user_id,))
            row = cursor.fetchone()
            if row and row[0]:
                try:
                    return json.loads(row[0])
                except json.JSONDecodeError:
                    logger.warning("Corrupted preferences JSON for user %s, returning empty dict", valid_user_id)
                    return {}
            return {}

    async def get_preference(self, user_id: str) -> Dict[str, Any]:
        if not user_id:
            return {}
        async with self._lock:
            try:
                return await asyncio.to_thread(self._sync_get_preference, user_id)
            except Exception as e:
                logger.error("Failed to get preference for %s: %s", user_id, e, exc_info=True)
                return {}

    def add_engineering_directive(self, user_id: str, directive: str) -> None:
        """Synchronously adds a global engineering rule based on Critic feedback."""
        if not directive or not directive.strip():
            return
        try:
            valid_user_id = _sanitize_user_id(user_id)
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT prefs_json FROM user_prefs WHERE user_id = ?", (valid_user_id,))
                row = cursor.fetchone()

                prefs: Dict[str, Any] = {}
                if row and row[0]:
                    try:
                        prefs = json.loads(row[0])
                    except json.JSONDecodeError:
                        prefs = {}

                directives: List[str] = prefs.get("engineering_directives", [])
                clean_dir = directive.strip()
                if clean_dir not in directives:
                    directives.append(clean_dir)
                prefs["engineering_directives"] = directives

                cursor.execute(
                    """
                    INSERT OR REPLACE INTO user_prefs (user_id, prefs_json)
                    VALUES (?, ?)
                    """,
                    (valid_user_id, json.dumps(prefs)),
                )
                conn.commit()
                logger.info("Added engineering directive for user %s: %s", valid_user_id, clean_dir)
        except Exception as e:
            logger.error("Failed to add engineering directive: %s", e, exc_info=True)

    def get_engineering_directives(self, user_id: str = "default") -> List[str]:
        try:
            valid_user_id = _sanitize_user_id(user_id)
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT prefs_json FROM user_prefs WHERE user_id = ?", (valid_user_id,))
                row = cursor.fetchone()
                if row and row[0]:
                    try:
                        prefs = json.loads(row[0])
                        return prefs.get("engineering_directives", [])
                    except json.JSONDecodeError:
                        return []
        except Exception as e:
            logger.error("Failed to retrieve engineering directives for user %s: %s", user_id, e)
        return []

    async def get_persona_config(self, persona_name: str) -> Dict[str, Any]:
        async with self._lock:
            if persona_name not in self._personas:
                logger.warning("Persona '%s' not found. Defaulting to 'creative_architect'.", persona_name)
                return dict(self._personas["creative_architect"])
            return dict(self._personas[persona_name])


prefs_instance = UserPreferences()
