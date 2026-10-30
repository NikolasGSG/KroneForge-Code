"""
Filesystem Tools & Sandboxed Storage Interface for KroneForge.
Provides directory traversal-confined file operations with file size limits,
atomic directory creation, and non-destructive trash archiving.
"""

import logging
import os
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

MAX_READ_BYTES = 10 * 1024 * 1024  # 10 MB maximum file read limit


class FileSystemTools:
    """
    Sandboxed filesystem manipulation interface for autonomous coding agents.
    Enforces strict path confinement within the workspace and bounds memory consumption.
    """

    def __init__(self, target_directory: Optional[str] = None):
        self.target_directory: Optional[Path] = (
            Path(target_directory).resolve() if target_directory else None
        )

    def _resolve_and_check(self, path: str) -> Path:
        """
        Resolves path to canonical form and validates strict confinement within target directory.
        Remediates path prefix traversal vulnerabilities.
        """
        if not self.target_directory:
            raise ValueError(
                "No target directory specified. Filesystem access is restricted until a workspace is set."
            )

        clean = (path or ".").strip()
        target = (self.target_directory / clean).resolve()

        try:
            target.relative_to(self.target_directory)
        except ValueError:
            raise PermissionError(
                f"Security Sandbox Violation: Path '{path}' escapes configured workspace '{self.target_directory}'"
            )

        return target

    def list_directory(self, path: str = ".") -> str:
        """Returns formatted contents of the specified relative directory."""
        try:
            target = self._resolve_and_check(path)
            if not target.exists():
                return f"Error: Directory '{path}' does not exist."
            if not target.is_dir():
                return f"Error: '{path}' is not a directory."

            items = sorted(os.listdir(target))
            result: List[str] = []
            for item in items:
                item_path = target / item
                if item_path.is_dir():
                    result.append(f"[DIR]  {item}")
                else:
                    size_kb = item_path.stat().st_size / 1024
                    result.append(f"[FILE] {item} ({size_kb:.1f} KB)")
            return "\n".join(result) if result else "(Empty Directory)"
        except Exception as e:
            return f"Error listing directory: {e}"

    def read_file(self, path: str) -> str:
        """Reads file content up to MAX_READ_BYTES with encoding safety."""
        try:
            target = self._resolve_and_check(path)
            if not target.exists():
                return f"Error: File '{path}' does not exist."
            if not target.is_file():
                return f"Error: '{path}' is not a regular file."

            file_size = target.stat().st_size
            if file_size > MAX_READ_BYTES:
                return (
                    f"Error: File '{path}' ({file_size / (1024*1024):.2f} MB) exceeds maximum read limit of "
                    f"{MAX_READ_BYTES / (1024*1024):.1f} MB. Read in chunks or inspect headers."
                )

            with open(target, "r", encoding="utf-8", errors="replace") as f:
                return f.read()
        except UnicodeDecodeError:
            return f"Error: Cannot read binary file '{path}'."
        except Exception as e:
            return f"Error reading file: {e}"

    def write_file(self, path: str, content: str) -> str:
        """Writes content to file, atomically creating parent directories if necessary."""
        try:
            target = self._resolve_and_check(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "w", encoding="utf-8") as f:
                f.write(content)
            logger.info("Successfully wrote %d bytes to %s", len(content), target)
            return f"Successfully wrote to '{path}'."
        except Exception as e:
            return f"Error writing file: {e}"

    def delete_file(self, path: str) -> str:
        """Moves a file or directory into .krone/trash for non-destructive recovery."""
        try:
            target = self._resolve_and_check(path)
            if not target.exists():
                return f"Error: '{path}' does not exist."

            trash_dir = (self.target_directory / ".krone" / "trash").resolve()
            trash_dir.mkdir(parents=True, exist_ok=True)

            timestamp = int(time.time() * 1000)
            trash_target = trash_dir / f"{target.name}_{timestamp}"

            shutil.move(str(target), str(trash_target))
            logger.info("Moved %s to trash archive %s", target, trash_target)
            return f"Successfully moved '{path}' to .krone/trash."
        except Exception as e:
            return f"Error moving to trash: {e}"

    def execute_tool(self, name: str, args: Dict[str, Any]) -> str:
        """Dispatches tool execution by name."""
        if name == "list_directory":
            return self.list_directory(args.get("path", "."))
        elif name == "read_file":
            return self.read_file(args.get("path", ""))
        elif name == "write_file":
            return self.write_file(args.get("path", ""), args.get("content", ""))
        elif name == "delete_file":
            return self.delete_file(args.get("path", ""))
        else:
            return f"Error: Unknown tool '{name}'"
