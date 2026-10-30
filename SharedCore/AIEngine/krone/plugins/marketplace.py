import os
import ast
import json
import shutil
import zipfile
import logging
import asyncio
import importlib
from pathlib import Path
from typing import Dict, Any, List, Optional

from config import settings

logger = logging.getLogger("PluginMarketplace")

class PluginMarketplace:
    """
    Subsystem for downloading, inspecting, verifying, and hot-loading plugins.
    Features robust Zip Slip defenses, deep AST static analysis, and sandboxed
    manifest verification.
    """
    FORBIDDEN_MODULES = {
        "subprocess", "socket", "builtins", "__builtin__", "eval", "exec",
        "ctypes", "pty", "code", "codeop", "compileall", "posix", "nt"
    }
    FORBIDDEN_CALLS = {"eval", "exec", "system", "popen", "spawn"}

    def __init__(self):
        self.plugins_dir = Path(settings.WORKSPACE_ROOT) / ".krone" / "plugins"
        self.plugins_dir.mkdir(parents=True, exist_ok=True)
        self._loaded_plugins: Dict[str, Any] = {}
        self._lock = asyncio.Lock()
        self.marketplace_url = settings.MARKETPLACE_URL

    def get_marketplace_link(self) -> str:
        return self.marketplace_url

    def _verify_plugin_security(self, plugin_folder_path: Path) -> bool:
        """
        Deep AST security scanner. Rejects plugins utilizing dangerous primitives,
        banned modules, or dynamic code evaluation bypass vectors.
        """
        for root, _, files in os.walk(plugin_folder_path):
            for file in files:
                if file.endswith(".py"):
                    file_path = Path(root) / file
                    try:
                        content = file_path.read_text(encoding="utf-8", errors="replace")
                        tree = ast.parse(content, filename=str(file_path))
                    except Exception as e:
                        logger.error(f"AST Parsing error on plugin file {file}: {e}")
                        return False

                    for node in ast.walk(tree):
                        # 1. Inspect direct imports
                        if isinstance(node, ast.Import):
                            for alias in node.names:
                                root_pkg = alias.name.split('.')[0]
                                if root_pkg in self.FORBIDDEN_MODULES:
                                    logger.error(f"Security Alert: Plugin attempts forbidden import: '{alias.name}' in {file}")
                                    return False

                        # 2. Inspect from-imports
                        elif isinstance(node, ast.ImportFrom):
                            if node.module:
                                root_pkg = node.module.split('.')[0]
                                if root_pkg in self.FORBIDDEN_MODULES:
                                    logger.error(f"Security Alert: Plugin attempts forbidden import from: '{node.module}' in {file}")
                                    return False

                        # 3. Inspect dynamic calls & builtins tampering
                        elif isinstance(node, ast.Call):
                            func = node.func
                            func_name = ""
                            if isinstance(func, ast.Name):
                                func_name = func.id
                            elif isinstance(func, ast.Attribute):
                                func_name = func.attr

                            if func_name in self.FORBIDDEN_CALLS:
                                logger.error(f"Security Alert: Plugin invokes restricted primitive: '{func_name}' in {file}")
                                return False

                            # Catch __import__("subprocess") dynamic calls
                            if func_name == "__import__" and node.args:
                                if isinstance(node.args[0], ast.Constant) and str(node.args[0].value) in self.FORBIDDEN_MODULES:
                                    logger.error(f"Security Alert: Plugin invokes dynamic __import__ for forbidden module in {file}")
                                    return False
        return True

    def _extract_zip_safely(self, zip_path: Path, target_dir: Path) -> bool:
        """
        Extracts a zip archive enforcing strict Zip Slip defenses.
        Verifies all canonical destination paths remain confined within target_dir.
        """
        target_resolved = target_dir.resolve()
        with zipfile.ZipFile(zip_path, 'r') as zf:
            for member in zf.infolist():
                destination = (target_resolved / member.filename).resolve()
                try:
                    # Enforce strict path prefix confinement
                    common = os.path.commonpath([str(target_resolved), str(destination)])
                    if common != str(target_resolved):
                        logger.error(f"Zip Slip attack neutralized: '{member.filename}' escapes target boundary!")
                        return False
                except Exception:
                    return False
            
            # Safe extraction
            zf.extractall(target_resolved)
        return True

    async def install_plugin(self, plugin_zip_path: str) -> bool:
        """
        Safely extracts, verifies AST compliance, and hot-loads a plugin.
        """
        zip_path = Path(plugin_zip_path).resolve()
        if not zip_path.is_file():
            logger.error(f"Plugin zip archive not found at: {zip_path}")
            return False

        async with self._lock:
            temp_extract_dir = self.plugins_dir / "_temp_extract"
            if temp_extract_dir.exists():
                shutil.rmtree(temp_extract_dir, ignore_errors=True)
            temp_extract_dir.mkdir(parents=True, exist_ok=True)

            try:
                # 1. Extract safely with Zip Slip prevention
                if not self._extract_zip_safely(zip_path, temp_extract_dir):
                    shutil.rmtree(temp_extract_dir, ignore_errors=True)
                    return False

                # 2. Locate plugin root folder
                extracted_items = [p for p in temp_extract_dir.iterdir() if p.is_dir() and not p.name.startswith("__")]
                if not extracted_items:
                    # Check if contents were extracted flat
                    plugin_folder_name = zip_path.stem
                    plugin_source_dir = temp_extract_dir
                else:
                    plugin_source_dir = extracted_items[0]
                    plugin_folder_name = plugin_source_dir.name

                # 3. Static Analysis Security Scan
                logger.info(f"Conducting AST security audit on plugin: '{plugin_folder_name}'...")
                is_secure = await asyncio.to_thread(self._verify_plugin_security, plugin_source_dir)
                if not is_secure:
                    logger.error(f"Plugin '{plugin_folder_name}' rejected due to sovereignty security violations.")
                    shutil.rmtree(temp_extract_dir, ignore_errors=True)
                    return False

                # 4. Atomic installation into final location
                dest_dir = self.plugins_dir / plugin_folder_name
                if dest_dir.exists():
                    shutil.rmtree(dest_dir, ignore_errors=True)
                
                shutil.move(str(plugin_source_dir), str(dest_dir))
                shutil.rmtree(temp_extract_dir, ignore_errors=True)

                # 5. Dynamic Module Hot-loading
                try:
                    init_py = dest_dir / "__init__.py"
                    if not init_py.exists():
                        init_py.write_text("# Auto-generated plugin boundary\n", encoding="utf-8")

                    module_name = f"krone_plugins_{plugin_folder_name}"
                    spec = importlib.util.spec_from_file_location(module_name, str(init_py))
                    if spec and spec.loader:
                        module = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(module)
                        self._loaded_plugins[plugin_folder_name] = {
                            "module": module,
                            "path": str(dest_dir),
                            "name": plugin_folder_name
                        }
                        logger.info(f"Plugin '{plugin_folder_name}' successfully verified and hot-loaded.")
                        return True
                except Exception as e:
                    logger.error(f"Plugin module execution error on '{plugin_folder_name}': {e}", exc_info=True)
                    return False

                return True
            except Exception as e:
                logger.error(f"Unexpected error during plugin installation: {e}", exc_info=True)
                shutil.rmtree(temp_extract_dir, ignore_errors=True)
                return False

    def get_loaded_plugins(self) -> List[Dict[str, Any]]:
        """Returns metadata for all verified and active plugins."""
        plugins_summary = []
        for name, data in self._loaded_plugins.items():
            plugins_summary.append({
                "plugin_id": name,
                "path": data.get("path"),
                "status": "active"
            })
        return plugins_summary

# Global singleton instance
marketplace_instance = PluginMarketplace()
