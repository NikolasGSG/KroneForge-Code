import os
import sys
import json
import shutil
import asyncio
import importlib
from contextlib import asynccontextmanager
from typing import Dict, Any, List

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Core Configuration & Logging
from config import settings
from utils.logger import log
from middleware.exceptions import setup_exception_handlers
from krone.daemon import CodeSohAegisDaemon

# Router Imports
from routers import hardware, vault, plugins, memory, reasoning, users, ide, rag_router, prompt_router, llm_router, prediction_router, bugbot_router, workflow_router, mcp_router

# Global daemon instance for background orchestration
daemon = CodeSohAegisDaemon()

# Lockfile management for IPC Discovery
LOCKFILE_PATH = os.path.join(settings.WORKSPACE_ROOT, ".krone_ipc.lock")

def _write_ipc_lockfile(port: int) -> None:
    """Writes the IPC discovery lockfile with port, PID, and auth credentials."""
    try:
        os.makedirs(settings.WORKSPACE_ROOT, exist_ok=True)
        lock_data = {
            "port": port,
            "pid": os.getpid(),
            "token": settings.get_api_token(),
            "host": settings.API_HOST,
            "version": "1.0.0"
        }
        with open(LOCKFILE_PATH, "w", encoding="utf-8") as f:
            json.dump(lock_data, f, indent=2)
        log.info(f"IPC discovery lockfile established at: {LOCKFILE_PATH}")
    except Exception as e:
        log.error(f"Failed to write IPC discovery lockfile: {e}", exc_info=True)

def _remove_ipc_lockfile() -> None:
    """Removes the IPC discovery lockfile during graceful shutdown."""
    try:
        if os.path.exists(LOCKFILE_PATH):
            os.remove(LOCKFILE_PATH)
            log.info(f"IPC discovery lockfile cleanly removed: {LOCKFILE_PATH}")
    except Exception as e:
        log.warning(f"Could not cleanly remove IPC lockfile on shutdown: {e}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI Lifespan Context Manager.
    Replaces deprecated @app.on_event startup and shutdown handlers.
    Manages daemon lifecycle, IPC lockfiles, and workspace hygiene.
    """
    log.info("Starting KroneForge Enterprise Engine...")
    _write_ipc_lockfile(settings.API_PORT)
    await daemon.start()
    
    yield
    
    log.info("Initiating KroneForge shutdown sequence...")
    await daemon.stop()
    _remove_ipc_lockfile()
    
    # Decoupled trash cleanup targeting neutral workspace root
    try:
        trash_dir = os.path.join(settings.WORKSPACE_ROOT, ".krone", "trash")
        if os.path.exists(trash_dir):
            await asyncio.to_thread(shutil.rmtree, trash_dir)
            log.info(f"Auto-cleaned workspace trash directory: {trash_dir}")
    except Exception as e:
        log.error(f"Failed to auto-clean workspace trash directory: {e}", exc_info=True)

# Initialize FastAPI Application with Lifespan
app = FastAPI(
    title="KroneForge Enterprise UI",
    version="1.0.0",
    description="AAA-level AI orchestration engine for KroneForge Suite.",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    lifespan=lifespan,
)

# Enterprise Security: Dynamic CORS Origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Setup Global RFC 7807 Exception Handlers
setup_exception_handlers(app)

# Include Core Routers
app.include_router(hardware.router)
app.include_router(vault.router)
app.include_router(plugins.router)
app.include_router(memory.router)
app.include_router(reasoning.router)
app.include_router(users.router)
app.include_router(ide.router)
app.include_router(rag_router.router)
app.include_router(prompt_router.router)
app.include_router(llm_router.router)
app.include_router(prediction_router.router)
app.include_router(bugbot_router.router)
app.include_router(workflow_router.router)
app.include_router(mcp_router.router)

# Dynamic Plugin Router Loader with Package Resolution
plugins_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'krone', 'plugins')
if os.path.exists(plugins_dir):
    for entry in os.listdir(plugins_dir):
        plugin_path = os.path.join(plugins_dir, entry)
        if os.path.isdir(plugin_path) and not entry.startswith("__"):
            router_path = os.path.join(plugin_path, "router.py")
            if os.path.exists(router_path):
                try:
                    # Resolve properly as krone.plugins.<entry>.router with fallback
                    try:
                        module_name = f"krone.plugins.{entry}.router"
                        plugin_module = importlib.import_module(module_name)
                    except ModuleNotFoundError:
                        module_name = f"plugins.{entry}.router"
                        plugin_module = importlib.import_module(module_name)
                    
                    if hasattr(plugin_module, "router"):
                        app.include_router(plugin_module.router)
                        log.info(f"Dynamically loaded domain plugin router: {entry}")
                    else:
                        log.warning(f"Plugin '{entry}' router.py does not export an APIRouter instance.")
                except Exception as e:
                    log.error(f"Failed to dynamically load domain plugin '{entry}': {e}", exc_info=True)

@app.get("/api/health", tags=["system"])
def health_check():
    """Returns engine health and version telemetry."""
    return {
        "status": "online",
        "engine": "KroneForge Enterprise Council",
        "version": app.version,
        "pid": os.getpid()
    }

@app.get("/api/capabilities", tags=["system"])
def get_capabilities():
    """Enterprise dynamic capability discovery."""
    return {
        "capabilities": [
            {"id": "regression_shield", "name": "Regression Shield", "type": "specialist", "status": "available"},
            {"id": "ghost_debugger", "name": "Ghost Debugger", "type": "specialist", "status": "available"},
            {"id": "omni_search", "name": "Universal Semantic Search", "type": "feature", "status": "available"},
            {"id": "adversarial_council", "name": "Adversarial Swarm Council", "type": "orchestrator", "status": "available"}
        ],
        "event_bus": {"schema": "Universal Event Bus v1", "types": ["insight", "progress", "verification"]}
    }

if __name__ == "__main__":
    uvicorn.run("main:app", host=settings.API_HOST, port=settings.API_PORT, reload=False)
