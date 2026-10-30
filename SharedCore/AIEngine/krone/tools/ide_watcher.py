import os
import time
from typing import Callable

try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler
    WATCHDOG_AVAILABLE = True
except ImportError:
    WATCHDOG_AVAILABLE = False
    print("WARNING: watchdog not installed. Ghost IDE will fallback to naive polling.")

class _GhostEventHandler(FileSystemEventHandler):
    def __init__(self, watcher):
        self.watcher = watcher

    def on_modified(self, event):
        if event.is_directory:
            return
        if event.src_path.endswith(('.py', '.js', '.ts', '.rs')):
            self.watcher._process_file(event.src_path)

class GhostIDEWatcher:
    """
    Background daemon that monitors the user's workspace for file saves and 
    tailing compiler error logs. Proactively triggers the Council Healer to 
    provide solutions before the user asks.
    """
    def __init__(self, workspace_path: str, broadcast_callback: Callable):
        self.workspace_path = workspace_path
        self.broadcast = broadcast_callback
        self.is_enabled = False
        self._observer = None
        
    def enable(self):
        if not self.is_enabled:
            self.is_enabled = True
            
            if WATCHDOG_AVAILABLE:
                self._observer = Observer()
                event_handler = _GhostEventHandler(self)
                self._observer.schedule(event_handler, self.workspace_path, recursive=True)
                self._observer.start()
                print("[Ghost IDE] OS-Native Shadowing enabled (Watchdog). Monitoring workspace...")
            else:
                import threading
                self._file_mtimes = {}
                for root, _, files in os.walk(self.workspace_path):
                    for f in files:
                        if f.endswith(('.py', '.js', '.ts', '.rs')):
                            path = os.path.join(root, f)
                            try: self._file_mtimes[path] = os.stat(path).st_mtime
                            except Exception: pass
                self._thread = threading.Thread(target=self._fallback_watch_loop, daemon=True)
                self._thread.start()
                print("[Ghost IDE] Naive Polling enabled. Install 'watchdog' for zero-CPU interrupts.")

    def disable(self):
        self.is_enabled = False
        if WATCHDOG_AVAILABLE and self._observer:
            self._observer.stop()
            self._observer.join()
        print("[Ghost IDE] Shadowing disabled.")

    def _fallback_watch_loop(self):
        while self.is_enabled:
            time.sleep(5)
            for root, _, files in os.walk(self.workspace_path):
                for f in files:
                    if f.endswith(('.py', '.js', '.ts', '.rs')):
                        path = os.path.join(root, f)
                        try:
                            mtime = os.stat(path).st_mtime
                            if path in self._file_mtimes and mtime > self._file_mtimes[path]:
                                self._process_file(path)
                            self._file_mtimes[path] = mtime
                        except Exception:
                            pass

    def _process_file(self, file_path: str):
        from krone.council.firecracker import FirecrackerSandbox
        from krone.models.local_llm import LocalSwarmLLM
        import uuid
        import subprocess
        
        # Don't overload the system, skip if already running a check
        if getattr(self, '_checking', False): return
        self._checking = True
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                
            if len(content.strip()) < 5:
                return
                
            # Basic fast syntax check based on extension
            is_error = False
            error_output = ""
            
            ext = os.path.splitext(file_path)[1]
            if ext == '.rs':
                cmd = ["cargo", "check", "--manifest-path", os.path.join(os.path.dirname(file_path), "Cargo.toml")]
            elif ext == '.py':
                cmd = ["ruff", "check", file_path]
            elif ext in ['.ts', '.svelte']:
                cmd = ["npx", "svelte-check"]
            else:
                return
                
            # First try local lightweight check (faster than VM spinup for simple checks)
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
                if res.returncode != 0:
                    is_error = True
                    error_output = res.stderr or res.stdout
            except Exception as e:
                pass # If local check fails, we might not have the toolchain locally.

            # If error found, engage deep AI healing
            if is_error and error_output:
                llm = LocalSwarmLLM.get_instance()
                self.broadcast("ghost_alert", {
                    "type": "Ghost CI Executing",
                    "suggestion": f"Compiler error detected in {os.path.basename(file_path)}. Simulating fixes...",
                    "file": file_path
                })
                
                # We could run the VM here, but for ghost-text we want < 2 second latency. 
                # Let's use the ToT loop instead of MCTS.
                prompt = (
                    f"The file {file_path} failed to compile with the following error:\n{error_output}\n\n"
                    f"File Content:\n{content}\n\n"
                    f"Output ONLY the corrected code to fix this error. No markdown blocks."
                )
                
                fixed_code = llm.chat_completion([{"role": "user", "content": prompt}], temperature=0.1)
                
                self.broadcast("ghost_text", {
                    "type": "Ghost Text Ready",
                    "suggestion": fixed_code.replace("```python", "").replace("```rust", "").replace("```", "").strip(),
                    "file": file_path,
                    "error": error_output
                })
                
        except Exception as e:
            pass
        finally:
            self._checking = False

if __name__ == "__main__":
    def mock_broadcast(kind, payload):
        print(f"BROADCAST -> {kind}: {payload}")
        
    watcher = GhostIDEWatcher(".", mock_broadcast)
    watcher.enable()
    time.sleep(2)
    watcher.disable()



