import os
import time
import subprocess
import logging
import threading

class AutoDocumenter:
    """
    Watches Git history. On new commits, it reverse engineers the code changes
    and generates an updated system architecture markdown file automatically.
    Eliminates the "Bus Factor".
    """
    def __init__(self, workspace_path: str):
        self.workspace_path = workspace_path
        self.last_commit = self._get_latest_commit()
        self.running = False
        
    def _get_latest_commit(self) -> str:
        try:
            res = subprocess.run(["git", "log", "-1", "--format=%H"], cwd=self.workspace_path, capture_output=True, text=True)
            return res.stdout.strip()
        except:
            return ""

    def start(self):
        if not self.last_commit:
            logging.info("[AutoDocumenter] Git repository not found. Disabling auto-docs.")
            return
        self.running = True
        threading.Thread(target=self._watch_loop, daemon=True).start()
        logging.info("[AutoDocumenter] Running. Monitoring git commits for autonomous documentation.")

    def _watch_loop(self):
        while self.running:
            time.sleep(10)
            current_commit = self._get_latest_commit()
            if current_commit and current_commit != self.last_commit:
                logging.info(f"[AutoDocumenter] New commit detected: {current_commit[:7]}. Generating docs...")
                self._generate_docs(current_commit)
                self.last_commit = current_commit

    def _generate_docs(self, commit_hash: str):
        from krone.models.local_llm import LocalSwarmLLM
        try:
            res = subprocess.run(["git", "show", commit_hash], cwd=self.workspace_path, capture_output=True, text=True)
            
            # Safety check: prevent infinite loop if the commit only modified the architecture doc
            if "system_architecture_update.md" in res.stdout:
                logging.info("[AutoDocumenter] Ignoring commit that modifies system_architecture_update.md to prevent infinite loop.")
                return
                
            diff_text = res.stdout[:3000] # Cap size
            
            prompt = (
                f"You are the Lead Systems Architect. A developer just made this commit:\n\n{diff_text}\n\n"
                "Analyze this change and generate a detailed 'system_architecture_update.md' file. "
                "Include a Mermaid diagram explaining the flow if applicable."
            )
            
            llm = LocalSwarmLLM.get_instance()
            docs = llm.chat_completion([{"role": "user", "content": prompt}], temperature=0.2)
            
            doc_path = os.path.join(self.workspace_path, "system_architecture_update.md")
            with open(doc_path, 'w', encoding='utf-8') as f:
                f.write(docs)
                
            logging.info(f"[AutoDocumenter] Successfully generated {doc_path}")
        except Exception as e:
            logging.error(f"[AutoDocumenter] Failed to generate docs: {e}")

