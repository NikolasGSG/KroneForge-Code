import os
import threading
import logging
from krone.models.local_llm import LocalSwarmLLM

logger = logging.getLogger(__name__)

class AutonomousScribe:
    """
    Background daemon that generates Markdown documentation and Mermaid.js diagrams
    automatically whenever the Council applies a successful AST patch.
    """
    def __init__(self, workspace_path: str):
        self.workspace_path = workspace_path
        self.llm = LocalSwarmLLM.get_instance()
        self.docs_dir = os.path.join(workspace_path, "docs", "auto_generated")
        try:
            os.makedirs(self.docs_dir, exist_ok=True)
        except Exception as e:
            logger.error(f"[Scribe] Failed to create docs directory: {e}")

    def trigger_documentation_update(self, new_code: str, file_path: str):
        """
        Spawns a background thread so documenting doesn't block the main workflow.
        """
        thread = threading.Thread(target=self._generate_docs_background, args=(new_code, file_path))
        thread.start()
        logger.info(f"[Scribe] Background documentation generation started for {file_path}")

    def _generate_docs_background(self, new_code: str, file_path: str):
        try:
            _, ext = os.path.splitext(file_path)
            lang_map = {".py": "Python", ".rs": "Rust", ".ts": "TypeScript", ".js": "JavaScript"}
            language = lang_map.get(ext.lower(), "Unknown Language")
            
            prompt = [
                {"role": "system", "content": f"You are the Autonomous Scribe for {language}. "
                                              "Analyze the provided code and generate a comprehensive "
                                              "markdown documentation file. You MUST include a Mermaid.js "
                                              "architecture diagram illustrating the logical flow."},
                {"role": "user", "content": f"Target File: {file_path}\n\nCode:\n{new_code}"}
            ]
            
            doc_content = self.llm.chat_completion(prompt)
            
            # Save to docs folder
            base_name = os.path.basename(file_path).replace(ext, ".md") if ext else f"{os.path.basename(file_path)}.md"
            doc_path = os.path.join(self.docs_dir, base_name)
            
            with open(doc_path, 'w', encoding='utf-8') as f:
                f.write(doc_content)
                
            logger.info(f"[Scribe] Documentation written to {doc_path}")
        except Exception as e:
            logger.error(f"[Scribe] Background documentation generation failed for {file_path}: {e}")

if __name__ == "__main__":
    scribe = AutonomousScribe(".")
    print("Scribe initialized.")


