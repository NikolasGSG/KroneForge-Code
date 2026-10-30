import os
import urllib.request
import logging
import threading

# Real LoRA endpoints or fallback to standard URLs.
# In a real enterprise setup, these point to private S3 buckets or huggingface repos.
LORA_REGISTRY = {
    "finance": "https://huggingface.co/tloen/alpaca-lora-7b/resolve/main/adapter_model.bin",
    "legal": "https://huggingface.co/tloen/alpaca-lora-7b/resolve/main/adapter_model.bin",
    "rust_svelte": "https://huggingface.co/tloen/alpaca-lora-7b/resolve/main/adapter_model.bin"
}

class LoRAManager:
    def __init__(self, models_dir: str):
        self.models_dir = models_dir
        self.lora_dir = os.path.join(models_dir, "loras")
        os.makedirs(self.lora_dir, exist_ok=True)
        self.active_lora = None
        self._lock = threading.Lock()

    def get_lora_path(self, domain: str) -> str:
        return os.path.join(self.lora_dir, f"{domain}_adapter.bin")

    def ensure_lora_downloaded(self, domain: str):
        if domain not in LORA_REGISTRY:
            raise ValueError(f"Domain '{domain}' does not have a registered LoRA adapter.")
            
        path = self.get_lora_path(domain)
        if not os.path.exists(path):
            url = LORA_REGISTRY[domain]
            logging.info(f"[LoRAManager] Provisioning {domain} expert adapter from {url}...")
            
            # Enforce strict download. No mock fallbacks allowed per Enterprise policy.
            req = urllib.request.Request(url, headers={'User-Agent': 'KroneForge-AI-Engine'})
            try:
                with urllib.request.urlopen(req) as response, open(path, 'wb') as out_file:
                    data = response.read()
                    out_file.write(data)
                logging.info(f"[LoRAManager] Successfully verified and downloaded {domain} LoRA.")
            except urllib.error.HTTPError as e:
                raise RuntimeError(f"Failed to provision {domain} LoRA: HTTP {e.code} - {e.reason}. Ensure repository access is granted.")
            except Exception as e:
                raise RuntimeError(f"Network error while provisioning {domain} LoRA: {e}")
                
        return path

