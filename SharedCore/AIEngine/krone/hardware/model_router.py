from dataclasses import dataclass
from typing import List, Optional
from .inspector import HardwareInspector, ComputePowerIndex

@dataclass
class ModelSpec:
    id: str
    family: str
    parameters_billion: float
    context_window: int
    min_vram_gb: float
    repo_id: str
    filename_pattern: str

class DynamicModelRouter:
    """
    Selects the absolute best model from an infinitely scalable library 
    based on the exact Compute Power Index of the local machine.
    """
    def __init__(self):
        import os
        import json
        
        self.available_models: List[ModelSpec] = []
        models_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "models.json")
        try:
            with open(models_file, "r") as f:
                data = json.load(f)
                for item in data:
                    self.available_models.append(ModelSpec(**item))
        except Exception as e:
            # Fallback to minimal if json is missing
            self.available_models = [
                ModelSpec(
                    id="llama-3-8b-instruct",
                    family="llama3",
                    parameters_billion=8.0,
                    context_window=8192,
                    min_vram_gb=6.0,
                    repo_id="QuantFactory/Meta-Llama-3-8B-Instruct-GGUF",
                    filename_pattern="*{quant}.gguf"
                )
            ]

    def select_best_model(self, cpi: ComputePowerIndex) -> ModelSpec:
        """
        Filters models the hardware cannot run, then returns the largest/most capable one.
        Instead of arbitrary tiers, we calculate the precise memory and compute requirements 
        for each model based on the exact hardware combination of the user.
        """
        valid_models = []
        for model in self.available_models:
            # Calculate precise memory required based on quantization dynamically assigned by Inspector
            bytes_per_param = 0.6 # Q4 average
            if cpi.recommended_quantization.startswith("Q8"):
                bytes_per_param = 1.0
            elif cpi.recommended_quantization.startswith("Q6"):
                bytes_per_param = 0.8
            elif cpi.recommended_quantization.startswith("IQ3"):
                bytes_per_param = 0.45
            
            # Additional 15% overhead for KV cache context window and OS buffers
            memory_required_gb = (model.parameters_billion * bytes_per_param) * 1.15 
            
            # Check combined LAN swarm VRAM limit
            from krone.swarm.p2p_network import P2PNetwork
            swarm = P2PNetwork.get_instance()
            total_swarm_vram = cpi.gpu_score / 50.0
            best_peer_ip, best_peer_port = None, None
            for peer in swarm.registry.get_best_peers():
                peer_vram = peer.get("hardware_score", 0) / 50.0
                total_swarm_vram += peer_vram
                if peer_vram * 50.0 > cpi.gpu_score:
                    best_peer_ip, best_peer_port = peer["ip"], peer["port"]
                    
            # Hard physical memory limit (local + swarm)
            if memory_required_gb > (cpi.total_ram_gb + total_swarm_vram):
                continue
                
            # VRAM computation limits
            if model.min_vram_gb > 0 and total_swarm_vram < model.min_vram_gb:
                continue
                
            # CPU instruction bottlenecks (exclude huge models on very weak CPUs unless offloading)
            if cpi.score < 300.0 and model.parameters_billion > 10.0 and not best_peer_ip:
                continue

            valid_models.append(model)
        
        if not valid_models:
            # Absolute fallback for extreme edge cases
            return self.available_models[-1]

        # Sort by parameters descending to get the most intelligent model the hardware can physically run
        valid_models.sort(key=lambda m: m.parameters_billion, reverse=True)
        best_model = valid_models[0]
        
        # Determine the best swarm peer (already calculated in the loop, but we do it again strictly for the best model context)
        from krone.swarm.p2p_network import P2PNetwork
        swarm = P2PNetwork.get_instance()
        best_peer_ip, best_peer_port = None, None
        for peer in swarm.registry.get_best_peers():
            if (peer.get("hardware_score", 0) / 50.0) * 50.0 > cpi.gpu_score:
                best_peer_ip, best_peer_port = peer["ip"], peer["port"]
        
        # Transparent offloading tag
        best_model.offload_ip = best_peer_ip
        best_model.offload_port = best_peer_port
        
        return best_model

    def generate_download_instructions(self) -> dict:
        inspector = HardwareInspector()
        cpi = inspector.calculate_compute_index()
        best_model = self.select_best_model(cpi)
        
        filename = best_model.filename_pattern.replace("{quant}", cpi.recommended_quantization)
        
        return {
            "compute_index": cpi.score,
            "selected_model": best_model.id,
            "repo": best_model.repo_id,
            "filename": filename,
            "offload_layers": -1 if cpi.can_offload_gpu else 0, # -1 in llama.cpp means all layers
            "overdrive_required": cpi.overdrive_required,
            "warning": cpi.overdrive_warning,
            "offload_ip": getattr(best_model, "offload_ip", None),
            "offload_port": getattr(best_model, "offload_port", None)
        }

if __name__ == "__main__":
    router = DynamicModelRouter()
    instructions = router.generate_download_instructions()
    print(f"--- Routing Decision ---")
    for k, v in instructions.items():
        print(f"{k}: {v}")


