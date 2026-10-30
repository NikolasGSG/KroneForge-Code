import base64
import os
import logging
from typing import Dict, Any, List

def vision_completion(base64_image: str, prompt: str) -> str:
    from krone.models.local_llm import LocalSwarmLLM
    
    try:
        from llama_cpp import Llama
        from llama_cpp.llama_chat_format import Llava15ChatHandler
    except ImportError:
        logging.error("llama_cpp not installed.")
        return "Vision error: llama_cpp_python not installed."
        
    swarm = LocalSwarmLLM.get_instance()
    
    # 1. Safely unload the pure-text coder LLM from VRAM
    if swarm.llm:
        del swarm.llm
        swarm.llm = None
        
    vision_llm = None
    try:
        logging.info("Hot-swapping: Loading Vision Model (.mmproj) into VRAM...")
        models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "models"))
        
        vision_model_path = os.path.join(models_dir, "vision-model.gguf")
        mmproj_path = os.path.join(models_dir, "vision-model.mmproj")
        
        if not os.path.exists(vision_model_path) or not os.path.exists(mmproj_path):
            return "Vision error: Vision model (.gguf) or projection (.mmproj) not found in models directory."
            
        chat_handler = Llava15ChatHandler(clip_model_path=mmproj_path)
        vision_llm = Llama(
            model_path=vision_model_path,
            chat_handler=chat_handler,
            n_ctx=2048,
            n_gpu_layers=-1 # Full offload
        )
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        
        logging.info("Processing image with Multimodal hot-swap...")
        response = vision_llm.create_chat_completion(messages=messages, temperature=0.1)
        return response["choices"][0]["message"]["content"]
        
    except Exception as e:
        logging.error(f"Vision completion failed: {e}", exc_info=True)
        return f"I encountered an error processing the image: {e}"
        
    finally:
        # 3. Swap back to text coder LLM
        logging.info("Hot-swapping: Unloading Vision Model, reloading Text Coder LLM...")
        if vision_llm:
            del vision_llm
        swarm._initialize_llama()

