import os
import shutil
import json
import logging
import subprocess
import keyring
import sys

def assemble_vertical(domain: str, description: str):
    domain_id = domain.lower().replace(" ", "")
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "Verticals"))
    new_vertical_dir = os.path.join(base_dir, domain)
    
    template_dir = os.path.join(base_dir, "Code", "Individual", "App")
    
    if os.path.exists(new_vertical_dir):
        logging.warning(f"Vertical {domain} already exists.")
        return
        
    logging.info(f"Self-Assembling new Vertical: {domain}")
    shutil.copytree(template_dir, new_vertical_dir)
    
    try:
        frontend_dir = os.path.join(new_vertical_dir, "frontend")
        
        logging.info(f"Compiling Svelte components for {domain}...")
        npm_bin = shutil.which("npm")
        if not npm_bin:
            raise FileNotFoundError("npm executable not found in PATH")
        subprocess.run([npm_bin, "install"], cwd=frontend_dir, check=True)
        subprocess.run([npm_bin, "run", "build"], cwd=frontend_dir, check=True)
        
        packager_dir = os.path.abspath(os.path.join(base_dir, "..", "SharedCore", "BuildTools"))
        dist_dir = os.path.join(frontend_dir, "dist")
        out_enc = os.path.abspath(os.path.join(base_dir, "..", "SharedCore", "Hub", "src-tauri", "resources", f"{domain_id}.enc"))
        
        master_key = keyring.get_password("kroneforge", "master_key")
        if not master_key:
            raise ValueError("Master key not found in OS keyring.")
        
        logging.info(f"Packaging {domain} into {out_enc}...")
        subprocess.run([sys.executable, "packager.py", dist_dir, out_enc, master_key], cwd=packager_dir, check=True)
        
        json_path = os.path.abspath(os.path.join(base_dir, "..", "krone_verticals.json"))
        with open(json_path, 'r') as f:
            verticals = json.load(f)
            
        verticals.append({
            "id": domain_id,
            "name": f"KroneForge {domain}",
            "description": description,
            "icon": "M13 10V3L4 14h7v7l9-11h-7z",
            "color": "text-pink-400",
            "border": "border-pink-400/30",
            "bg": "bg-pink-400/10"
        })
        
        with open(json_path, 'w') as f:
            json.dump(verticals, f, indent=4)
            
        logging.info(f"Vertical Assembly Complete! {domain} is now live.")
    except Exception as e:
        logging.error(f"Assembly failed: {e}. Rolling back...")
        shutil.rmtree(new_vertical_dir, ignore_errors=True)
        raise

if __name__ == '__main__':
    assemble_vertical("Medical", "AI-driven patient diagnostics and DICOM image analysis.")
