import socket
import json
import requests_unixsocket
import time
import os

# Create an requests session that communicates over Unix domain sockets
session = requests_unixsocket.Session()

def create_vm(socket_path: str, config_path: str):
    """Initializes and configures a Firecracker VM via its API socket."""
    
    with open(config_path, 'r') as f:
        config = json.load(f)
        
    socket_url = f"http+unix://{socket_path.replace('/', '%2F')}"

    # 1. Configure Boot Source
    print("Configuring Boot Source...")
    response = session.put(f"{socket_url}/machine-config", json=config["machine-config"])
    response.raise_for_status()

    response = session.put(f"{socket_url}/boot-source", json=config["boot-source"])
    response.raise_for_status()

    # 2. Configure Drives
    print("Configuring RootFS...")
    for drive in config["drives"]:
        response = session.put(f"{socket_url}/drives/{drive['drive_id']}", json=drive)
        response.raise_for_status()

    print("MicroVM configured successfully.")

def start_vm(socket_path: str):
    """Issues the InstanceStart action to boot the VM."""
    socket_url = f"http+unix://{socket_path.replace('/', '%2F')}"
    
    print("Sending InstanceStart command...")
    response = session.put(f"{socket_url}/actions", json={
        "action_type": "InstanceStart"
    })
    response.raise_for_status()
    print("MicroVM is now booting.")

if __name__ == "__main__":
    # Note: Firecracker must be running in the background listening on the socket:
    # ./firecracker --api-sock /tmp/firecracker.socket
    
    SOCKET = "/tmp/firecracker.socket"
    CONFIG = os.path.join(os.path.dirname(__file__), "vm_config_template.json")
    
    # In a real run, wait for socket to be available
    # create_vm(SOCKET, CONFIG)
    # start_vm(SOCKET)
    print("Orchestrator ready. (Requires Firecracker daemon on Linux/WSL2)")


