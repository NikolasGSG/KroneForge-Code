import os
import sys
import logging
import socket
import tempfile
import uvicorn

# Ensure imports work from the krone package
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'krone'))

def serve():
    # 1. Bind to dynamic port
    rest_port = 0
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        rest_port = s.getsockname()[1]
        
    # 2. Write dynamic lockfile bootstrap mechanism
    lock_dir = os.path.join(tempfile.gettempdir(), "krone_ipc")
    if not os.path.exists(lock_dir):
        os.makedirs(lock_dir)
        
    lockfile = os.environ.get("KRONE_IPC_LOCKFILE", ".krone_ipc.lock")
    real_lockfile = os.path.join(lock_dir, lockfile)
    
    with open(real_lockfile, "w") as f:
        f.write(str(rest_port))
    logging.info(f"REST IPC Lockfile written to {real_lockfile} with port {rest_port}")
    
    # 3. Start P2P Network
    try:
        from krone.swarm.p2p_network import P2PNetwork
        P2PNetwork.get_instance().start(rest_port=rest_port)
    except Exception as e:
        logging.warning(f"Failed to start P2P Network: {e}")
    
    # 4. Launch the main.py FastAPI app dynamically using uvicorn.run
    logging.info(f"Krone REST Engine (FastAPI) starting on port {rest_port}")
    uvicorn.run("main:app", host="127.0.0.1", port=rest_port, reload=False)

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    serve()
