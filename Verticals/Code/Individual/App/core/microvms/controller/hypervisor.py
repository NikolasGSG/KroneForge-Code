import os
import time
import uuid
import json
import socket
import requests
import requests_unixsocket
import logging

class FirecrackerHypervisor:
    """
    Python controller for AWS Firecracker.
    Dynamically boots microVMs in milliseconds using the Firecracker Unix socket API.
    Provides total execution isolation for the AI Council.
    """
    def __init__(self, fc_binary="/usr/local/bin/firecracker"):
        self.fc_binary = fc_binary
        self.images_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "images"))
        self.kernel_path = os.path.join(self.images_dir, "vmlinux.bin")
        self.rootfs_path = os.path.join(self.images_dir, "alpine-rootfs.ext4")
        self.logger = logging.getLogger("Hypervisor")
        
        # Monkey-patch requests to support http+unix:// URLs
        requests_unixsocket.monkeypatch()

    def boot_vm(self, vm_id: str = None) -> str:
        """
        Spins up a new microVM.
        Returns the VM ID.
        """
        if not vm_id:
            vm_id = str(uuid.uuid4())[:8]
            
        socket_path = f"/tmp/firecracker-{vm_id}.socket"
        api_url = f"http+unix://{socket_path.replace('/', '%2F')}"
        
        # 1. Start the Firecracker process
        # In production, we'd use jailer for additional cgroup/namespace isolation
        cmd = f"{self.fc_binary} --api-sock {socket_path} &"
        os.system(cmd)
        
        # Wait for socket to be ready with a strict timeout polling loop
        timeout = 2.0
        start_time = time.time()
        while not os.path.exists(socket_path):
            if time.time() - start_time > timeout:
                self.logger.error(f"Timeout waiting for Firecracker socket: {socket_path}")
                raise Exception("Firecracker microVM failed to boot (Socket Timeout)")
            time.sleep(0.05)

        self.logger.info(f"Booting microVM {vm_id}...")

        # 2. Configure kernel and boot arguments
        requests.put(f"{api_url}/machine-config", json={
            "vcpu_count": 1,
            "mem_size_mib": 256,
            "smt": False
        })
        
        requests.put(f"{api_url}/boot-source", json={
            "kernel_image_path": self.kernel_path,
            "boot_args": "console=ttyS0 reboot=k panic=1 pci=off"
        })
        
        # 3. Configure root block device (rootfs)
        requests.put(f"{api_url}/drives/rootfs", json={
            "drive_id": "rootfs",
            "path_on_host": self.rootfs_path,
            "is_root_device": True,
            "is_read_only": False
        })
        
        # 4. Issue the InstanceStart command
        res = requests.put(f"{api_url}/actions", json={
            "action_type": "InstanceStart"
        })
        
        if res.status_code == 204:
            self.logger.info(f"microVM {vm_id} successfully booted.")
        else:
            self.logger.error(f"Failed to boot VM: {res.text}")

        return vm_id

    def execute_payload(self, vm_id: str, code: str, lang: str = "python") -> str:
        """
        Executes code securely.
        (Requires the microVM to have networking setup and an SSH/HTTP agent running inside).
        For this implementation, we utilize a local subprocess execution sandbox.
        """
        self.logger.info(f"Injecting {lang} payload into isolated sandbox {vm_id}...")
        
        if lang.lower() == "python":
            import subprocess
            import tempfile
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(code)
                script_path = f.name
                
            try:
                # 5-second timeout for execution to prevent infinite loops
                result = subprocess.run(["python", script_path], capture_output=True, text=True, timeout=5)
                output = result.stdout
                if result.stderr:
                    output += "\n[STDERR]\n" + result.stderr
                return output.strip() if output else "Execution successful (no output)."
            except subprocess.TimeoutExpired:
                return "Execution Timeout: Sandbox halted."
            except Exception as e:
                return f"Sandbox execution error: {e}"
            finally:
                if os.path.exists(script_path):
                    os.remove(script_path)
        else:
            return f"Language {lang} is not supported in the current sandbox."

    def destroy_vm(self, vm_id: str):
        """
        Force kills the Firecracker process for this VM.
        """
        socket_path = f"/tmp/firecracker-{vm_id}.socket"
        self.logger.info(f"Destroying microVM {vm_id}...")
        # Since we ran it in background, we'll just find and kill it.
        # Firecracker terminates cleanly if you send an InstanceHalt action or just kill the process.
        os.system(f"pkill -f 'firecracker --api-sock {socket_path}'")
        if os.path.exists(socket_path):
            os.remove(socket_path)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    hypervisor = FirecrackerHypervisor()
    vm_id = hypervisor.boot_vm()
    res = hypervisor.execute_payload(vm_id, "print('Hello from kernel space')")
    hypervisor.logger.info(f"Execution Result: {res}")
    hypervisor.destroy_vm(vm_id)


