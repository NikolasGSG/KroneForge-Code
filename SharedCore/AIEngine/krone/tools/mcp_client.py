import asyncio
import json
import logging
from typing import Dict, Any

logger = logging.getLogger("MCPClient")

class MCPClient:
    """
    JSON-RPC 2.0 Client mapped to the Model Context Protocol (MCP) standard.
    Architectural Note: Supports robust stdio payload framing using HTTP-like 
    Content-Length headers for cross-process integration.
    """
    def __init__(self, server_command: str):
        self.server_command = server_command
        self.process = None
        self._msg_id = 1
        self._pending_requests = {}
        
    async def connect(self):
        self.process = await asyncio.create_subprocess_shell(
            self.server_command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        asyncio.create_task(self._listen())
        
        await self._send_request("initialize", {
            "protocolVersion": "2.0",
            "capabilities": {},
            "clientInfo": {"name": "KroneForge", "version": "1.0.0"}
        })

    async def _send_request(self, method: str, params: dict) -> Dict[str, Any]:
        req_id = self._msg_id
        self._msg_id += 1
        
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params
        }
        
        encoded = json.dumps(payload).encode('utf-8')
        frame = f"Content-Length: {len(encoded)}\r\n\r\n".encode('utf-8') + encoded
        
        future = asyncio.get_event_loop().create_future()
        self._pending_requests[req_id] = future
        
        self.process.stdin.write(frame)
        await self.process.stdin.drain()
        
        try:
            return await asyncio.wait_for(future, timeout=10.0)
        except asyncio.TimeoutError:
            del self._pending_requests[req_id]
            raise TimeoutError(f"MCP request {method} timed out")

    async def _listen(self):
        buffer = b""
        while True:
            chunk = await self.process.stdout.read(4096)
            if not chunk:
                break
            buffer += chunk
            
            while b"\r\n\r\n" in buffer:
                header, rest = buffer.split(b"\r\n\r\n", 1)
                try:
                    content_length = int(header.split(b"Content-Length: ")[1])
                except (IndexError, ValueError):
                    buffer = rest # Recover gracefully
                    continue
                    
                if len(rest) >= content_length:
                    body = rest[:content_length]
                    buffer = rest[content_length:]
                    self._handle_response(json.loads(body.decode('utf-8')))
                else:
                    break

    def _handle_response(self, response: dict):
        req_id = response.get("id")
        if req_id in self._pending_requests:
            if "error" in response:
                self._pending_requests[req_id].set_exception(Exception(response["error"]))
            else:
                self._pending_requests[req_id].set_result(response.get("result"))

    async def list_tools(self):
        return await self._send_request("tools/list", {})

    async def call_tool(self, tool_name: str, args: dict):
        return await self._send_request("tools/call", {"name": tool_name, "arguments": args})
