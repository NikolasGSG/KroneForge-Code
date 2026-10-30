import asyncio
import aiohttp
import logging
import time

logger = logging.getLogger("P2PNetwork")

class P2PNetwork:
    """
    Architectural Note: Migrated from synchronous 'requests' to 'aiohttp' to prevent UI freezes.
    Implements a Circuit Breaker pattern to immediately failover inactive nodes.
    """
    def __init__(self):
        self._session = None
        self.peers = {} # {ip: {"failures": 0, "last_failure": 0}}
        self.MAX_FAILURES = 3
        self.CIRCUIT_COOLDOWN = 60 # seconds

    async def get_session(self):
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=10.0), # Strict 10s SLA
                connector=aiohttp.TCPConnector(limit_per_host=10) # Concurrency bound
            )
        return self._session

    async def dispatch_inference(self, url: str, prompt: str) -> dict:
        peer_ip = url.split("//")[1].split(":")[0]
        peer_stat = self.peers.get(peer_ip, {"failures": 0, "last_failure": 0})
        
        # Circuit Breaker Check
        if peer_stat["failures"] >= self.MAX_FAILURES:
            if time.time() - peer_stat["last_failure"] < self.CIRCUIT_COOLDOWN:
                logger.warning(f"Circuit open for peer {peer_ip}. Falling back to local inference.")
                raise Exception("Circuit breaker open for peer.")
            else:
                peer_stat["failures"] = 0 # Half-open state
                
        session = await self.get_session()
        try:
            async with session.post(url, json={"prompt": prompt}) as response:
                response.raise_for_status()
                data = await response.json()
                
                # Reset failures on success
                self.peers[peer_ip] = {"failures": 0, "last_failure": 0}
                return data
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            peer_stat["failures"] += 1
            peer_stat["last_failure"] = time.time()
            self.peers[peer_ip] = peer_stat
            logger.error(f"P2P Offload failed for {peer_ip}: {e}")
            raise Exception("Peer timeout or disconnect. Falling back to local compute.")

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()
