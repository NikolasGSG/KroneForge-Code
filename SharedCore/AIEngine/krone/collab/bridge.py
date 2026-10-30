import asyncio
import logging
import json
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, asdict

@dataclass
class BridgeEvent:
    event_type: str
    vertical: str
    payload: Dict[str, Any]
    timestamp: float = 0.0 # Set on dispatch

class SohAegisBridge:
    """
    The Universal Bridge is the central event bus for the Soh-Aegis AI App.
    It decouples the AI logic from the UI, allowing any frontend to consume
    events via a standardized schema.
    """
    def __init__(self, broker):
        self.logger = logging.getLogger("SohAegisBridge")
        self.broker = broker # Reference to SessionBroker
        self.subscribers: Dict[str, List[Callable]] = {}

    async def publish(self, event: BridgeEvent):
        """
        Publishes an event to the bridge and broadcasts it to relevant rooms.
        """
        import time
        event.timestamp = time.time()

        # Standardized JSON payload for the UI
        payload = {
            "type": event.event_type,
            "vertical": event.vertical,
            "data": event.payload,
            "timestamp": event.timestamp
        }

        self.logger.debug(f"Bridge Publishing: {event.event_type} in {event.vertical}")

        # Route to the broker for WebSocket broadcast
        # We use the vertical ID as a routing key
        await self.broker.broadcast_to_vertical(event.vertical, payload)

    def get_capabilities(self) -> Dict[str, Any]:
        """
        Dynamic Capability Manifest: Tells the UI what the backend can do.
        """
        return {
            "engine": "krone",
            "version": "2.0.0-alpha",
            "capabilities": {
                "reasoning": {
                    "cot_enabled": True,
                    "personas": ["Architect", "Creative", "Auditor", "Developer"],
                    "history_versioning": True
                },
                "specialists": {
                    "regression_shield": {"endpoint": "/api/shield", "type": "verification"},
                    "merge_architect": {"endpoint": "/api/merge", "type": "synthesis"},
                    "api_bridge": {"endpoint": "/api/integrate", "type": "automation"}
                },
                "infrastructure": {
                    "microvm_sandbox": True,
                    "shadow_graph": True,
                    "hardware_monitor": True
                }
            },
            "verticals": ["Code", "Legal", "Finance", "Security", "HR"]
        }
