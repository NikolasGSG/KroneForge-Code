import json
import time
import struct
import asyncio
import logging
from dataclasses import dataclass
from typing import Tuple, Dict, Any, Optional, Callable

logger = logging.getLogger("TensorTransport")

HEADER_MAGIC = 0x5452414E # "TRAN"
HEADER_FORMAT = "<IIIQ" # magic, tensor_id, layer_idx, payload_size

@dataclass
class TensorMessage:
    tensor_id: int
    layer_index: int
    data_type: str
    shape: Tuple[int, ...]
    payload: bytes
    timestamp_ns: int

class AsyncTensorTransportServer:
    """
    High-throughput asynchronous TCP server receiving intermediate activation
    tensors and KV blocks from upstream pipeline nodes (Feature 29).
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 50051,
        on_tensor_received: Optional[Callable[[TensorMessage], None]] = None
    ):
        self.host = host
        self.port = port
        self.on_tensor_received = on_tensor_received
        self._server: Optional[asyncio.Server] = None
        self._running = False
        self._bytes_received = 0

    async def start(self):
        """Starts the async TCP tensor listener."""
        if not self._running:
            self._running = True
            self._server = await asyncio.start_server(
                self._handle_client,
                self.host,
                self.port
            )
            logger.info(f"Async Tensor Transport Server listening on {self.host}:{self.port}")

    async def stop(self):
        """Halts the tensor transport server."""
        self._running = False
        if self._server:
            self._server.close()
            await self._server.wait_closed()
            logger.info("Tensor Transport Server halted.")

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        """Processes incoming tensor frames with length-prefixed protocol."""
        try:
            while self._running:
                # Read 20-byte fixed header: magic (4), tensor_id (4), layer_idx (4), payload_size (8)
                header_bytes = await reader.readexactly(20)
                magic, tensor_id, layer_idx, payload_size = struct.unpack(HEADER_FORMAT, header_bytes)

                if magic != HEADER_MAGIC:
                    logger.warning("Corrupted tensor transport frame magic. Dropping connection.")
                    break

                # Read JSON metadata descriptor length (2 bytes)
                meta_len_bytes = await reader.readexactly(2)
                meta_len = struct.unpack("<H", meta_len_bytes)[0]
                meta_raw = await reader.readexactly(meta_len)
                metadata = json.loads(meta_raw.decode("utf-8"))

                # Read raw tensor buffer
                payload = await reader.readexactly(payload_size)
                self._bytes_received += payload_size

                msg = TensorMessage(
                    tensor_id=tensor_id,
                    layer_index=layer_idx,
                    data_type=metadata.get("data_type", "fp16"),
                    shape=tuple(metadata.get("shape", [1, len(payload)])),
                    payload=payload,
                    timestamp_ns=time.time_ns()
                )

                if self.on_tensor_received:
                    if asyncio.iscoroutinefunction(self.on_tensor_received):
                        await self.on_tensor_received(msg)
                    else:
                        self.on_tensor_received(msg)

                # Send fast 4-byte acknowledgment
                writer.write(b"ACK0")
                await writer.drain()

        except asyncio.IncompleteReadError:
            pass
        except Exception as e:
            logger.debug(f"Tensor transport connection error: {e}")
        finally:
            writer.close()
            await writer.wait_closed()

class AsyncTensorTransportClient:
    """
    High-throughput asynchronous client streaming intermediate tensors
    downstream to pipeline peers with connection pooling and telemetry.
    """

    def __init__(self, target_host: str = "127.0.0.1", target_port: int = 50051):
        self.target_host = target_host
        self.target_port = target_port
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None
        self._bytes_sent = 0

    async def connect(self):
        """Establishes persistent TCP connection to target pipeline node."""
        self._reader, self._writer = await asyncio.open_connection(
            self.target_host,
            self.target_port
        )

    async def send_tensor(
        self,
        tensor_id: int,
        layer_index: int,
        payload: bytes,
        shape: Tuple[int, ...],
        data_type: str = "fp16"
    ) -> bool:
        """
        Streams an activation tensor frame to the target node.
        """
        if self._writer is None or self._writer.is_closing():
            await self.connect()

        try:
            # 1. Format metadata
            metadata = json.dumps({"shape": list(shape), "data_type": data_type}).encode("utf-8")
            meta_len = len(metadata)

            # 2. Pack fixed header
            header = struct.pack(HEADER_FORMAT, HEADER_MAGIC, tensor_id, layer_index, len(payload))
            meta_header = struct.pack("<H", meta_len)

            # 3. Stream frame
            self._writer.write(header)
            self._writer.write(meta_header)
            self._writer.write(metadata)
            self._writer.write(payload)
            await self._writer.drain()

            # 4. Await ACK
            if self._reader:
                ack = await self._reader.readexactly(4)
                if ack == b"ACK0":
                    self._bytes_sent += len(payload)
                    return True

        except Exception as e:
            logger.warning(f"Failed to stream tensor {tensor_id} to {self.target_host}:{self.target_port}: {e}")
            self._writer = None
            self._reader = None

        return False

    async def close(self):
        """Closes the client connection."""
        if self._writer:
            self._writer.close()
            await self._writer.wait_closed()
            self._writer = None
            self._reader = None
