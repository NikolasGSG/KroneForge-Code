import asyncio
import logging
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Any

logger = logging.getLogger("ModelSharding")

@dataclass
class LayerShard:
    node_id: str
    ip: str
    port: int
    start_layer: int
    end_layer: int # exclusive
    layer_count: int

@dataclass
class ShardingPipelinePlan:
    total_layers: int
    shards: List[LayerShard]
    self_shard: LayerShard
    is_first_stage: bool
    is_last_stage: bool
    next_node: Optional[Tuple[str, int]]
    prev_node: Optional[Tuple[str, int]]

class PipelineShardingEngine:
    """
    KroneForge v2.0 Pipeline Parallel Model Sharding Engine (Feature 26).
    Distributes massive LLM layers (e.g. 80 layers of a 70B parameter model)
    across heterogeneous LAN workstations proportionally to each node's VRAM,
    passing intermediate activation tensors down the pipeline.
    """

    def __init__(self, self_node_id: str, total_model_layers: int = 80):
        self.self_node_id = self_node_id
        self.total_model_layers = total_model_layers

    def plan_sharding(
        self,
        participating_nodes: List[Dict[str, Any]]
    ) -> ShardingPipelinePlan:
        """
        Derives an optimal layer allocation across nodes weighted by available VRAM.
        :param participating_nodes: List of dicts with keys: node_id, ip, port, vram_mb
        """
        if not participating_nodes:
            # Standalone single-node mode: self owns all layers
            standalone = LayerShard(
                node_id=self.self_node_id,
                ip="127.0.0.1",
                port=50051,
                start_layer=0,
                end_layer=self.total_model_layers,
                layer_count=self.total_model_layers
            )
            return ShardingPipelinePlan(
                total_layers=self.total_model_layers,
                shards=[standalone],
                self_shard=standalone,
                is_first_stage=True,
                is_last_stage=True,
                next_node=None,
                prev_node=None
            )

        # Sort nodes consistently by node_id
        nodes = sorted(participating_nodes, key=lambda n: n["node_id"])
        total_vram = sum(max(1024, n.get("vram_mb", 4096)) for n in nodes)

        shards: List[LayerShard] = []
        current_layer = 0

        for i, node in enumerate(nodes):
            vram = max(1024, node.get("vram_mb", 4096))
            fraction = vram / total_vram

            if i == len(nodes) - 1:
                # Last node takes whatever layers remain
                layer_count = self.total_model_layers - current_layer
            else:
                layer_count = max(1, round(self.total_model_layers * fraction))
                layer_count = min(layer_count, self.total_model_layers - current_layer)

            start = current_layer
            end = current_layer + layer_count
            current_layer = end

            shards.append(LayerShard(
                node_id=node["node_id"],
                ip=node.get("ip", "127.0.0.1"),
                port=node.get("port", 50051),
                start_layer=start,
                end_layer=end,
                layer_count=layer_count
            ))

        # Identify self shard and pipeline neighbors
        self_shard = next((s for s in shards if s.node_id == self.self_node_id), shards[0])
        self_idx = shards.index(self_shard)

        is_first = (self_idx == 0)
        is_last = (self_idx == len(shards) - 1)

        prev_node = (shards[self_idx - 1].ip, shards[self_idx - 1].port) if not is_first else None
        next_node = (shards[self_idx + 1].ip, shards[self_idx + 1].port) if not is_last else None

        logger.info(
            f"Pipeline sharding plan configured across {len(shards)} nodes: "
            f"Self ({self.self_node_id}) assigned layers [{self_shard.start_layer}..{self_shard.end_layer}] "
            f"({self_shard.layer_count}/{self.total_model_layers} layers)"
        )

        return ShardingPipelinePlan(
            total_layers=self.total_model_layers,
            shards=shards,
            self_shard=self_shard,
            is_first_stage=is_first,
            is_last_stage=is_last,
            next_node=next_node,
            prev_node=prev_node
        )

    async def forward_pipeline_step(
        self,
        activation_input: bytes,
        plan: ShardingPipelinePlan,
        local_layer_forward_fn
    ) -> bytes:
        """
        Executes local pipeline layers and forwards intermediate activations to the next node.
        """
        # 1. Execute local layer transformations
        output_activation = await asyncio.to_thread(local_layer_forward_fn, activation_input)

        # 2. If this is the last pipeline stage, return final tensor
        if plan.is_last_stage or not plan.next_node:
            return output_activation

        # 3. Otherwise, stream activation tensor to next stage via async socket
        next_ip, next_port = plan.next_node
        reader, writer = await asyncio.open_connection(next_ip, next_port)
        try:
            writer.write(len(output_activation).to_bytes(4, byteorder="little"))
            writer.write(output_activation)
            await writer.drain()

            # Read downstream response
            raw_len = await reader.readexactly(4)
            res_len = int.from_bytes(raw_len, byteorder="little")
            final_res = await reader.readexactly(res_len)
            return final_res
        finally:
            writer.close()
            await writer.wait_closed()
