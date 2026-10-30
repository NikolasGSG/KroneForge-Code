import math
import asyncio
import logging
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional

logger = logging.getLogger("FlashDecoding")

@dataclass
class PartialChunkResult:
    chunk_id: int
    acc_out: List[float] # length = head_dim
    max_score: float
    sum_exp: float

class FlashDecodingOrchestrator:
    """
    KroneForge v2.0 FlashDecoding Generation Engine (Feature 28).
    Parallelizes single-token decoding across partitioned KV-cache chunks,
    eliminating memory bandwidth bottlenecks for long 16k–64k sequence lengths.
    """

    def __init__(self, chunk_size: int = 512):
        self.chunk_size = chunk_size

    async def compute_decode_attention(
        self,
        q_vector: List[float],      # shape: [head_dim]
        k_cache: List[List[float]], # shape: [seq_len, head_dim]
        v_cache: List[List[float]], # shape: [seq_len, head_dim]
        head_dim: int,
        scale: Optional[float] = None
    ) -> List[float]:
        """
        Asynchronously executes split-K FlashDecoding across parallel worker chunks,
        reducing partial states via global Log-Sum-Exp.
        """
        seq_len = len(k_cache)
        if seq_len == 0 or len(v_cache) == 0:
            return [0.0] * head_dim

        softmax_scale = scale if scale is not None else (1.0 / math.sqrt(head_dim))

        # 1. Partition KV-cache into chunks of size self.chunk_size
        num_chunks = (seq_len + self.chunk_size - 1) // self.chunk_size
        chunk_tasks = []

        loop = asyncio.get_running_loop()
        for c in range(num_chunks):
            start = c * self.chunk_size
            end = min(seq_len, start + self.chunk_size)
            k_chunk = k_cache[start:end]
            v_chunk = v_cache[start:end]

            chunk_tasks.append(
                loop.run_in_executor(
                    None,
                    self._compute_chunk_partial,
                    c,
                    q_vector,
                    k_chunk,
                    v_chunk,
                    head_dim,
                    softmax_scale
                )
            )

        # 2. Await parallel chunk evaluations
        chunk_results: List[PartialChunkResult] = await asyncio.gather(*chunk_tasks)

        # 3. Perform final FlashDecoding reduction across all partial chunks
        return self._reduce_chunks(chunk_results, head_dim)

    def _compute_chunk_partial(
        self,
        chunk_id: int,
        q_vec: List[float],
        k_chunk: List[List[float]],
        v_chunk: List[List[float]],
        head_dim: int,
        scale: float
    ) -> PartialChunkResult:
        """Evaluates dot-product attention scores within a single KV chunk."""
        chunk_len = len(k_chunk)
        if chunk_len == 0:
            return PartialChunkResult(chunk_id, [0.0] * head_dim, -1e9, 0.0)

        scores = []
        local_max = -1e9

        for j in range(chunk_len):
            k_vec = k_chunk[j]
            dot = sum(q_vec[d] * k_vec[d] for d in range(head_dim)) * scale
            scores.append(dot)
            if dot > local_max:
                local_max = dot

        # Softmax exponentials and accumulator
        sum_exp = 0.0
        acc_out = [0.0] * head_dim

        for j in range(chunk_len):
            p = math.exp(scores[j] - local_max)
            sum_exp += p
            v_vec = v_chunk[j]
            for d in range(head_dim):
                acc_out[d] += p * v_vec[d]

        return PartialChunkResult(
            chunk_id=chunk_id,
            acc_out=acc_out,
            max_score=local_max,
            sum_exp=sum_exp
        )

    def _reduce_chunks(
        self,
        chunks: List[PartialChunkResult],
        head_dim: int
    ) -> List[float]:
        """Reduces partial chunk outputs via global log-sum-exp normalization."""
        valid_chunks = [c for c in chunks if c.sum_exp > 0.0 and c.max_score > -1e8]
        if not valid_chunks:
            return [0.0] * head_dim

        # 1. Global max score across all chunks
        global_max = max(c.max_score for c in valid_chunks)

        # 2. Rescaled global denominator
        global_sum = 0.0
        final_out = [0.0] * head_dim

        for c in valid_chunks:
            exp_factor = math.exp(c.max_score - global_max)
            global_sum += c.sum_exp * exp_factor

            for d in range(head_dim):
                final_out[d] += c.acc_out[d] * exp_factor

        # 3. Final normalization by 1 / global_sum
        inv_sum = 1.0 / max(1e-9, global_sum)
        return [val * inv_sum for val in final_out]
