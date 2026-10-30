"""
Swarm Debate Interface for KroneForge Collaborative Intelligence.
Orchestrates live debates between distinct AI personas and streams conversation chunks.
"""

import asyncio
import logging
from typing import Any, AsyncGenerator, Dict, Optional

from krone.users.preferences import prefs_instance

logger = logging.getLogger(__name__)

MAX_TOPIC_LENGTH = 2048
MAX_PERSONA_LENGTH = 128


def _sanitize_string(val: str, max_length: int, field_name: str) -> str:
    cleaned = (val or "").strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    if len(cleaned) > max_length:
        return cleaned[:max_length]
    return cleaned


class SwarmDebateInterface:
    """
    Orchestrates a live debate between two distinct AI personas.
    Yields conversation chunks for real-time WebSocket streaming.
    """

    async def start_debate(
        self,
        topic: str,
        persona_a: str,
        persona_b: str,
        user_id: Optional[str] = "default",
    ) -> AsyncGenerator[Dict[str, Any], None]:
        from krone.models.local_llm import LocalSwarmLLM

        try:
            clean_topic = _sanitize_string(topic, MAX_TOPIC_LENGTH, "topic")
            clean_persona_a = _sanitize_string(persona_a, MAX_PERSONA_LENGTH, "persona_a")
            clean_persona_b = _sanitize_string(persona_b, MAX_PERSONA_LENGTH, "persona_b")
        except ValueError as e:
            logger.warning("Debate validation error: %s", e)
            yield {"speaker": "System", "message": f"Validation error: {e}"}
            return

        llm = LocalSwarmLLM.get_instance()

        target_user = user_id if (user_id and user_id.strip()) else "default"
        prefs = await prefs_instance.get_preference(target_user)
        rounds = int(prefs.get("debate_rounds", 2)) if prefs else 2
        rounds = max(1, min(rounds, 10))  # Bound between 1 and 10 rounds
        temperature = float(prefs.get("debate_temperature", 0.7)) if prefs else 0.7
        temperature = max(0.0, min(temperature, 2.0))
        timeout = float(prefs.get("inference_timeout", 30.0)) if prefs else 30.0
        timeout = max(5.0, min(timeout, 120.0))

        logger.info(
            "Initiating Council Debate for user '%s': '%s' vs '%s' on topic '%s' (Rounds: %d, Temp: %.2f)",
            target_user,
            clean_persona_a,
            clean_persona_b,
            clean_topic,
            rounds,
            temperature,
        )

        history_a = [
            {
                "role": "system",
                "content": f"You are {clean_persona_a}. Argue your perspective on the topic: '{clean_topic}' concisely in 1-2 sentences.",
            }
        ]
        history_b = [
            {
                "role": "system",
                "content": f"You are {clean_persona_b}. Read the argument and counter it strongly from your perspective in 1-2 sentences. The topic is '{clean_topic}'.",
            }
        ]

        last_message = clean_topic

        for r in range(rounds):
            try:
                history_a.append({"role": "user", "content": last_message if r > 0 else f"Begin your argument on '{clean_topic}'"})
                resp_a = await asyncio.wait_for(
                    asyncio.to_thread(llm.chat_completion, history_a, temperature=temperature),
                    timeout=timeout,
                )
                history_a.append({"role": "assistant", "content": resp_a})
                yield {"speaker": clean_persona_a, "message": resp_a}
                last_message = resp_a

                history_b.append({"role": "user", "content": last_message})
                resp_b = await asyncio.wait_for(
                    asyncio.to_thread(llm.chat_completion, history_b, temperature=temperature),
                    timeout=timeout,
                )
                history_b.append({"role": "assistant", "content": resp_b})
                yield {"speaker": clean_persona_b, "message": resp_b}
                last_message = resp_b

            except asyncio.TimeoutError:
                logger.warning("Debate round %d timed out after %.1f seconds", r + 1, timeout)
                yield {"speaker": "System", "message": "Inference timeout reached. The LLM backend is taking too long."}
                break
            except asyncio.CancelledError:
                logger.info("Debate session was cancelled by client")
                raise
            except Exception as e:
                logger.error("Error during debate round %d: %s", r + 1, e, exc_info=True)
                yield {"speaker": "System", "message": "Debate interrupted due to an internal error."}
                break

        yield {
            "speaker": "System",
            "message": "Debate concluded. User, please select the winning architectural approach.",
        }


debate_instance = SwarmDebateInterface()
