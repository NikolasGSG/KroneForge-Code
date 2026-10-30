from krone.models.local_llm import LocalSwarmLLM

class SemanticCompressor:
    """
    Takes massive, sprawling context windows (like full multi-file codebases 
    or lengthy agent debate logs) and compresses them into dense, bulleted 
    semantic representations. This drastically reduces token usage and prevents 
    the LLM's attention mechanism from degrading over long contexts.
    """
    def __init__(self):
        self.llm = LocalSwarmLLM.get_instance()

    def compress_context(self, raw_context: str, target_focus: str) -> str:
        """
        Compresses the raw_context, retaining ONLY the information critical to 
        the target_focus.
        """
        if len(raw_context) < 1000:
            return raw_context # Not worth compressing

        prompt = (
            f"You are a master of context distillation. Below is a raw, sprawling context.\n"
            f"Your goal is to compress it into a dense, highly factual bulleted list.\n"
            f"You MUST relentlessly discard any information that is NOT directly relevant to the following focus.\n\n"
            f"FOCUS: {target_focus}\n\n"
            f"RAW CONTEXT:\n{raw_context}\n\n"
            f"COMPRESSED OUTPUT:"
        )

        messages = [
            {"role": "user", "content": prompt}
        ]

        print(f"[Semantic Compressor] Compressing {len(raw_context)} chars focusing on: '{target_focus}'")
        compressed = self.llm.chat_completion(messages, temperature=0.1)
        print(f"[Semantic Compressor] Compressed to {len(compressed)} chars.")
        return compressed

if __name__ == "__main__":
    compressor = SemanticCompressor()
    result = compressor.compress_context("Agent A said this long thing. Agent B said this other long thing.", "What was the final decision?")
    print(result)


