import concurrent.futures
from krone.reasoning.engine import KroneEngine

class ParallelSwarmCoordinator:
    """
    Executes tasks speculatively by spawning multiple 
    agents in parallel to explore different architectural paths.
    """
    def __init__(self, target_directory: str, stream_callback=None):
        self.target_directory = target_directory
        self.stream_callback = stream_callback

    def _execute_path(self, strategy_name: str, system_prompt: str, user_prompt: str) -> dict:
        if self.stream_callback:
            self.stream_callback({
                "status_message": f"Speculative Path [{strategy_name}] started...",
                "progress_percent": 10,
                "is_completed": False
            })
            
        engine = KroneEngine(self.target_directory)
        # Disable internal streaming for speculative paths to avoid UI spam,
        # or we just collect the final result.
        result = engine.run(system_prompt, user_prompt)
        return {"strategy": strategy_name, "result": result}

    def execute_multi_verse(self, task: str) -> str:
        strategies = [
            {
                "name": "Aggressive Refactor",
                "prompt": "You are a Coder. Implement the requested task by aggressively refactoring surrounding code for maximum performance."
            },
            {
                "name": "Minimal Patch",
                "prompt": "You are a Coder. Implement the requested task using the absolute minimum lines of code possible. Do not touch unrelated systems."
            },
            {
                "name": "Standard Implementation",
                "prompt": "You are a Coder. Implement the requested task following standard software engineering practices."
            }
        ]

        if self.stream_callback:
            self.stream_callback({
                "status_message": "Spawning 3 parallel Coders for Speculative Execution...",
                "progress_percent": 20,
                "is_completed": False
            })

        results = []
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=3)
        try:
            future_to_strat = {
                executor.submit(self._execute_path, strat["name"], strat["prompt"], task): strat
                for strat in strategies
            }
            for future in concurrent.futures.as_completed(future_to_strat):
                strat = future_to_strat[future]
                try:
                    result = future.result(timeout=120)  # 2 minute absolute max per speculative branch
                    results.append(result)
                except concurrent.futures.TimeoutError:
                    results.append({"strategy": strat["name"], "result": f"Error: Branch timed out after 120s."})
                except Exception as e:
                    results.append({"strategy": strat["name"], "result": f"Error: Branch crashed with {e}"})
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        if self.stream_callback:
            self.stream_callback({
                "status_message": "Parallel Coders finished. Critic is evaluating...",
                "progress_percent": 75,
                "is_completed": False
            })

        # Critic evaluates
        critic_prompt = (
            "You are the Critic. You have received 3 different implementations for the following task.\n"
            f"TASK: {task}\n\n"
            "Review all 3 approaches below and output ONLY the best code from the winner.\n"
        )
        for r in results:
            critic_prompt += f"\n--- {r['strategy']} ---\n{r['result']}\n"

        critic_engine = KroneEngine(self.target_directory)
        final_winner = critic_engine.run(critic_prompt, "Select and output the winning implementation.")
        
        return final_winner
