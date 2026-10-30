import asyncio
import sys
import os
from typing import Dict, Any, Callable, Awaitable
from krone.rag.hyde import HydeEngine
from krone.orchestrator.council import DeliberationCouncil
from krone.orchestrator.ast_patcher import AstDiffPatcher

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from config import settings

class AutonomousSubAgent:
    def __init__(self, role: str, instruction: str):
        self.role = role
        self.instruction = instruction
        
    async def execute(self, context: str, callback: Callable[[str, str], Awaitable[None]]) -> str:
        await callback(self.role, f"[{self.role}] Initializing sequence. Analyzing context...")
        await callback(self.role, f"[{self.role}] Processing '{self.instruction}' against context.")
        
        from krone.models.local_llm import LocalSwarmLLM
        llm = LocalSwarmLLM.get_instance()
        
        messages = [
            {"role": "system", "content": f"You are the {self.role}. Your instruction is: {self.instruction}"},
            {"role": "user", "content": f"Context:\n{context[:2000]}\n\nGenerate your implementation/analysis based on the context."}
        ]
        result_text = llm.chat_completion(messages, temperature=0.4)
        
        await callback(self.role, f"[{self.role}] Task complete. Yielding output.")
        return result_text

class kronePipeline:
    """
    The Master Entrypoint for the AI Backend.
    Orchestrates the entire flow: RAG -> Dynamic Council Spawning -> Sandbox Verification -> AST Patch.
    """
    def __init__(self):
        self.hyde = HydeEngine()
        self.council = DeliberationCouncil()
        self.patcher = AstDiffPatcher()

    async def run_dynamic(self, goal: str, target_file: str, emit_event: Callable[[str, str], Awaitable[None]]) -> Dict[str, Any]:
        """
        Executes the end-to-end intelligence loop dynamically spawning sub-agents.
        emit_event(sender_name, message) is an async callback.
        """
        await emit_event("System", f"Starting Council Pipeline for: {goal}")
        
        # 1. RAG Context Enrichment via HyDE
        await emit_event("System", "Expanding knowledge context via HyDE...")
        rag_context = self.hyde.retrieve_with_hyde(goal)
        enriched_goal = f"{goal}\n\nRelevant Context retrieved:\n{rag_context}"
        
        # 2. Dynamically determine required agents based on goal length/keywords
        await emit_event("System", "Analyzing task complexity to spawn sub-agents...")
        agents_to_spawn = [
            AutonomousSubAgent("Architect", "Draft the high level structure"),
            AutonomousSubAgent("Senior Coder", "Implement the core logic securely")
        ]
        
        if "test" in goal.lower() or "verify" in goal.lower():
            agents_to_spawn.append(AutonomousSubAgent("QA Tester", "Generate comprehensive test coverage"))
        if "optimize" in goal.lower() or "fast" in goal.lower():
            agents_to_spawn.append(AutonomousSubAgent("Performance Engineer", "Profile and optimize memory/cpu usage"))
            
        await emit_event("System", f"Spawned {len(agents_to_spawn)} sub-agents: {', '.join([a.role for a in agents_to_spawn])}")
        
        # 3. Execute Sub-Agents concurrently (Autonomous Council behavior)
        tasks = [agent.execute(enriched_goal, emit_event) for agent in agents_to_spawn]
        agent_outputs = await asyncio.gather(*tasks)
        
        # Combine outputs for the council
        combined_draft = "\n\n".join(agent_outputs)
        
        # 4. Multi-Agent Council Deliberation Council Reviews the Output
        await emit_event("Council", "Reviewing combined output from sub-agents...")
        final_code = self.council.resolve_task(f"{enriched_goal}\n\nDrafts:\n{combined_draft}")
        
        # 5. Surgical Code Injection
        await emit_event("System", f"Council reached consensus. Patching {target_file} via AST Patcher...")
        
        backup_code = ""
        try:
            with open(target_file, "r", encoding="utf-8") as f:
                backup_code = f.read()
                
            success = self.patcher.apply_patch(target_file, "target_function", final_code)
            
            if success:
                 await emit_event("System", f"Pipeline completed successfully. Code patched in {target_file}.")
            else:
                 await emit_event("System", "Pipeline AST patching returned false. Restoring backup...")
                 with open(target_file, "w", encoding="utf-8") as f:
                     f.write(backup_code)
        except Exception as e:
            await emit_event("System", f"AST Patcher crashed: {e}. Executing rollback...")
            success = False
            if backup_code:
                with open(target_file, "w", encoding="utf-8") as f:
                    f.write(backup_code)
             
        return {
            "status": "success" if success else "failed",
            "final_code": final_code,
            "patched_file": target_file
        }


