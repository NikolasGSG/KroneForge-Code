import logging
import asyncio
from typing import List, Dict, Any, Optional
from krone.shadow_graph.graph import ShadowGraph
from krone.orchestrator.ast_patcher import AstDiffPatcher
from llm import SohAegisWrapper

class RegressionShield:
    """
    The Regression Shield ensures that any AI-generated fix or refactor
    does not introduce regressions by autonomously generating and
    verifying test cases in a MicroVM sandbox.
    """
    def __init__(self, microvm_manager, llm_engine: SohAegisWrapper):
        self.logger = logging.getLogger("RegressionShield")
        self.vm = microvm_manager
        self.llm = llm_engine
        self.patcher = AstDiffPatcher()

    async def protect_symbol(self, file_path: str, symbol_name: str, new_code: str) -> bool:
        """
        Wraps a code change in a 'Shield' of autonomous tests.
        """
        self.logger.info(f"Activating Regression Shield for {symbol_name}...")

        # 1. Generate a suite of edge-case tests using the LLM
        tests = await self._generate_test_suite(file_path, symbol_name)

        # 2. Spawn a MicroVM for the original code (Baseline)
        baseline_passed = await self._verify_in_vm(file_path, tests, original=True)

        # 3. Apply the patch in a second MicroVM (Candidate)
        candidate_passed = await self._verify_in_vm(file_path, tests, patch=new_code, symbol=symbol_name)

        if baseline_passed and candidate_passed:
            self.logger.info("Regression Shield Verified: No regressions introduced.")
            return True

        self.logger.error("Regression Shield Triggered: Candidate code breaks existing logic.")
        return False

    async def _generate_test_suite(self, file_path: str, symbol_name: str) -> List[str]:
        """
        Uses the LLM to create a set of assertions that define the 'correct' behavior.
        """
        prompt = f"System: You are a Senior QA Engineer. Analyze the function {symbol_name} in {file_path}. Generate a set of Python test assertions (pytest style) that cover all edge cases and critical paths. Return ONLY the code.\nAI:"

        chunks = []
        for chunk in self.llm.stream_generate(prompt):
            chunks.append(chunk)
        return ["".join(chunks)] # Simplified: return as a list of test files/snippets

    async def _verify_in_vm(self, file_path: str, tests: List[str], original=False, patch=None, symbol=None) -> bool:
        """
        Pipes the pytest execution directly into the Firecracker microVM 
        to prevent malicious test execution on the host OS.
        """
        import os
        import asyncio
        from krone.council.firecracker import FirecrackerSandbox
        from config import settings
        
        self.logger.info(f"Running test suite for {'baseline' if original else 'candidate'} verification in MicroVM...")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                target_code = f.read()
                
            if not original and patch and symbol:
                target_code = target_code + "\n\n# Patch Applied\n" + patch
                
            sandbox = FirecrackerSandbox(
                vm_id="pytest-sandbox", 
                kernel_image_path=getattr(settings, 'FIRECRACKER_KERNEL_PATH', '/var/lib/firecracker/vmlinux'), 
                rootfs_path=getattr(settings, 'FIRECRACKER_ROOTFS_PATH', '/var/lib/firecracker/rootfs.ext4')
            )
            
            await asyncio.to_thread(sandbox.start_vm)
            
            # We bundle the target module and the tests into a single script to execute in the VM
            test_script = (
                "import sys\n"
                "import pytest\n"
                "with open('target_module.py', 'w') as f:\n"
                "    f.write('''" + target_code.replace("'''", "\\'\\'\\'") + "''')\n"
                "with open('test_target.py', 'w') as f:\n"
                "    f.write('import target_module\\n')\n"
            )
            for t in tests:
                t_escaped = t.replace("'''", r"\'\'\'")
                test_script += f"    f.write('''{t_escaped}''')\n"
                test_script += "    f.write('\\n')\n"
            
            test_script += "sys.exit(pytest.main(['test_target.py']))\n"
            
            result = await asyncio.wait_for(
                asyncio.to_thread(sandbox.execute_python, test_script),
                timeout=settings.SANDBOX_TIMEOUT_SEC
            )
            
            await asyncio.to_thread(sandbox.stop_vm)
            
            if "Sandbox execution failed" in result or "Error" in result:
                self.logger.warning(f"Test failed in MicroVM. Output: {result[:500]}")
                return False
            return True
                
        except asyncio.TimeoutError:
            self.logger.error("MicroVM test execution timed out.")
            try:
                await asyncio.to_thread(sandbox.stop_vm)
            except Exception:
                pass
            return False
        except Exception as e:
            self.logger.error(f"MicroVM Verification error: {e}")
            return False
