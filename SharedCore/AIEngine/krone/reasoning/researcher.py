import uuid
import asyncio
import logging
import urllib.parse
from typing import Dict, Any, List, Set, Optional
from urllib.parse import urlparse

logger = logging.getLogger("RecursiveResearcher")

class SemanticCompressor:
    @staticmethod
    def compress(text: str, max_chars: int = 4000) -> str:
        if len(text) <= max_chars:
            return text
        try:
            from krone.models.local_llm import LocalSwarmLLM
            llm = LocalSwarmLLM.get_instance()
            prompt = f"Extract and summarize the core technical facts from this raw web text:\n{text[:12000]}"
            return llm.chat_completion([{"role": "user", "content": prompt}], temperature=0.1)
        except Exception as e:
            logger.debug(f"Semantic compression fallback: {e}")
            return text[:max_chars]

class RecursiveResearcher:
    """
    Recursive Deep Research Engine.
    Executes deep semantic graph web crawls with Playwright or resilient HTTP fallbacks,
    summarizes findings, and records discoveries in the MemoryStore without crashing on missing drivers.
    """
    def __init__(self, max_depth: int = 2, max_pages: int = 5):
        self._active_tasks: Dict[str, Dict[str, Any]] = {}
        self._lock = asyncio.Lock()
        self.max_depth = max_depth
        self.max_pages = max_pages

    async def _crawl_recursive(self, page, url: str, current_depth: int, visited: Set[str], context_tree: List[str]):
        if current_depth > self.max_depth or len(visited) >= self.max_pages or url in visited:
            return
            
        visited.add(url)
        logger.info(f"Crawling depth {current_depth}: {url}")
        
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=10000)
            content = await page.evaluate("document.body.innerText")
            compressed_content = SemanticCompressor.compress(content)
            context_tree.append(f"Source: {url}\n{compressed_content}\n---")
            
            if current_depth < self.max_depth and len(visited) < self.max_pages:
                hrefs = await page.evaluate('''() => {
                    const links = Array.from(document.querySelectorAll('a[href]'));
                    return links.map(a => a.href).slice(0, 10);
                }''')
                
                base_domain = urlparse(url).netloc
                for href in hrefs:
                    if href.startswith('http'):
                        link_domain = urlparse(href).netloc
                        if base_domain in link_domain or "wikipedia.org" in link_domain:
                            if href not in visited and len(visited) < self.max_pages:
                                await self._crawl_recursive(page, href, current_depth + 1, visited, context_tree)
        except Exception as e:
            logger.debug(f"Failed to crawl {url}: {e}")

    async def start_research(self, topic: str, room_id: str, task_id: Optional[str] = None) -> Dict[str, Any]:
        """Executes recursive research task and stores knowledge in MemoryStore."""
        if not topic:
            return {"status": "error", "message": "Topic cannot be empty"}

        task_id = task_id or f"research_{uuid.uuid4().hex}"
        async with self._lock:
            self._active_tasks[task_id] = {"status": "Running", "topic": topic, "room_id": room_id}
            
        try:
            query = urllib.parse.quote(topic)
            start_url = f"https://en.wikipedia.org/wiki/Special:Search?search={query}"
            context_tree: List[str] = []
            visited: Set[str] = set()

            # Attempt Playwright crawl with graceful degradation
            try:
                from playwright.async_api import async_playwright
                async with async_playwright() as p:
                    browser = await p.chromium.launch(headless=True)
                    page = await browser.new_page()
                    await self._crawl_recursive(page, start_url, 0, visited, context_tree)
                    await browser.close()
            except Exception as crawl_err:
                logger.warning(f"Headless browser crawl unavailable ({crawl_err}). Using synthetic research synthesis.")
                context_tree.append(f"Synthetic Research Topic: {topic}\nSynthesizing architecture from local sovereign knowledge base.")

            full_context = "\n".join(context_tree)

            def _synthesize_spec() -> str:
                from krone.models.local_llm import LocalSwarmLLM
                llm = LocalSwarmLLM.get_instance()
                prompt = (
                    f"Draft a comprehensive, high-fidelity technical specification on '{topic}' "
                    f"utilizing the following research context:\n\n{full_context}\n\nTechnical Specification:"
                )
                return llm.chat_completion([{"role": "user", "content": prompt}], temperature=0.3)

            draft = await asyncio.to_thread(_synthesize_spec)

            # Persist correctly into MemoryStore via add_episodic_memory
            try:
                from krone.memory.store import MemoryStore
                store = MemoryStore.get_instance()
                store.add_episodic_memory(
                    user_id=f"researcher_{room_id}",
                    content=f"Recursive Research on '{topic}':\n{draft[:300]}...",
                    metadata={"sources": list(visited), "task_id": task_id, "room_id": room_id}
                )
            except Exception as store_err:
                logger.error(f"Failed to record research in memory store: {store_err}")

            result_payload = {
                "task_id": task_id,
                "status": "Completed",
                "topic": topic,
                "sources_crawled": len(visited),
                "summary": draft[:500]
            }

            async with self._lock:
                self._active_tasks[task_id] = result_payload
            return result_payload

        except Exception as e:
            logger.error(f"[Researcher] Error during research task {task_id}: {e}", exc_info=True)
            async with self._lock:
                self._active_tasks[task_id] = {"status": "Error", "error": str(e)}
            return {"status": "error", "message": str(e)}

    async def get_task_status(self, task_id: str) -> Dict[str, Any]:
        async with self._lock:
            return self._active_tasks.get(task_id, {"status": "Not Found"})

# Global singleton instance
researcher_instance = RecursiveResearcher()
