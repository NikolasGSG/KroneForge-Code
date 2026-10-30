import logging
from typing import Dict, List, Any

logger = logging.getLogger(__name__)

class ShadowGraphVisualizer:
    """
    The 'Living Mind Map' (Visual Knowledge Graph).
    Provides data to render a fully interactive, 3D visual map of the codebase/knowledge base.
    """
    def __init__(self):
        pass

    def get_graph_data(self) -> Dict[str, List[Dict[str, Any]]]:
        """
        Returns nodes and edges representing the codebase constellation.
        In a full implementation, this extracts RAG clusters and LSP dependency trees.
        """
        try:
            logger.info("Generating ShadowGraph visualizer payload via AST codebase parsing.")
            import os
            import ast
            import sys
            
            # Use settings to find workspace root
            sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
            from config import settings
            
            base_dir = os.path.join(settings.WORKSPACE_ROOT, "Verticals/Code/Individual/App", "core")
            if not os.path.exists(base_dir):
                base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                
            nodes = []
            edges = []
            
            file_map = set()
            
            # Step 1: Discover files (nodes)
            for root, _, files in os.walk(base_dir):
                for file in files:
                    if file.endswith('.py'):
                        path = os.path.join(root, file)
                        rel_path = os.path.relpath(path, base_dir)
                        file_map.add(rel_path)
                        
                        group = "core"
                        if "security" in rel_path: group = "security"
                        elif "rag" in rel_path: group = "rag"
                        elif "orchestrator" in rel_path: group = "orchestrator"
                        elif "tools" in rel_path: group = "tools"
                        
                        nodes.append({
                            "id": rel_path,
                            "group": group,
                            "complexity": os.path.getsize(path) / 10000.0, # Simple size heuristic
                            "intent": "Python Module"
                        })
                        
            # Step 2: Parse AST for imports (edges)
            for root, _, files in os.walk(base_dir):
                for file in files:
                    if file.endswith('.py'):
                        path = os.path.join(root, file)
                        rel_source = os.path.relpath(path, base_dir)
                        try:
                            with open(path, 'r', encoding='utf-8') as f:
                                tree = ast.parse(f.read(), filename=path)
                                
                            for node in ast.walk(tree):
                                if isinstance(node, ast.Import):
                                    for alias in node.names:
                                        # Simple heuristic: if import matches a known file path
                                        target = alias.name.replace('.', os.sep) + '.py'
                                        if target in file_map:
                                            edges.append({"source": rel_source, "target": target, "type": "imports"})
                                elif isinstance(node, ast.ImportFrom):
                                    if node.module:
                                        target = node.module.replace('.', os.sep) + '.py'
                                        if target in file_map:
                                            edges.append({"source": rel_source, "target": target, "type": "imports"})
                        except Exception:
                            pass # Skip syntax errors during live edit
            
            return {
                "nodes": nodes,
                "edges": edges
            }
        except Exception as e:
            logger.error(f"Failed to generate graph data: {e}")
            return {"nodes": [], "edges": []}

visualizer_instance = ShadowGraphVisualizer()
