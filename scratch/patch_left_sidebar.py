from pathlib import Path

path = Path(r"C:\Users\niko\Desktop\KroneForgeCode\Verticals\Code\Individual\App\frontend\src\components\layout\LeftSidebar.svelte")
content = path.read_text(encoding="utf-8")

old_text = """    {
      title: 'DEVELOPMENT',
      items: [
        { id: 'chat', icon: 'message-square', label: 'Code Assistant' },
        { id: 'sandbox', icon: 'code', label: 'Live Sandbox' },
        { id: 'logic-builder', icon: 'logic-builder', label: 'Logic Builder' },
        { id: 'file-graph', icon: 'folder', label: 'Codebase Graph' },
      ]
    },
    {
      title: 'SYSTEM CONTROL',
      items: [
        { id: 'marketplace', icon: 'cpu', label: 'Agent Registry' },
        { id: 'hardware', icon: 'zap', label: 'Hardware Engine' },
        { id: 'settings', icon: 'settings', label: 'Settings' },
        { id: 'help', icon: 'help-circle', label: 'Help & Docs' }
      ]
    }"""

new_text = """    {
      title: 'DEVELOPMENT',
      items: [
        { id: 'chat', icon: 'message-square', label: 'Code Assistant' },
        { id: 'virtual-staging', icon: 'git', label: 'Virtual Staging & Bugbot', badge: 'NEXT-GEN', color: 'text-purple-400' },
        { id: 'mcp-registry', icon: 'plugin', label: '10X MCP Registry (63 Tools)', badge: '63 TOOLS', color: 'text-cyan-400' },
        { id: 'sandbox', icon: 'code', label: 'Live Sandbox' },
        { id: 'logic-builder', icon: 'logic-builder', label: 'Logic Builder' },
        { id: 'file-graph', icon: 'folder', label: 'Codebase Graph' },
      ]
    },
    {
      title: 'SYSTEM CONTROL',
      items: [
        { id: 'tri-model', icon: 'cpu', label: 'Tri-Model Router & Arbitrage', badge: '50% OFF', color: 'text-emerald-400' },
        { id: 'marketplace', icon: 'cpu', label: 'Agent Registry' },
        { id: 'hardware', icon: 'zap', label: 'Hardware Engine' },
        { id: 'settings', icon: 'settings', label: 'Settings' },
        { id: 'help', icon: 'help-circle', label: 'Help & Docs' }
      ]
    }"""

# Normalise line endings for replacement
norm_content = content.replace("\r\n", "\n")
norm_old = old_text.replace("\r\n", "\n")
norm_new = new_text.replace("\r\n", "\n")

if norm_old in norm_content:
    updated = norm_content.replace(norm_old, norm_new)
    path.write_text(updated, encoding="utf-8")
    print("SUCCESS: LeftSidebar.svelte updated with next-gen tabs!")
else:
    print("ERROR: old_text not found in LeftSidebar.svelte")
