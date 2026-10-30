from pathlib import Path

path = Path(r"C:\Users\niko\Desktop\KroneForgeCode\Verticals\Code\Individual\App\frontend\src\App.svelte")
content = path.read_text(encoding="utf-8")

norm_content = content.replace("\r\n", "\n")

import_target = "import ZeroDaySandbox from './components/views/ZeroDaySandbox.svelte';"
import_replacement = """import ZeroDaySandbox from './components/views/ZeroDaySandbox.svelte';
  import TriModelDashboard from './components/views/TriModelDashboard.svelte';
  import McpRegistryExplorer from './components/views/McpRegistryExplorer.svelte';
  import VirtualStagingDrawer from './components/views/VirtualStagingDrawer.svelte';"""

view_target = """        {:else if $activeTab === 'red-team'}
          <ZeroDaySandbox />
        {/if}"""

view_replacement = """        {:else if $activeTab === 'red-team'}
          <ZeroDaySandbox />
        {:else if $activeTab === 'tri-model'}
          <TriModelDashboard />
        {:else if $activeTab === 'mcp-registry'}
          <McpRegistryExplorer />
        {:else if $activeTab === 'virtual-staging'}
          <VirtualStagingDrawer />
        {/if}"""

if import_target in norm_content and view_target in norm_content:
    norm_content = norm_content.replace(import_target, import_replacement, 1)
    norm_content = norm_content.replace(view_target, view_replacement, 1)
    path.write_text(norm_content, encoding="utf-8")
    print("SUCCESS: App.svelte patched with TriModelDashboard, McpRegistryExplorer, and VirtualStagingDrawer!")
else:
    print("ERROR: Targets not found in App.svelte")
