from pathlib import Path

path = Path(r"C:\Users\niko\Desktop\KroneForgeCode\Verticals\Code\Individual\App\frontend\src\App.svelte")
content = path.read_text(encoding="utf-8")
norm = content.replace("\r\n", "\n")

target_import = "import CustomModeStudioModal from './components/workflow/CustomModeStudioModal.svelte';"
replacement_import = """import CustomModeStudioModal from './components/workflow/CustomModeStudioModal.svelte';
  import ToastNotificationManager from './components/layout/ToastNotificationManager.svelte';"""

target_bottom = """  {#if !$kroneFirstRunCompleted}
    <FirstRunOverlay />
  {/if}
  <CustomModeStudioModal />
</main>"""

replacement_bottom = """  {#if !$kroneFirstRunCompleted}
    <FirstRunOverlay />
  {/if}
  <CustomModeStudioModal />
  <ToastNotificationManager />
</main>"""

if target_import in norm and target_bottom in norm:
    norm = norm.replace(target_import, replacement_import)
    norm = norm.replace(target_bottom, replacement_bottom)
    path.write_text(norm, encoding="utf-8")
    print("SUCCESS: App.svelte patched with ToastNotificationManager!")
else:
    print("ERROR: Target strings not found in App.svelte")
