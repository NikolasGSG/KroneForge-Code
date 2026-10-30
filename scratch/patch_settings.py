from pathlib import Path

path = Path(r"C:\Users\niko\Desktop\KroneForgeCode\Verticals\Code\Individual\App\frontend\src\components\views\GlobalSettings.svelte")
content = path.read_text(encoding="utf-8")
norm = content.replace("\r\n", "\n")

# Replace icon import
norm = norm.replace('import Icon from "krone-ui/components/Icon.svelte";', 'import Icon from "../icons/Icon.svelte";')

# Replace store import
norm = norm.replace(
    "import { chatSessions, currentSessionId, kroneFirstRunCompleted } from '../../lib/store';",
    "import { chatSessions, currentSessionId, kroneFirstRunCompleted, requestConfirm, showToast } from '../../lib/store';"
)

old_funcs = """  function clearMemory() {
    if (confirm('Are you sure you want to clear all conversation history? This cannot be undone.')) {
      $chatSessions = [];
      $currentSessionId = '';
      if (deleteTrainingContext) {
        invoke('purge_training_context').catch(e => {
          console.warn("Notice: purge_training_context not available or failed:", e);
        });
      }
    }
  }

  function rerunInitialSetup() {
    if (confirm('Are you sure you want to re-run the initial hardware and model setup?')) {
      $kroneFirstRunCompleted = false;
    }
  }"""

new_funcs = """  async function clearMemory() {
    const confirmed = await requestConfirm({
      title: 'Clear Conversation History',
      message: 'Are you sure you want to clear all conversation history and active session state? This operation cannot be undone.',
      confirmLabel: 'Clear All Sessions',
      isDestructive: true
    });
    if (confirmed) {
      $chatSessions = [];
      $currentSessionId = '';
      if (deleteTrainingContext) {
        invoke('purge_training_context').catch(e => {
          console.warn("Notice: purge_training_context not available or failed:", e);
        });
      }
      showToast('All conversation sessions cleared.', 'info', 'History Cleared');
    }
  }

  async function rerunInitialSetup() {
    const confirmed = await requestConfirm({
      title: 'Re-run Initial Setup',
      message: 'Are you sure you want to re-run the initial hardware profiler and model setup wizard?',
      confirmLabel: 'Re-run Setup',
      isDestructive: false
    });
    if (confirmed) {
      $kroneFirstRunCompleted = false;
      showToast('Setup overlay activated.', 'info');
    }
  }"""

if old_funcs in norm:
    norm = norm.replace(old_funcs, new_funcs)
    path.write_text(norm, encoding="utf-8")
    print("SUCCESS: GlobalSettings.svelte upgraded with non-blocking requestConfirm!")
else:
    print("ERROR: old_funcs not found")
