from pathlib import Path

path = Path(r"C:\Users\niko\Desktop\KroneForgeCode\Verticals\Code\Individual\App\frontend\src\components\chat\ChatView.svelte")
content = path.read_text(encoding="utf-8")
norm = content.replace("\r\n", "\n")

# Add showToast and requestConfirm to store import
norm = norm.replace(
    "import { chatSessions, currentSessionId, activeLogicGraph, globalWorkspace } from '../../lib/store';",
    "import { chatSessions, currentSessionId, activeLogicGraph, globalWorkspace, showToast, requestConfirm } from '../../lib/store';"
)

# Replace unlistenPromise with unlistenCouncil
norm = norm.replace("let unlistenPromise: Promise<UnlistenFn>;", "let unlistenCouncil: UnlistenFn | null = null;")

old_onmount = """  onMount(() => {
    if (!$currentSessionId || !$chatSessions.find(s => s.id === $currentSessionId)) {
      createNewSession();
    }

    unlistenPromise = listen('council-task-update', (event: any) => {"""

new_onmount = """  async function setupCouncilListener() {
    try {
      unlistenCouncil = await listen('council-task-update', (event: any) => {"""

norm = norm.replace(old_onmount, new_onmount)

old_cleanup = """      if (debateContainer) {
        setTimeout(() => {
          debateContainer.scrollTop = debateContainer.scrollHeight;
        }, 10);
      }
    });
  });

  onDestroy(() => {
    if (unlistenPromise) unlistenPromise.then(f => f());
  });"""

new_cleanup = """      if (debateContainer) {
        setTimeout(() => {
          debateContainer.scrollTop = debateContainer.scrollHeight;
        }, 10);
      }
    });
    } catch (e) {
      console.warn('Council listener setup deferred:', e);
    }
  }

  onMount(() => {
    if (!$currentSessionId || !$chatSessions.find(s => s.id === $currentSessionId)) {
      createNewSession();
    }
    setupCouncilListener();
  });

  onDestroy(() => {
    if (unlistenCouncil) {
      unlistenCouncil();
      unlistenCouncil = null;
    }
  });"""

norm = norm.replace(old_cleanup, new_cleanup)

# Replace clearMessages with confirmation
old_clear = """  function clearMessages() {
    updateCurrentSessionMessages([]);
  }"""

new_clear = """  async function clearMessages() {
    const confirmed = await requestConfirm({
      title: 'Clear Session Messages',
      message: 'Are you sure you want to clear messages in this chat session?',
      confirmLabel: 'Clear Messages',
      isDestructive: true
    });
    if (confirmed) {
      updateCurrentSessionMessages([]);
      showToast('Chat session cleared.', 'info');
    }
  }"""

norm = norm.replace(old_clear, new_clear)

path.write_text(norm, encoding="utf-8")
print("SUCCESS: ChatView.svelte patched with lifecycle cleanup and non-blocking confirm!")
