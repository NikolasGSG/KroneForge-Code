<script lang="ts">
  import { workflowMode, customModeModalOpen } from '../../lib/store';
  import type { WorkflowModeType, ModeState } from '../../lib/types/workflow';

  let current = $derived($workflowMode);

  async function setMode(mode: WorkflowModeType) {
    if (mode === 'custom') {
      customModeModalOpen.set(true);
      return;
    }

    try {
      const res = await fetch('http://127.0.0.1:8000/api/modes/switch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode }),
      });
      if (res.ok) {
        const data = await res.json();
        workflowMode.set(data.state);
      } else {
        // Fallback local update
        workflowMode.update((st) => ({
          ...st,
          current_mode: mode,
          is_read_only: mode === 'ask',
          requires_approval_for_writes: mode === 'manual',
          autonomous_tool_execution: mode === 'agent',
        }));
      }
    } catch (err) {
      console.warn('Switch mode fallback local:', err);
      workflowMode.update((st) => ({
        ...st,
        current_mode: mode,
        is_read_only: mode === 'ask',
        requires_approval_for_writes: mode === 'manual',
        autonomous_tool_execution: mode === 'agent',
      }));
    }
  }
</script>

<div class="mode-switcher-bar flex items-center rounded-lg border border-gray-800 bg-black/60 p-0.5 text-xs backdrop-blur-md shadow-inner">
  <!-- ASK MODE -->
  <button
    onclick={() => setMode('ask')}
    class="flex items-center gap-1.5 rounded-md px-2.5 py-1 font-medium transition-all {
      current.current_mode === 'ask'
        ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 shadow-[0_0_10px_rgba(6,182,212,0.2)]'
        : 'text-gray-400 hover:text-gray-200'
    }"
    title="Ask Mode: Read-Only exploration. Zero workspace mutation risk."
  >
    <span class="h-1.5 w-1.5 rounded-full {current.current_mode === 'ask' ? 'bg-cyan-400 animate-pulse' : 'bg-gray-600'}"></span>
    <span>Ask</span>
    {#if current.current_mode === 'ask'}
      <span class="rounded bg-cyan-950/60 px-1 py-0.2 text-[9px] text-cyan-300">Read-Only</span>
    {/if}
  </button>

  <!-- MANUAL MODE -->
  <button
    onclick={() => setMode('manual')}
    class="flex items-center gap-1.5 rounded-md px-2.5 py-1 font-medium transition-all {
      current.current_mode === 'manual'
        ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40 shadow-[0_0_10px_rgba(245,158,11,0.2)]'
        : 'text-gray-400 hover:text-gray-200'
    }"
    title="Manual Mode: Human-guided co-pilot. Every edit requires approval."
  >
    <span class="h-1.5 w-1.5 rounded-full {current.current_mode === 'manual' ? 'bg-amber-400 animate-pulse' : 'bg-gray-600'}"></span>
    <span>Manual</span>
    {#if current.current_mode === 'manual'}
      <span class="rounded bg-amber-950/60 px-1 py-0.2 text-[9px] text-amber-300">Approval</span>
    {/if}
  </button>

  <!-- AGENT MODE -->
  <button
    onclick={() => setMode('agent')}
    class="flex items-center gap-1.5 rounded-md px-2.5 py-1 font-medium transition-all {
      current.current_mode === 'agent'
        ? 'bg-purple-500/20 text-purple-300 border border-purple-500/40 shadow-[0_0_10px_rgba(168,85,247,0.2)]'
        : 'text-gray-400 hover:text-gray-200'
    }"
    title="Agent Mode: Autonomous solver with isolated compilers and self-healing loops."
  >
    <span class="h-1.5 w-1.5 rounded-full {current.current_mode === 'agent' ? 'bg-purple-400 animate-pulse' : 'bg-gray-600'}"></span>
    <span>Agent</span>
    {#if current.current_mode === 'agent'}
      <span class="rounded bg-purple-950/60 px-1 py-0.2 text-[9px] text-purple-300">Autonomous</span>
    {/if}
  </button>

  <!-- CUSTOM STUDIO -->
  <button
    onclick={() => setMode('custom')}
    class="flex items-center gap-1.5 rounded-md px-2 py-1 font-medium text-gray-400 hover:text-gray-200 hover:bg-gray-800/40 transition-all {
      current.current_mode === 'custom' ? 'text-indigo-300 bg-indigo-500/20 border border-indigo-500/40' : ''
    }"
    title="Custom Mode Studio: Configure specialized system prompts and tool whitelists."
  >
    <span>Custom Studio ⚙</span>
  </button>
</div>
