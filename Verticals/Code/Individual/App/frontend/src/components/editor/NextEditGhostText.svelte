<script lang="ts">
  import { onMount } from 'svelte';
  import type { NextEditPrediction } from '../../lib/types/workflow';
  import { invoke } from '@tauri-apps/api/core';

  let {
    prediction = null,
    onAccept = (text: string) => {},
    onDismiss = () => {},
    onJump = (file: string, line: number) => {},
  }: {
    prediction?: NextEditPrediction | null;
    onAccept?: (text: string) => void;
    onDismiss?: () => void;
    onJump?: (file: string, line: number) => void;
  } = $props();

  function handleKeydown(e: KeyboardEvent) {
    if (!prediction || prediction.suppressed) return;

    if (e.key === 'Tab') {
      e.preventDefault();
      handleAccept();
    } else if (e.key === 'Escape' || (e.altKey && (e.key === 'j' || e.key === 'J'))) {
      e.preventDefault();
      handleDismiss();
    }
  }

  async function handleAccept() {
    if (!prediction) return;

    if (prediction.tab_to_jump?.should_jump) {
      onJump(prediction.tab_to_jump.target_file, prediction.tab_to_jump.target_line);
    } else {
      onAccept(prediction.suggested_text);
    }

    try {
      await invoke('compute_kept_rate_ipc', {
        suggested: prediction.suggested_text,
        accepted: prediction.suggested_text,
      });
    } catch (err) {
      console.warn('Tauri kept-rate IPC telemetry:', err);
    }
  }

  function handleDismiss() {
    onDismiss();
  }
</script>

<svelte:window onkeydown={handleKeydown} />

{#if prediction && !prediction.suppressed}
  <div class="next-edit-container relative inline-block font-mono">
    <!-- Inline Ghost Text Display -->
    {#if prediction.suggested_text}
      <span class="ghost-text opacity-50 italic text-purple-300 pointer-events-none select-none">
        {prediction.suggested_text}
      </span>
    {/if}

    <!-- Tab-to-Jump Navigation Floating Badge -->
    {#if prediction.tab_to_jump?.should_jump}
      <div
        class="tab-to-jump-pill ml-3 inline-flex items-center gap-1.5 rounded-full border border-purple-500/50 bg-purple-950/80 px-2.5 py-0.5 text-[11px] font-sans font-medium text-purple-200 shadow-[0_0_12px_rgba(168,85,247,0.3)] backdrop-blur-md cursor-pointer hover:border-cyan-400 hover:text-cyan-200 transition-all animate-bounce"
        onclick={handleAccept}
        role="button"
        tabindex="0"
        onkeydown={(e) => e.key === 'Enter' && handleAccept()}
      >
        <span class="rounded bg-black/40 px-1 py-0.2 text-[9px] font-mono text-cyan-300">Tab ⇥</span>
        <span>{prediction.tab_to_jump.indicator_label}</span>
      </div>
    {/if}
  </div>
{/if}
