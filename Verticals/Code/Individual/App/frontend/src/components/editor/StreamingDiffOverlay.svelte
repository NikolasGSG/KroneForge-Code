<script lang="ts">
  import { onMount } from 'svelte';
  import type { StreamingDiffFrame, DiffHunk, DiffLine } from '../../lib/types/workflow';
  import { invoke } from '@tauri-apps/api/core';

  let {
    frame = null,
    filePath = '',
    onAccept = (hunkIndex: number) => {},
    onReject = (hunkIndex: number) => {},
    onAcceptAll = () => {},
    onRejectAll = () => {},
  }: {
    frame?: StreamingDiffFrame | null;
    filePath?: string;
    onAccept?: (hunkIndex: number) => void;
    onReject?: (hunkIndex: number) => void;
    onAcceptAll?: () => void;
    onRejectAll?: () => void;
  } = $props();

  let activeHunkIndex = $state(0);

  function handleKeydown(e: KeyboardEvent) {
    if (e.altKey && (e.key === 'k' || e.key === 'K')) {
      e.preventDefault();
      handleAccept(activeHunkIndex);
    } else if (e.altKey && (e.key === 'j' || e.key === 'J')) {
      e.preventDefault();
      handleReject(activeHunkIndex);
    }
  }

  async function handleAccept(index: number) {
    onAccept(index);
    try {
      await invoke('virtual_stage_hunk_toggle', {
        filePath: filePath || (frame ? frame.file_path : ''),
        hunkIndex: index,
        enabled: true,
      });
    } catch (err) {
      console.warn('Tauri virtual staging toggle:', err);
    }
  }

  async function handleReject(index: number) {
    onReject(index);
    try {
      await invoke('virtual_stage_hunk_toggle', {
        filePath: filePath || (frame ? frame.file_path : ''),
        hunkIndex: index,
        enabled: false,
      });
    } catch (err) {
      console.warn('Tauri virtual staging toggle:', err);
    }
  }
</script>

<svelte:window onkeydown={handleKeydown} />

{#if frame && frame.hunks.length > 0}
  <div class="diff-overlay-container w-full rounded border border-cyan-500/30 bg-black/80 font-mono text-xs shadow-2xl backdrop-blur-md">
    <!-- Header Controls -->
    <div class="flex items-center justify-between border-b border-cyan-500/20 bg-cyan-950/20 px-3 py-1.5 text-cyan-400">
      <div class="flex items-center gap-2">
        <span class="inline-block h-2 w-2 animate-pulse rounded-full bg-cyan-400"></span>
        <span class="font-semibold text-cyan-200">Streaming Diff (60 FPS)</span>
        <span class="rounded bg-black/40 px-1.5 py-0.5 text-[10px] text-gray-400">{frame.file_path}</span>
      </div>
      <div class="flex items-center gap-2">
        <button
          onclick={() => onAcceptAll()}
          class="rounded bg-emerald-600/30 px-2 py-0.5 text-emerald-300 border border-emerald-500/40 hover:bg-emerald-600/50 transition-all flex items-center gap-1"
        >
          <span>Accept All</span>
          <kbd class="text-[9px] bg-black/40 px-1 rounded">Alt+K</kbd>
        </button>
        <button
          onclick={() => onRejectAll()}
          class="rounded bg-rose-600/30 px-2 py-0.5 text-rose-300 border border-rose-500/40 hover:bg-rose-600/50 transition-all flex items-center gap-1"
        >
          <span>Reject All</span>
          <kbd class="text-[9px] bg-black/40 px-1 rounded">Alt+J</kbd>
        </button>
      </div>
    </div>

    <!-- Hunk Stream Viewer -->
    <div class="overflow-x-auto divide-y divide-gray-800/60 max-h-[480px] overflow-y-auto">
      {#each frame.hunks as hunk, hIdx}
        <div class="hunk-block {activeHunkIndex === hIdx ? 'ring-1 ring-cyan-500/40' : ''}">
          <!-- Hunk Subheader -->
          <div class="flex items-center justify-between bg-gray-900/40 px-3 py-1 text-[11px] text-gray-400">
            <span>{hunk.header}</span>
            <div class="flex items-center gap-1">
              <button
                onclick={() => handleAccept(hIdx)}
                class="px-1.5 py-0.5 rounded text-[10px] {hunk.accepted ? 'bg-emerald-500 text-black font-bold' : 'bg-gray-800 text-emerald-300 hover:bg-emerald-950'}"
              >
                {hunk.accepted ? 'Accepted' : 'Accept'}
              </button>
              <button
                onclick={() => handleReject(hIdx)}
                class="px-1.5 py-0.5 rounded text-[10px] bg-gray-800 text-rose-300 hover:bg-rose-950"
              >
                Reject
              </button>
            </div>
          </div>

          <!-- Lines -->
          <div class="diff-lines">
            {#each hunk.lines as line}
              <div
                class="flex items-stretch px-2 py-0.5 leading-5 transition-colors {
                  line.type === 'addition'
                    ? 'bg-emerald-950/40 text-emerald-200 border-l-2 border-emerald-500'
                    : line.type === 'deletion'
                    ? 'bg-rose-950/40 text-rose-300 line-through opacity-80 border-l-2 border-rose-500'
                    : 'text-gray-300 hover:bg-gray-900/30'
                }"
              >
                <!-- Gutter Old / New Line Number -->
                <span class="w-10 text-right pr-2 text-gray-500 select-none text-[10px]">
                  {line.old_line_number ?? ''}
                </span>
                <span class="w-10 text-right pr-2 text-gray-500 select-none text-[10px]">
                  {line.new_line_number ?? ''}
                </span>
                <!-- Sign Indicator -->
                <span class="w-4 text-center font-bold select-none {
                  line.type === 'addition' ? 'text-emerald-400' : line.type === 'deletion' ? 'text-rose-400' : 'text-gray-600'
                }">
                  {line.type === 'addition' ? '+' : line.type === 'deletion' ? '-' : ' '}
                </span>
                <!-- Code Content -->
                <span class="flex-1 pl-2 font-mono whitespace-pre">{line.text}</span>
              </div>
            {/each}
          </div>
        </div>
      {/each}
    </div>
  </div>
{/if}
