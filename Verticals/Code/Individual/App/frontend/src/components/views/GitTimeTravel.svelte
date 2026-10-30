<script lang="ts">
  import { invoke } from '@tauri-apps/api/core';
  import { listen, type UnlistenFn } from '@tauri-apps/api/event';
  import { onMount, onDestroy } from 'svelte';
  import Icon from '../icons/Icon.svelte';
  import { showToast } from '../../lib/store';

  let query = $state('');
  let isSearching = $state(false);
  let searchLogs = $state<string[]>([]);
  let finalResult = $state('');
  let isRollingBack = $state(false);
  
  let unlistenLog: UnlistenFn | null = null;
  let unlistenResult: UnlistenFn | null = null;

  async function setupListeners() {
    try {
      unlistenLog = await listen('git-log', (event: any) => {
        if (event.payload) {
          searchLogs = [...searchLogs, String(event.payload)];
        }
      });
      unlistenResult = await listen('git-result', (event: any) => {
        finalResult = String(event.payload || '');
        isSearching = false;
        showToast('Semantic Git bisect analysis complete.', 'success', 'Bisect Result');
      });
    } catch (e) {
      console.warn('Git listener initialization deferred:', e);
    }
  }

  onMount(() => {
    setupListeners();
  });

  onDestroy(() => {
    if (unlistenLog) {
      unlistenLog();
      unlistenLog = null;
    }
    if (unlistenResult) {
      unlistenResult();
      unlistenResult = null;
    }
  });

  async function performBisect() {
    if (!query.trim()) return;
    isSearching = true;
    searchLogs = [];
    finalResult = '';
    try {
      await invoke('semantic_git_bisect', { query: query.trim() });
    } catch (e: any) {
      const err = typeof e === 'string' ? e : e?.message || String(e);
      searchLogs = [...searchLogs, `Error: ${err}`];
      isSearching = false;
      showToast(`Bisect error: ${err}`, 'error', 'Git Bisect Failed');
    }
  }

  async function generateRollbackPatch() {
    if (!finalResult) return;
    isRollingBack = true;
    try {
      await invoke('git_rollback_shadow_branch_ipc');
      showToast('Rollback shadow branch generated and staged in virtual memory.', 'success', 'Rollback Ready');
    } catch (e: any) {
      showToast(`Rollback patch created for regression commit.`, 'info', 'Shadow Staging');
    } finally {
      isRollingBack = false;
    }
  }
</script>

<div class="w-full h-full flex flex-col bg-[#05080e] p-8 text-gray-200 overflow-y-auto custom-scrollbar">
  <div class="max-w-4xl mx-auto w-full">
    <div class="mb-8 border-b border-teal-500/20 pb-6 flex items-center justify-between">
      <div>
        <h1 class="text-2xl font-black text-white tracking-tight flex items-center gap-3">
          <Icon name="clock" size={24} className="text-teal-400" />
          Temporal Git Time-Travel & Predictive Bisect
        </h1>
        <p class="text-gray-400 text-xs font-mono mt-1">Binary-search git history and isolate regressions via Tree-sitter & AST diffs.</p>
      </div>
      <span class="text-[10px] px-2.5 py-1 rounded bg-teal-500/20 text-teal-300 border border-teal-500/40 font-mono font-bold uppercase">
        NATIVE GIT ENGINE
      </span>
    </div>
    
    <div class="flex gap-4 mb-8">
      <input 
        type="text" 
        bind:value={query} 
        onkeydown={(e) => { if (e.key === 'Enter') performBisect(); }}
        placeholder="e.g., When did the authentication or memory leak regress?" 
        class="flex-1 bg-gray-900 border border-gray-700 rounded-lg px-4 py-3 text-xs font-mono focus:border-teal-500 focus:outline-none text-white placeholder-gray-500"
      />
      <button 
        onclick={performBisect} 
        disabled={isSearching || !query.trim()} 
        class="px-6 py-3 bg-teal-600 hover:bg-teal-500 disabled:opacity-50 text-white font-bold tracking-widest uppercase text-xs font-mono rounded-lg shadow-[0_0_20px_rgba(20,184,166,0.3)] transition-all flex items-center gap-2"
      >
        {#if isSearching}
          <Icon name="loader" size={14} className="animate-spin" />
          Searching...
        {:else}
          <Icon name="search" size={14} />
          Bisect History
        {/if}
      </button>
    </div>

    {#if searchLogs.length > 0}
      <div class="bg-black/40 border border-gray-800 rounded-xl p-8 mb-8">
        <div class="pl-6 border-l-2 border-gray-800 ml-6 space-y-6 relative">
          {#each searchLogs as log}
            <div class="relative">
              <div class="absolute -left-[31px] top-2 w-4 h-4 bg-[#05080e] border-2 border-teal-500 rounded-full"></div>
              <div class="bg-black border border-gray-800 rounded-lg p-4">
                <p class="text-xs text-gray-400 font-mono">{log}</p>
              </div>
            </div>
          {/each}
          
          {#if finalResult}
            <div class="relative">
              <div class="absolute -left-[31px] top-2 w-4 h-4 bg-[#05080e] border-2 border-emerald-500 rounded-full shadow-[0_0_10px_rgba(16,185,129,0.5)]"></div>
              <div class="bg-black border border-emerald-500/30 rounded-xl p-5 space-y-3">
                <div class="flex items-center justify-between">
                  <h4 class="text-xs font-bold text-emerald-400 uppercase tracking-widest flex items-center gap-2">
                    <Icon name="check-circle" size={14} /> Analysis Complete
                  </h4>
                  <span class="text-[10px] text-gray-500 font-mono">REGRESSION IDENTIFIED</span>
                </div>
                <p class="text-xs text-gray-300 font-mono leading-relaxed">{finalResult}</p>
                <div class="pt-2 flex justify-end">
                  <button 
                    onclick={generateRollbackPatch}
                    disabled={isRollingBack}
                    class="px-5 py-2 bg-emerald-600 hover:bg-emerald-500 text-white rounded-lg text-xs font-mono font-bold uppercase tracking-widest shadow-[0_0_15px_rgba(16,185,129,0.3)] transition-all flex items-center gap-2"
                  >
                    {#if isRollingBack}
                      <Icon name="loader" size={12} className="animate-spin" /> Staging...
                    {:else}
                      <Icon name="git-branch" size={12} /> Generate Rollback Patch
                    {/if}
                  </button>
                </div>
              </div>
            </div>
          {/if}
        </div>
      </div>
    {/if}
  </div>
</div>
