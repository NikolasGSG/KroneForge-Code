<script lang="ts">
  import { invoke } from '@tauri-apps/api/core';
  import Icon from '../icons/Icon.svelte';
  import { showToast } from '../../lib/store';

  let filePath = $state('src/main.rs');
  let prefixCode = $state('fn calculate_hash(data: &str) -> String {\n    ');
  let suffixCode = $state('\n}');
  let maxTokens = $state(100);
  
  let generatedCode = $state('');
  let isGenerating = $state(false);

  let terminalCommand = $state('');
  let terminalOutput = $state('');
  let isExecutingTerminal = $state(false);

  let deepSemanticSearch = $state(false);
  let contextTrackerActive = $state(true);

  async function handleTerminal() {
    if (!terminalCommand.trim()) return;
    isExecutingTerminal = true;
    try {
      terminalOutput = await invoke('execute_terminal_command', { command: terminalCommand.trim() });
    } catch (e: any) {
      terminalOutput = "Error: " + (typeof e === 'string' ? e : e?.message || e);
      showToast(terminalOutput, 'error', 'Command Error');
    } finally {
      isExecutingTerminal = false;
    }
  }

  async function handleComplete() {
    isGenerating = true;
    generatedCode = '';
    
    try {
      const result: string = await invoke('request_completion', {
        filePath,
        prefixCode,
        suffixCode,
        maxTokens: parseInt(maxTokens.toString(), 10)
      });
      generatedCode = result;
      showToast('FIM generation completed.', 'success', 'Completion');
    } catch (e: any) {
      const err = typeof e === 'string' ? e : e?.message || e;
      showToast(String(err), 'error', 'FIM Error');
    } finally {
      isGenerating = false;
    }
  }
</script>

<div class="absolute inset-0 flex flex-col bg-transparent font-mono">
  <div class="absolute inset-0 bg-grid-pattern opacity-[0.15] pointer-events-none mix-blend-overlay"></div>

  <!-- Header -->
  <div class="h-16 border-b-2 border-black flex items-center px-6 justify-between bg-transparent backdrop-blur-md z-10 shrink-0 shadow-lg">
    <div class="flex items-center gap-3 text-white uppercase tracking-widest font-bold text-sm">
      <Icon name="code" size={18} className="text-accent-blue glow-accent" />
      Krone Code Sandbox
    </div>
    <div class="flex items-center gap-6">
      <!-- Deep Semantic Search Toggle -->
      <button
        onclick={() => deepSemanticSearch = !deepSemanticSearch}
        class="flex items-center gap-2 group cursor-pointer"
        title="Deep Semantic Search (Graph-RAG)"
      >
        <div class="relative shrink-0">
          <div class="w-8 h-4 rounded-full transition-colors duration-200 border {deepSemanticSearch ? 'bg-purple-500/30 border-purple-500' : 'bg-dark-black border-dark-gray group-hover:border-purple-500/50'}"></div>
          <div class="absolute top-0.5 left-0.5 w-3 h-3 rounded-full transition-all duration-200 {deepSemanticSearch ? 'translate-x-4 bg-purple-400 shadow-[0_0_8px_rgba(168,85,247,0.8)]' : 'bg-dark-gray'}"></div>
        </div>
        <span class="text-[9px] {deepSemanticSearch ? 'text-purple-400' : 'text-text-muted'} font-bold uppercase tracking-widest transition-colors">Deep Semantic</span>
      </button>

      <!-- Live Context Tracker -->
      <button
        onclick={() => contextTrackerActive = !contextTrackerActive}
        class="text-[9px] tracking-widest uppercase flex items-center gap-2 {contextTrackerActive ? 'text-emerald-500/80' : 'text-text-muted'}"
        title="Live Context Tracker (Vector Daemon)"
      >
        <div class="w-1.5 h-1.5 rounded-full {contextTrackerActive ? 'bg-emerald-500 animate-pulse shadow-[0_0_8px_rgba(16,185,129,0.8)]' : 'bg-dark-gray'}"></div>
        Context Tracker: {contextTrackerActive ? 'Active' : 'Off'}
      </button>
    </div>
  </div>

  <div class="flex-1 overflow-y-auto p-8 relative z-10 custom-scrollbar">
    <div class="max-w-4xl mx-auto flex flex-col gap-6">

      <!-- Terminal Command Bar -->
      <div class="tech-border bg-black/40 rounded-xl p-4 flex flex-col gap-3">
        <div class="text-[10px] text-text-muted/60 uppercase tracking-widest font-bold flex items-center gap-2">
          <Icon name="terminal" size={14} /> Isolated Terminal Runner
        </div>
        <div class="flex gap-3">
          <div class="relative flex-1">
            <span class="absolute left-3 top-2.5 text-accent-blue font-bold text-xs">&gt;</span>
            <input 
              type="text" 
              bind:value={terminalCommand} 
              onkeydown={(e) => { if (e.key === 'Enter') handleTerminal(); }}
              placeholder="cargo check, pytest, or npm test..." 
              class="w-full bg-[#05080e] border border-dark-gray/60 rounded-lg pl-7 pr-4 py-2 text-xs text-white placeholder-text-muted/50 focus:outline-none focus:border-accent-blue"
            />
          </div>
          <button 
            onclick={handleTerminal}
            disabled={isExecutingTerminal}
            class="px-4 py-2 bg-dark-black border border-dark-gray hover:border-accent-blue text-xs font-bold text-white rounded-lg transition-colors flex items-center gap-2"
          >
            {#if isExecutingTerminal}
              <Icon name="loader" size={12} className="animate-spin" />
            {/if}
            Execute
          </button>
        </div>
        {#if terminalOutput}
          <pre class="bg-[#03060a] border border-dark-gray/40 rounded-lg p-3 text-[11px] text-emerald-400 max-h-40 overflow-y-auto custom-scrollbar whitespace-pre-wrap">{terminalOutput}</pre>
        {/if}
      </div>

      <!-- FIM Code Infilling Sandbox -->
      <div class="tech-border bg-black/40 rounded-xl p-5 space-y-4">
        <div class="flex items-center justify-between">
          <h3 class="text-xs font-bold text-white uppercase tracking-wider flex items-center gap-2">
            <Icon name="code" size={14} className="text-accent-blue" />
            Fill-In-the-Middle (FIM) Slot 1 Testbed
          </h3>
          <span class="text-[10px] text-text-muted">Low-Latency Synthesis</span>
        </div>

        <div class="space-y-2">
          <label class="block text-[10px] text-text-muted uppercase">Prefix Context</label>
          <textarea bind:value={prefixCode} rows="3" class="w-full bg-[#05080e] border border-dark-gray/60 rounded-lg p-3 text-xs text-emerald-300 focus:outline-none focus:border-accent-blue"></textarea>
        </div>

        <div class="space-y-2">
          <label class="block text-[10px] text-text-muted uppercase">Suffix Context</label>
          <textarea bind:value={suffixCode} rows="2" class="w-full bg-[#05080e] border border-dark-gray/60 rounded-lg p-3 text-xs text-emerald-300 focus:outline-none focus:border-accent-blue"></textarea>
        </div>

        <div class="flex justify-end">
          <button 
            onclick={handleComplete}
            disabled={isGenerating}
            class="px-6 py-2.5 rounded-lg bg-accent-blue hover:bg-accent-blue/80 text-white font-bold text-xs uppercase tracking-wider transition-all shadow-[0_0_15px_rgba(59,130,246,0.3)] flex items-center gap-2"
          >
            {#if isGenerating}
              <Icon name="loader" size={14} className="animate-spin" /> Generating...
            {:else}
              <Icon name="zap" size={14} /> Synthesize Infill
            {/if}
          </button>
        </div>

        {#if generatedCode}
          <div class="bg-[#03060a] border border-accent-blue/40 rounded-lg p-4 space-y-2">
            <span class="text-[10px] text-accent-blue font-bold uppercase">Synthesized Tokens:</span>
            <pre class="text-xs text-white whitespace-pre-wrap">{generatedCode}</pre>
          </div>
        {/if}
      </div>

    </div>
  </div>
</div>
