<script lang="ts">
  import Icon from "krone-ui/components/Icon.svelte";
  import { onMount } from 'svelte';
  import { invoke } from '@tauri-apps/api/core';
  import { open } from '@tauri-apps/plugin-dialog';
  import { isImportModalOpen } from '../../lib/store';

  let models = $state<any[]>([]);
  let hardwareStats = $state<any>(null);
  let isLoading = $state(true);
  let isImporting = $state(false);

  async function fetchModelsData() {
    try {
      const data: any = await invoke('fetch_local_models');
      if (data && data.hardware && data.models) {
        hardwareStats = data.hardware;
        models = data.models;
      } else {
        models = data || [];
      }
    } catch (e) {
      console.error('Failed to fetch scaler models:', e);
      models = [];
    } finally {
      isLoading = false;
    }
  }

  onMount(() => {
    fetchModelsData();
  });

  async function handleImport() {
    try {
      const selected = await open({
        multiple: false,
        filters: [{
          name: 'Model Files',
          extensions: ['gguf', 'bin']
        }]
      });

      if (selected) {
        isImporting = true;
        await invoke('import_manual_model', { path: selected });
        alert(`Successfully imported model: ${selected}`);
        await fetchModelsData();
      }
    } catch (e: any) {
      alert("Import failed: " + e.toString());
    } finally {
      isImporting = false;
    }
  }
</script>

<div class="absolute inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-12">
  <div class="w-full h-full max-w-4xl bg-dark-black border border-accent-blue/30 rounded-lg overflow-hidden shadow-[0_0_50px_rgba(59,130,246,0.15)] relative flex flex-col">
    <!-- Close Button -->
    <button 
      onclick={() => $isImportModalOpen = false}
      class="absolute top-4 right-4 z-50 text-text-muted hover:text-white transition-colors"
    >
      <Icon name="x" size={24} />
    </button>

    <!-- Header -->
    <div class="p-6 border-b border-dark-gray/50 flex flex-col gap-2 relative z-10">
      <div class="flex items-center justify-between">
        <h2 class="text-white uppercase tracking-widest font-bold text-sm flex items-center gap-3">
          <Icon name="cpu" size={18} className="text-accent-blue" />
          Hardware Scaler & Custom Models
        </h2>
        <button 
          onclick={handleImport}
          disabled={isImporting}
          class="px-4 py-2 bg-accent-blue/20 hover:bg-accent-blue text-accent-blue hover:text-white border border-accent-blue rounded text-xs font-bold uppercase tracking-widest transition-colors flex items-center gap-2 disabled:opacity-50"
        >
          {#if isImporting}
            <div class="w-2 h-2 rounded-full bg-current animate-ping"></div> Importing...
          {:else}
            <Icon name="download" size={14} /> Import Local File
          {/if}
        </button>
      </div>
      <p class="text-xs text-text-muted">
        The KroneForge Scaler has analyzed your system memory and assigned optimal models for the 4 primary agent roles below.
      </p>
      {#if hardwareStats}
        <div class="mt-2 flex gap-4 text-[10px] uppercase font-bold tracking-widest text-text-main font-mono bg-black/40 p-2 rounded border border-dark-gray">
          <div class="flex items-center gap-1.5"><Icon name="cpu" size={12} className="text-accent-blue" /> SYSTEM RAM: {hardwareStats.ram_gb} GB</div>
          <div class="w-[1px] h-3 bg-dark-gray"></div>
          <div class="flex items-center gap-1.5"><Icon name="monitor" size={12} className="text-emerald-400" /> GPU: {hardwareStats.gpu} ({hardwareStats.vram_gb} GB)</div>
          <div class="w-[1px] h-3 bg-dark-gray"></div>
          <div class="flex items-center gap-1.5 text-purple-400"><Icon name="zap" size={12} /> SCALER LIMIT: {hardwareStats.max_params}</div>
        </div>
      {/if}
    </div>

    <!-- Content -->
    <div class="flex-1 overflow-y-auto p-6 relative z-10 custom-scrollbar flex flex-col gap-4">
      {#if isLoading}
        <div class="flex items-center justify-center h-full text-text-muted text-xs uppercase tracking-widest">
          <div class="w-2 h-2 rounded-full bg-accent-blue animate-ping mr-3"></div> Analyzing Hardware...
        </div>
      {:else}
        {#each models as model}
          <div class="tech-border bg-black/40 rounded p-4 flex items-center justify-between group hover:border-accent-blue transition-colors">
            <div class="flex items-center gap-4">
              <div class="w-12 h-12 rounded border border-accent-blue/30 bg-accent-blue/5 flex items-center justify-center text-accent-blue">
                <Icon name="database" size={20} />
              </div>
              <div class="flex flex-col">
                <div class="flex items-center gap-2">
                  <span class="text-accent-blue text-[10px] uppercase tracking-widest font-bold border border-accent-blue/30 px-1.5 py-0.5 rounded bg-accent-blue/10">
                    {model.role}
                  </span>
                  <span class="font-bold text-text-main text-sm">{model.name}</span>
                </div>
                <div class="text-[10px] text-text-muted mt-1.5 flex items-center gap-3">
                  <span class="flex items-center gap-1 text-emerald-400 font-mono">
                    <Icon name="check-circle" size={12} /> {model.scaler}
                  </span>
                  <span class="text-dark-gray">•</span>
                  <span class="font-mono">{model.id}</span>
                  <span class="text-dark-gray">•</span>
                  <span class="font-mono">{model.size}</span>
                </div>
              </div>
            </div>
            
            <div class="flex items-center gap-2">
              <button 
                onclick={() => {
                   invoke('download_model', { modelId: model.id });
                   alert(`Initiated background download for ${model.name}`);
                }}
                class="px-3 py-1.5 border border-dark-gray rounded bg-black hover:border-accent-blue hover:text-white text-[10px] uppercase font-bold tracking-widest text-text-muted transition-colors flex items-center gap-1"
              >
                <Icon name="download" size={12} /> Download
              </button>
              <button 
                onclick={() => {
                   invoke('activate_model', { modelId: model.id });
                   alert(`Activated ${model.name} as Global Logic Provider.`);
                }}
                class="px-3 py-1.5 bg-accent-blue/20 hover:bg-accent-blue text-accent-blue hover:text-white border border-accent-blue rounded text-[10px] uppercase font-bold tracking-widest transition-colors flex items-center gap-1"
              >
                <Icon name="zap" size={12} /> Activate
              </button>
            </div>
          </div>
        {/each}
      {/if}
    </div>
  </div>
</div>
