<script lang="ts">
  import Icon from '../icons/Icon.svelte';
  import { onMount, onDestroy } from 'svelte';
  import { invoke } from '@tauri-apps/api/core';
  import { listen, type UnlistenFn } from '@tauri-apps/api/event';
  import { kroneFirstRunCompleted, showToast } from '../../lib/store';

  interface ModelItem {
    id: string;
    name: string;
    size_mb: number;
    recommended: boolean;
    description: string;
  }

  interface HardwareStats {
    vram_gb: number;
    ram_gb: number;
    cpu_cores: number;
    quantization: string;
  }

  let models = $state<ModelItem[]>([]);
  let hardwareStats = $state<HardwareStats | null>(null);
  let isLoading = $state(true);
  let downloadProgress = $state<Record<string, { downloaded: number, total: number }>>({});
  let activeDownloads = $state<Set<string>>(new Set());
  
  let unlistenProgress: UnlistenFn | null = null;
  let unlistenComplete: UnlistenFn | null = null;
  
  let globalSettings = $state<any>({});
  let developerMode = $state(true);
  let advancedThinking = $state(false);
  let autoDocumenter = $state(false);
  let autoPipelineFixer = $state(false);

  async function fetchModelsData() {
    try {
      const data: any = await invoke('fetch_local_models');
      if (data && data.hardware && data.models) {
        hardwareStats = data.hardware;
        models = data.models;
      }
      const settings = await invoke<any>('fetch_global_settings');
      if (settings) {
        globalSettings = settings;
        developerMode = settings.developerMode ?? true;
        advancedThinking = settings.advancedThinkingEnabled ?? false;
        autoDocumenter = settings.autoDocumenter ?? false;
        autoPipelineFixer = settings.autoPipelineFixer ?? false;
      }
    } catch (e) {
      console.warn('Failed to fetch scaler models:', e);
    } finally {
      isLoading = false;
    }
  }

  async function setupListeners() {
    try {
      unlistenProgress = await listen('download-progress', (event: any) => {
        const { model_id, downloaded, total } = event.payload;
        downloadProgress = { ...downloadProgress, [model_id]: { downloaded, total } };
      });

      unlistenComplete = await listen('download-complete', (event: any) => {
        const { model_id } = event.payload;
        const newDownloads = new Set(activeDownloads);
        newDownloads.delete(model_id);
        activeDownloads = newDownloads;
        showToast(`Model ${model_id} downloaded and verified.`, 'success', 'Download Complete');
      });
    } catch (e) {
      console.warn('First run download listener setup deferred:', e);
    }
  }

  onMount(() => {
    fetchModelsData();
    setupListeners();
  });

  onDestroy(() => {
    if (unlistenProgress) {
      unlistenProgress();
      unlistenProgress = null;
    }
    if (unlistenComplete) {
      unlistenComplete();
      unlistenComplete = null;
    }
  });

  function getProgressPercentage(modelId: string): number {
    const prog = downloadProgress[modelId];
    if (!prog || prog.total === 0) return 0;
    return Math.min(100, Math.round((prog.downloaded / prog.total) * 100));
  }

  function getDownloadedMb(modelId: string): string {
    const prog = downloadProgress[modelId];
    if (!prog) return "0.0";
    return (prog.downloaded / (1024 * 1024)).toFixed(1);
  }

  async function handleDownloadAll() {
    for (const model of models) {
      if (!activeDownloads.has(model.id)) {
        const newDownloads = new Set(activeDownloads);
        newDownloads.add(model.id);
        activeDownloads = newDownloads;
        try {
          await invoke('download_model', { modelId: model.id });
        } catch (e) {
          console.warn("Failed to download model", model.id, e);
        }
      }
    }
  }

  async function completeFirstRun() {
    globalSettings.developerMode = developerMode;
    globalSettings.advancedThinkingEnabled = advancedThinking;
    globalSettings.autoDocumenter = autoDocumenter;
    globalSettings.autoPipelineFixer = autoPipelineFixer;
    try {
      await invoke('update_global_settings', { settings: globalSettings });
    } catch(e) {
      console.warn("Failed saving settings", e);
    }
    $kroneFirstRunCompleted = true;
    showToast('Setup completed. KroneForge Code environment is ready.', 'success', 'Setup Complete');
  }
</script>

<div class="fixed inset-0 z-50 bg-[#05080e]/95 backdrop-blur-md flex flex-col items-center justify-center p-6 select-none overflow-y-auto custom-scrollbar">
  <div class="max-w-3xl w-full bg-black/60 border border-dark-gray/60 rounded-2xl p-8 relative overflow-hidden shadow-[0_0_80px_rgba(59,130,246,0.15)] flex flex-col gap-6">
    <div class="absolute -right-20 -top-20 w-64 h-64 bg-accent-blue/10 rounded-full blur-3xl pointer-events-none"></div>

    <!-- Header -->
    <div class="flex items-center justify-between border-b border-dark-gray/40 pb-4">
      <div>
        <h2 class="text-xl font-bold text-white tracking-wide flex items-center gap-2 font-mono">
          <Icon name="cpu" size={22} className="text-accent-blue" />
          KroneForge Code Setup Wizard
        </h2>
        <p class="text-xs text-text-muted font-mono mt-1">Calibrating Tri-Model slot allocation and local AI weights</p>
      </div>
      <span class="text-[10px] px-2.5 py-1 rounded bg-accent-blue/15 text-accent-blue border border-accent-blue/30 font-mono font-bold">
        FIRST-RUN CALIBRATION
      </span>
    </div>

    <!-- Hardware Detection Card -->
    {#if hardwareStats}
      <div class="grid grid-cols-3 gap-3">
        <div class="bg-dark-black border border-dark-gray/40 rounded-xl p-3 font-mono">
          <span class="text-[10px] text-text-muted uppercase">Detected VRAM</span>
          <div class="text-lg font-bold text-white">{hardwareStats.vram_gb} GB</div>
        </div>
        <div class="bg-dark-black border border-dark-gray/40 rounded-xl p-3 font-mono">
          <span class="text-[10px] text-text-muted uppercase">System Host RAM</span>
          <div class="text-lg font-bold text-white">{hardwareStats.ram_gb} GB</div>
        </div>
        <div class="bg-dark-black border border-dark-gray/40 rounded-xl p-3 font-mono">
          <span class="text-[10px] text-text-muted uppercase">Recommended Quant</span>
          <div class="text-lg font-bold text-emerald-400">{hardwareStats.quantization}</div>
        </div>
      </div>
    {/if}

    <!-- Recommended Models List -->
    <div class="space-y-3">
      <div class="flex items-center justify-between">
        <h3 class="text-xs font-bold text-white uppercase tracking-wider font-mono">Core Recommended Models</h3>
        <button 
          onclick={handleDownloadAll} 
          class="text-[10px] text-accent-blue hover:text-white font-mono font-bold uppercase transition-colors"
        >
          Download All
        </button>
      </div>

      <div class="space-y-2">
        {#each models as model}
          <div class="bg-dark-black/70 border border-dark-gray/50 rounded-xl p-3.5 flex items-center justify-between font-mono">
            <div class="space-y-0.5">
              <div class="flex items-center gap-2">
                <span class="text-xs font-bold text-white">{model.name}</span>
                {#if model.recommended}
                  <span class="text-[9px] px-1.5 py-0.5 rounded bg-purple-500/20 text-purple-300 border border-purple-500/40">RECOMMENDED</span>
                {/if}
              </div>
              <p class="text-[11px] text-text-muted">{model.description}</p>
            </div>

            <div class="flex items-center gap-3">
              {#if activeDownloads.has(model.id)}
                <div class="text-right">
                  <span class="text-xs text-accent-blue font-bold">{getProgressPercentage(model.id)}%</span>
                  <div class="text-[9px] text-text-muted">{getDownloadedMb(model.id)} MB</div>
                </div>
              {:else}
                <button 
                  onclick={() => { activeDownloads.add(model.id); invoke('download_model', { modelId: model.id }); }}
                  class="px-3 py-1.5 rounded-lg bg-accent-blue/15 hover:bg-accent-blue hover:text-white border border-accent-blue/30 text-accent-blue text-xs font-bold transition-all"
                >
                  Download
                </button>
              {/if}
            </div>
          </div>
        {/each}
      </div>
    </div>

    <!-- Complete Button -->
    <div class="pt-2 border-t border-dark-gray/30 flex justify-end">
      <button 
        onclick={completeFirstRun}
        class="px-8 py-2.5 rounded-xl bg-accent-blue hover:bg-accent-blue/80 text-white font-mono font-bold text-xs uppercase tracking-wider shadow-[0_0_20px_rgba(59,130,246,0.4)] transition-all"
      >
        Launch KroneForge Code
      </button>
    </div>
  </div>
</div>
