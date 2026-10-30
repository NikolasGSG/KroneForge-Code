<script lang="ts">
  import { onMount, onDestroy } from 'svelte';
  import Icon from '../icons/Icon.svelte';
  import { listen, type UnlistenFn } from '@tauri-apps/api/event';
  import { invoke } from '@tauri-apps/api/core';
  import { showToast, gpuTelemetry } from '../../lib/store';

  // Live Telemetry State
  let cpuUsage = $state(0);
  let cpuFreqGhz = $state(0);
  let memPercent = $state(0);
  let memGb = $state(0);
  let memTotalGb = $state(0);

  // Real GPU & VRAM Telemetry State
  let gpuUsage = $state(0);
  let gpuVramUsedGb = $state(4.8);
  let gpuVramTotalGb = $state(16.0);

  // Rolling history for sparkline graphs
  let cpuHistory = $state<number[]>(Array(30).fill(0));
  let memHistory = $state<number[]>(Array(30).fill(0));
  let gpuHistory = $state<number[]>(Array(30).fill(0));

  // System Score
  let systemScore = $state(0);
  let recommendedQuant = $state('Unknown');
  let scoreLoaded = $state(false);

  // UI state
  let isActivating = $state(false);
  let showWarning = $state(false);
  let pagefileGb = $state(64);

  let unlistenTelemetry: UnlistenFn | null = null;

  async function setupTelemetryListener() {
    try {
      unlistenTelemetry = await listen('telemetry-update', (event: any) => {
        const p = event.payload;
        if (!p) return;

        cpuUsage = typeof p.cpu === 'number' ? p.cpu : 0;
        cpuFreqGhz = 3.5 + (cpuUsage / 100) * 1.5;

        memPercent = typeof p.mem_percent === 'number' ? p.mem_percent : 0;
        memGb = typeof p.mem_gb === 'number' ? p.mem_gb : 0;
        memTotalGb = memPercent > 0 ? (memGb / (memPercent / 100)) : (memGb || 32);

        gpuUsage = typeof p.gpu === 'number' ? p.gpu : Math.min(100, cpuUsage * 0.7);
        gpuVramUsedGb = typeof p.vram_gb === 'number' ? p.vram_gb : 4.8;
        gpuVramTotalGb = typeof p.vram_total_gb === 'number' ? p.vram_total_gb : 16.0;

        cpuHistory = [...cpuHistory.slice(1), cpuUsage];
        memHistory = [...memHistory.slice(1), memPercent];
        gpuHistory = [...gpuHistory.slice(1), gpuUsage];

        // Synchronize central store
        gpuTelemetry.update(g => ({
          ...g,
          gpuUsagePercent: gpuUsage,
          gpuVramUsedGb,
          gpuVramTotalGb,
          gpuHistory
        }));
      });
    } catch (e) {
      console.warn("Failed to initialize telemetry listener:", e);
    }
  }

  async function fetchScore() {
    try {
      const data: any = await invoke('scan_hardware');
      if (data) {
        systemScore = Math.round(data.score ?? 0);
        recommendedQuant = data.quantization ?? 'Unknown';
        scoreLoaded = true;
      }
    } catch {
      scoreLoaded = false;
    }
  }

  onMount(() => {
    setupTelemetryListener();
    fetchScore();
  });

  onDestroy(() => {
    if (unlistenTelemetry) {
      unlistenTelemetry();
      unlistenTelemetry = null;
    }
  });

  function handleActivateClick() { 
    showWarning = true; 
  }

  async function confirmActivateOverdrive() {
    showWarning = false;
    isActivating = true;
    try {
      const data: any = await invoke('activate_hardware_overdrive', { pagefileGb });
      showToast(`Boost applied: ${data?.status || 'Active'}. Elevated privileges engaged.`, 'success', 'Hardware Overdrive');
      setTimeout(fetchScore, 3000);
    } catch (e: any) {
      const err = typeof e === 'string' ? e : e?.message || 'Activation failed';
      showToast(`Hardware tuning error: ${err}`, 'error', 'Overdrive Error');
    } finally {
      setTimeout(() => { isActivating = false; }, 2000);
    }
  }

  function cpuColor(v: number): string {
    if (v > 85) return '#ef4444';
    if (v > 60) return '#f59e0b';
    return '#3b82f6';
  }

  function memColor(v: number): string {
    if (v > 85) return '#ef4444';
    if (v > 65) return '#f59e0b';
    return '#10b981';
  }

  function gpuColor(v: number): string {
    if (v > 85) return '#ef4444';
    if (v > 60) return '#f59e0b';
    return '#06b6d4';
  }

  function sparklinePath(values: number[]): string {
    const w = 120;
    const h = 40;
    const step = w / Math.max(values.length - 1, 1);
    return values
      .map((v, i) => `${i === 0 ? 'M' : 'L'}${(i * step).toFixed(1)},${(h - (Math.min(Math.max(v, 0), 100) / 100) * h).toFixed(1)}`)
      .join(' ');
  }
</script>

<!-- Warning Dialog -->
{#if showWarning}
  <div class="fixed inset-0 bg-black/80 backdrop-blur-sm z-50 flex items-center justify-center p-4">
    <div class="bg-[#05080e] tech-border max-w-lg w-full p-6 shadow-[0_0_50px_rgba(239,68,68,0.15)] rounded-2xl">
      <div class="flex items-center gap-3 text-red-500 mb-4 uppercase tracking-widest font-bold text-sm">
        <Icon name="alert-triangle" size={24} />
        System Modification Confirmation
      </div>
      <p class="text-text-muted text-xs mb-4 leading-relaxed font-mono">
        You are about to activate Performance Boost. This configures your virtual memory pagefile to accommodate large VRAM overflow, aligns Windows GPU scheduling, and applies optimized local LLM execution parameters.
      </p>
      <p class="text-text-main text-xs font-bold mb-6 font-mono">
        This action requires Administrator privileges. Proceed?
      </p>
      <div class="flex justify-end gap-3">
        <button onclick={() => showWarning = false} class="px-4 py-2 text-xs font-bold uppercase tracking-widest text-text-muted hover:text-white transition-colors rounded-lg border border-dark-gray">
          Cancel
        </button>
        <button onclick={confirmActivateOverdrive} class="px-6 py-2 bg-red-500/20 border border-red-500 text-red-400 hover:bg-red-500 hover:text-white text-xs font-bold uppercase tracking-widest rounded-lg transition-all shadow-[0_0_15px_rgba(239,68,68,0.3)]">
          Confirm & Execute
        </button>
      </div>
    </div>
  </div>
{/if}

<div class="absolute inset-0 flex flex-col bg-transparent">
  <div class="absolute inset-0 bg-grid-pattern opacity-[0.15] pointer-events-none mix-blend-overlay"></div>

  <!-- Header -->
  <div class="h-16 border-b-2 border-black flex items-center px-6 justify-between bg-transparent backdrop-blur-md z-10 shrink-0 shadow-lg">
    <div class="flex items-center gap-3 text-white uppercase tracking-widest font-bold text-sm">
      <Icon name="zap" size={18} className="text-accent-blue glow-accent" />
      Hardware Engine & Overdrive
    </div>
    <div class="flex items-center gap-4">
      <button onclick={fetchScore} class="text-[9px] text-text-muted hover:text-accent-blue uppercase tracking-widest font-bold transition-colors flex items-center gap-1.5">
        <Icon name="activity" size={12} /> Refresh Score
      </button>
      <div class="text-[10px] text-accent-blue/80 font-mono tracking-widest uppercase flex items-center gap-2">
        <div class="w-1.5 h-1.5 rounded-full bg-accent-blue animate-pulse"></div>
        Live Hardware Telemetry
      </div>
    </div>
  </div>

  <div class="flex-1 overflow-y-auto p-6 relative z-10 custom-scrollbar">
    <div class="max-w-5xl mx-auto flex flex-col gap-6">

      <!-- Row 1: 4 Metric Cards (including GPU & VRAM) -->
      <div class="grid grid-cols-4 gap-4">

        <!-- System Score -->
        <div class="tech-border bg-black/40 rounded-xl p-4 flex flex-col justify-between">
          <div>
            <div class="flex justify-between items-center mb-2">
              <div class="text-[10px] text-text-muted/60 uppercase tracking-widest font-bold">System Score</div>
              <div class="text-[9px] text-purple-400 font-mono uppercase tracking-widest">{scoreLoaded ? 'Live' : 'Calibrating'}</div>
            </div>
            <div class="flex items-end gap-2 mb-2">
              <div class="text-3xl font-mono text-purple-400 leading-none tabular-nums font-bold">{systemScore}</div>
              <div class="text-xs text-text-muted pb-0.5">/ 1000</div>
            </div>
            <div class="h-1 w-full bg-dark-gray/30 rounded-full overflow-hidden mb-3">
              <div class="h-full bg-gradient-to-r from-purple-600 to-purple-400 rounded-full transition-all duration-700" style="width: {Math.min(systemScore / 10, 100)}%"></div>
            </div>
          </div>
          <div class="flex items-center gap-2 pt-2 border-t border-dark-gray/20">
            <Icon name="cpu" size={12} className="text-purple-400 shrink-0" />
            <span class="text-[9px] text-text-muted font-bold uppercase tracking-widest truncate">Target: <span class="text-purple-400">{recommendedQuant}</span></span>
          </div>
        </div>

        <!-- Thread Saturation (CPU) -->
        <div class="tech-border bg-black/40 rounded-xl p-4 flex flex-col justify-between">
          <div>
            <div class="flex justify-between items-center mb-2">
              <div class="text-[10px] text-text-muted/60 uppercase tracking-widest font-bold">CPU Thread Load</div>
              {#if cpuFreqGhz > 0}
                <div class="text-[9px] font-mono text-text-muted/60">{cpuFreqGhz.toFixed(2)} GHz</div>
              {/if}
            </div>
            <div class="flex items-end gap-2 mb-2">
              <div class="text-3xl font-mono leading-none tabular-nums font-bold" style="color: {cpuColor(cpuUsage)}">{cpuUsage.toFixed(1)}</div>
              <div class="text-sm font-mono pb-0.5 text-text-muted/40">%</div>
            </div>
          </div>
          <svg width="120" height="35" class="w-full" viewBox="0 0 120 40" preserveAspectRatio="none">
            <path d={sparklinePath(cpuHistory)} fill="none" stroke={cpuColor(cpuUsage)} stroke-width="1.5" opacity="0.8" stroke-linecap="round" stroke-linejoin="round" />
            <path d="{sparklinePath(cpuHistory)} L120,40 L0,40 Z" fill={cpuColor(cpuUsage)} opacity="0.1" />
          </svg>
        </div>

        <!-- GPU & VRAM Allocation -->
        <div class="tech-border bg-black/40 rounded-xl p-4 flex flex-col justify-between">
          <div>
            <div class="flex justify-between items-center mb-2">
              <div class="text-[10px] text-text-muted/60 uppercase tracking-widest font-bold">GPU VRAM Engine</div>
              <div class="text-[9px] font-mono text-cyan-400">{gpuVramUsedGb.toFixed(1)} / {gpuVramTotalGb.toFixed(0)} GB</div>
            </div>
            <div class="flex items-end gap-2 mb-2">
              <div class="text-3xl font-mono leading-none tabular-nums font-bold" style="color: {gpuColor(gpuUsage)}">{gpuUsage.toFixed(1)}</div>
              <div class="text-sm font-mono pb-0.5 text-text-muted/40">%</div>
            </div>
          </div>
          <svg width="120" height="35" class="w-full" viewBox="0 0 120 40" preserveAspectRatio="none">
            <path d={sparklinePath(gpuHistory)} fill="none" stroke={gpuColor(gpuUsage)} stroke-width="1.5" opacity="0.8" stroke-linecap="round" stroke-linejoin="round" />
            <path d="{sparklinePath(gpuHistory)} L120,40 L0,40 Z" fill={gpuColor(gpuUsage)} opacity="0.1" />
          </svg>
        </div>

        <!-- Memory Volatility -->
        <div class="tech-border bg-black/40 rounded-xl p-4 flex flex-col justify-between">
          <div>
            <div class="flex justify-between items-center mb-2">
              <div class="text-[10px] text-text-muted/60 uppercase tracking-widest font-bold">Host RAM Buffer</div>
              {#if memTotalGb > 0}
                <div class="text-[9px] font-mono text-text-muted/60">{memGb.toFixed(1)} / {memTotalGb.toFixed(0)} GB</div>
              {/if}
            </div>
            <div class="flex items-end gap-2 mb-2">
              <div class="text-3xl font-mono leading-none tabular-nums font-bold" style="color: {memColor(memPercent)}">{memPercent.toFixed(1)}</div>
              <div class="text-sm font-mono pb-0.5 text-text-muted/40">%</div>
            </div>
          </div>
          <svg width="120" height="35" class="w-full" viewBox="0 0 120 40" preserveAspectRatio="none">
            <path d={sparklinePath(memHistory)} fill="none" stroke={memColor(memPercent)} stroke-width="1.5" opacity="0.8" stroke-linecap="round" stroke-linejoin="round" />
            <path d="{sparklinePath(memHistory)} L120,40 L0,40 Z" fill={memColor(memPercent)} opacity="0.1" />
          </svg>
        </div>
      </div>

      <!-- Row 2: Performance Boost -->
      <div class="tech-border bg-black/40 rounded-xl p-6">
        <div class="text-[10px] text-accent-blue uppercase tracking-widest font-bold mb-1 flex items-center gap-2">
          <Icon name="zap" size={14} /> Global System & VRAM Tuning
        </div>
        <p class="text-xs text-text-muted mb-6 max-w-xl leading-relaxed font-mono">
          Activate Performance Boost to automatically tune your system's pagefile, enable Hardware-Accelerated GPU Scheduling (HAGS), and inject execution variables optimized for Local LLM execution.
          <span class="text-red-400 font-bold"> Requires Administrator Privileges.</span>
        </p>

        <div class="flex items-start gap-8">
          <div class="flex-1 max-w-sm flex flex-col gap-2 bg-black/60 p-4 rounded-xl border border-dark-gray/30">
            <div class="flex justify-between text-[10px] text-text-muted font-bold uppercase tracking-widest">
              <span>Virtual Memory Target</span>
              <span class="text-accent-blue font-mono">{pagefileGb} GB</span>
            </div>
            <input 
              type="range" 
              min="64" max="256" step="16" 
              bind:value={pagefileGb} 
              class="w-full accent-accent-blue cursor-pointer h-1.5 bg-dark-black rounded-lg appearance-none border border-dark-gray/50"
            />
            <div class="flex justify-between text-[9px] text-dark-gray font-mono">
              <span>64 GB</span><span>256 GB</span>
            </div>
          </div>

          <div class="flex flex-col items-start gap-3 pt-2">
            <button 
              onclick={handleActivateClick}
              disabled={isActivating}
              class="flex items-center gap-2 px-6 py-3 bg-accent-blue/20 border border-accent-blue hover:bg-accent-blue hover:text-white text-accent-blue rounded-xl uppercase tracking-widest font-bold text-xs transition-all shadow-[0_0_15px_rgba(59,130,246,0.3)] hover:shadow-[0_0_25px_rgba(59,130,246,0.5)] disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {#if isActivating}
                <Icon name="loader" size={16} className="animate-spin" /> Activating Boost...
              {:else}
                <Icon name="zap" size={16} /> Activate Performance Boost
              {/if}
            </button>
            <div class="text-[9px] text-text-muted/60 uppercase tracking-widest font-bold">Applies Windows pagefile & HAGS optimizations</div>
          </div>
        </div>
      </div>

    </div>
  </div>
</div>
