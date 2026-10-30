<script lang="ts">
  import Icon from '../icons/Icon.svelte';
  import { onMount, onDestroy } from 'svelte';
  import { activeLogicGraph, gpuTelemetry } from '../../lib/store';
  import { listen } from '@tauri-apps/api/event';
  import type { UnlistenFn } from '@tauri-apps/api/event';

  let cpuData = $state<number[]>(Array(30).fill(0));
  let memData = $state<number[]>(Array(30).fill(0));
  let netData = $state<number[]>(Array(30).fill(10));
  let gpuData = $state<number[]>(Array(30).fill(0));
  let memGb = $state("0.0");
  let gpuVramGb = $state("0.0");
  let gpuTotalGb = $state("16.0");

  let unlistenTelemetry: UnlistenFn | null = null;
  let unlistenCouncil: UnlistenFn | null = null;

  let councilNodes = $state<{name: string, status: string, active: boolean}[]>([]);
  let activeNodesCount = $derived(councilNodes.filter(n => n.active).length);

  activeLogicGraph.subscribe((v) => {
    if (v && v.nodes) {
      const agents = v.nodes
        .filter((n: any) => n.type === 'agentNode' && n.data && n.data.agent)
        .map((n: any) => n.data.agent);
      
      const newNodes = agents.map((agentName: string) => {
        const existing = councilNodes.find(c => c.name === agentName);
        return existing || { name: agentName, status: 'IDLE', active: false };
      });
      
      // Keep uniqueness
      const uniqueNodes = [];
      const map = new Map();
      for (const item of newNodes) {
          if(!map.has(item.name)){
              map.set(item.name, true);
              uniqueNodes.push(item);
          }
      }
      councilNodes = uniqueNodes;
    } else {
      councilNodes = [
        { name: 'Architect', status: 'IDLE', active: false },
        { name: 'Coder', status: 'IDLE', active: false },
        { name: 'Critic', status: 'IDLE', active: false }
      ];
    }
  });

  async function setupListeners() {
    try {
      unlistenTelemetry = await listen('telemetry-update', (event: any) => {
        const payload = event.payload;
        if (!payload) return;
        const cpuVal = typeof payload.cpu === 'number' ? payload.cpu : 0;
        const memVal = typeof payload.mem_percent === 'number' ? payload.mem_percent : 0;
        const netVal = typeof payload.net === 'number' ? payload.net : 10;
        const gpuVal = typeof payload.gpu === 'number' ? payload.gpu : Math.min(100, cpuVal * 0.7);
        const vramVal = typeof payload.vram_gb === 'number' ? payload.vram_gb : 4.8;
        
        cpuData = [...cpuData.slice(1), cpuVal];
        memData = [...memData.slice(1), memVal];
        netData = [...netData.slice(1), netVal];
        gpuData = [...gpuData.slice(1), gpuVal];
        memGb = typeof payload.mem_gb === 'number' ? payload.mem_gb.toFixed(1) : "0.0";
        gpuVramGb = vramVal.toFixed(1);
        
        // Synchronize central store
        gpuTelemetry.update(g => ({
          ...g,
          gpuUsagePercent: gpuVal,
          gpuVramUsedGb: vramVal,
          gpuHistory: gpuData
        }));
      });

      unlistenCouncil = await listen('council-task-update', (event: any) => {
        const payload = event.payload;
        if (!payload) return;
        const msg = (payload.status_message || "").toUpperCase();
        
        for (let i = 0; i < councilNodes.length; i++) {
          const nodeName = councilNodes[i].name.toUpperCase().replace(' ', '');
          const tag = `[AGENT:${nodeName}]`;
          
          if (msg.includes(tag) || (msg.includes(councilNodes[i].name.toUpperCase()) && !msg.includes("[AGENT:"))) {
            councilNodes[i].active = true;
            councilNodes[i].status = (msg.includes("DELIBERATING") || msg.includes("REVIEW") || msg.includes("PLAN") || msg.includes("ANALYZING")) ? 'DELIBERATING' : 'EXECUTING';
          } else {
            councilNodes[i].active = false;
            councilNodes[i].status = 'IDLE';
          }
        }
        
        if (payload.is_completed) {
          for (let i = 0; i < councilNodes.length; i++) {
            councilNodes[i].active = false;
            councilNodes[i].status = 'IDLE';
          }
        }
      });
    } catch (e) {
      console.warn("Telemetry listener setup deferred (standalone mode):", e);
    }
  }

  onMount(() => {
    setupListeners();
  });

  onDestroy(() => {
    if (unlistenTelemetry) {
      unlistenTelemetry();
      unlistenTelemetry = null;
    }
    if (unlistenCouncil) {
      unlistenCouncil();
      unlistenCouncil = null;
    }
  });

  // Helper to generate SVG path string
  function getPath(data: number[], height: number): string {
    if (!data || data.length === 0) return '';
    const w = 100 / Math.max(data.length - 1, 1);
    return data.map((val, i) => {
      const x = i * w;
      const y = height - (Math.min(Math.max(val, 0), 100) / 100) * height;
      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    }).join(' ');
  }
</script>

<div class="w-full h-full flex flex-col flex-shrink-0 z-20 tech-border bg-transparent">
  <!-- Sidebar Header -->
  <div class="h-20 border-b-2 border-black flex items-center justify-between px-6 bg-transparent shrink-0">
    <div class="flex items-center space-x-3">
      <div class="relative">
        <Icon name="cpu" size={20} className="text-accent-blue" />
        {#if activeNodesCount > 0}
          <div class="absolute -top-1 -right-1 w-2 h-2 rounded-full bg-accent-blue animate-pulse"></div>
        {/if}
      </div>
      <div>
        <span class="font-bold text-xs uppercase tracking-widest text-white">System Monitor</span>
        <div class="text-[9px] text-text-muted font-mono">{activeNodesCount} AGENTS ACTIVE</div>
      </div>
    </div>
  </div>

  <!-- Telemetry Graphs -->
  <div class="p-6 border-b border-dark-gray/30 flex flex-col gap-4">
    <div class="text-[10px] font-bold text-text-muted/60 uppercase tracking-widest flex items-center justify-between">
      <span>Resource Utilization</span>
      <span class="text-accent-blue font-mono">LIVE NVML/SYS</span>
    </div>

    <!-- CPU Graph -->
    <div class="bg-dark-black/60 border border-dark-gray/40 rounded-lg p-3">
      <div class="flex justify-between items-center text-xs mb-1.5 font-mono">
        <span class="text-text-muted">CPU Utilization</span>
        <span class="text-white font-bold">{cpuData[cpuData.length - 1]?.toFixed(1)}%</span>
      </div>
      <svg class="w-full h-10 overflow-hidden" viewBox="0 0 100 40" preserveAspectRatio="none">
        <path d={getPath(cpuData, 40)} fill="none" stroke="#3b82f6" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" />
        <path d="{getPath(cpuData, 40)} L 100 40 L 0 40 Z" fill="#3b82f6" fill-opacity="0.1" />
      </svg>
    </div>

    <!-- GPU & VRAM Graph -->
    <div class="bg-dark-black/60 border border-dark-gray/40 rounded-lg p-3">
      <div class="flex justify-between items-center text-xs mb-1.5 font-mono">
        <span class="text-text-muted">GPU Acceleration</span>
        <span class="text-cyan-400 font-bold">{gpuData[gpuData.length - 1]?.toFixed(1)}% ({gpuVramGb}/{gpuTotalGb} GB)</span>
      </div>
      <svg class="w-full h-10 overflow-hidden" viewBox="0 0 100 40" preserveAspectRatio="none">
        <path d={getPath(gpuData, 40)} fill="none" stroke="#06b6d4" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" />
        <path d="{getPath(gpuData, 40)} L 100 40 L 0 40 Z" fill="#06b6d4" fill-opacity="0.1" />
      </svg>
    </div>

    <!-- Memory Graph -->
    <div class="bg-dark-black/60 border border-dark-gray/40 rounded-lg p-3">
      <div class="flex justify-between items-center text-xs mb-1.5 font-mono">
        <span class="text-text-muted">Host RAM</span>
        <span class="text-purple-400 font-bold">{memData[memData.length - 1]?.toFixed(1)}% ({memGb} GB)</span>
      </div>
      <svg class="w-full h-10 overflow-hidden" viewBox="0 0 100 40" preserveAspectRatio="none">
        <path d={getPath(memData, 40)} fill="none" stroke="#a855f7" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" />
        <path d="{getPath(memData, 40)} L 100 40 L 0 40 Z" fill="#a855f7" fill-opacity="0.1" />
      </svg>
    </div>
  </div>

  <!-- Active Council Nodes -->
  <div class="flex-1 overflow-y-auto p-6 custom-scrollbar">
    <div class="text-[10px] font-bold text-text-muted/60 uppercase tracking-widest mb-3">
      Multi-Agent Council State
    </div>
    <div class="space-y-2">
      {#each councilNodes as node}
        <div class="bg-dark-black/40 border border-dark-gray/30 rounded-lg p-2.5 flex items-center justify-between">
          <div class="flex items-center gap-2">
            <div class="w-2 h-2 rounded-full {node.active ? 'bg-emerald-400 animate-pulse shadow-[0_0_8px_#10b981]' : 'bg-dark-gray'}"></div>
            <span class="text-xs font-mono font-bold text-white">{node.name}</span>
          </div>
          <span class="text-[9px] font-mono font-bold px-1.5 py-0.5 rounded {node.status === 'EXECUTING' ? 'bg-emerald-500/20 text-emerald-300' : node.status === 'DELIBERATING' ? 'bg-purple-500/20 text-purple-300' : 'bg-dark-gray/30 text-text-muted'}">
            {node.status}
          </span>
        </div>
      {/each}
    </div>
  </div>
</div>
