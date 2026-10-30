<script lang="ts">
  import Icon from '../icons/Icon.svelte';
  import { onMount, onDestroy } from 'svelte';
  import { activeLogicGraph } from '../../lib/store';
  import { listen } from '@tauri-apps/api/event';

  import type { UnlistenFn } from '@tauri-apps/api/event';

  let cpuData = $state(Array(30).fill(0));
  let memData = $state(Array(30).fill(0));
  let netData = $state(Array(30).fill(10));
  let memGb = $state("0.0");
  let unlistenTelemetryPromise: Promise<UnlistenFn>;
  let unlistenCouncilPromise: Promise<UnlistenFn>;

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

  onMount(() => {
    unlistenTelemetryPromise = listen('telemetry-update', (event: any) => {
      const payload = event.payload;
      cpuData = [...cpuData.slice(1), payload.cpu];
      memData = [...memData.slice(1), payload.mem_percent];
      netData = [...netData.slice(1), payload.net];
      memGb = payload.mem_gb.toFixed(1);
    });

    unlistenCouncilPromise = listen('council-task-update', (event: any) => {
      const payload = event.payload;
      const msg = (payload.status_message || "").toUpperCase();
      
      let foundAgent = false;
      for (let i = 0; i < councilNodes.length; i++) {
        const nodeName = councilNodes[i].name.toUpperCase().replace(' ', '');
        const tag = `[AGENT:${nodeName}]`;
        
        // Strict tag matching or fallback to old heuristic
        if (msg.includes(tag) || (msg.includes(councilNodes[i].name.toUpperCase()) && !msg.includes("[AGENT:"))) {
          councilNodes[i].active = true;
          councilNodes[i].status = (msg.includes("DELIBERATING") || msg.includes("REVIEW") || msg.includes("PLAN") || msg.includes("ANALYZING")) ? 'DELIBERATING' : 'EXECUTING';
          foundAgent = true;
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
  });

  onDestroy(() => {
    if (unlistenTelemetryPromise) unlistenTelemetryPromise.then(f => f());
    if (unlistenCouncilPromise) unlistenCouncilPromise.then(f => f());
  });

  // Helper to generate SVG path string
  function getPath(data: number[], height: number) {
    if (!data || data.length === 0) return '';
    const w = 100 / (data.length - 1);
    return data.map((val, i) => {
      const x = i * w;
      const y = height - (val / 100) * height;
      return `${i === 0 ? 'M' : 'L'} ${x} ${y}`;
    }).join(' ');
  }
</script>

<div class="w-full h-full flex flex-col flex-shrink-0 border-l-2 border-black shadow-[-4px_0_24px_rgba(0,0,0,0.8)] z-20 tech-border relative bg-transparent">
  <div class="absolute inset-0 bg-grid-pattern opacity-10 pointer-events-none"></div>

  <div class="h-16 px-4 shrink-0 border-b-2 border-black bg-transparent relative z-10 flex justify-between items-center">
    <h2 class="text-[10px] font-bold tracking-widest text-text-muted/80 uppercase flex items-center gap-2">
      <Icon name="activity" size={14} className="text-accent-blue" /> Telemetry & Diagnostics
    </h2>
    <div class="flex gap-1">
      <div class="w-1.5 h-1.5 rounded-sm bg-emerald-500 glow-accent"></div>
      <div class="w-1.5 h-1.5 rounded-sm bg-emerald-500 glow-accent"></div>
      <div class="w-1.5 h-1.5 rounded-sm bg-dark-gray"></div>
    </div>
  </div>

  <div class="p-4 flex-1 overflow-y-auto space-y-6 relative z-10 custom-scrollbar flex flex-col">
    
    <!-- Real-Time Resource Monitor (CPU & MEM) -->
    <div class="space-y-3 shrink-0">
      <h3 class="text-[9px] font-bold text-text-muted/60 uppercase tracking-widest">Hardware Subsystem</h3>
      
      <!-- CPU Chart -->
      <div class="bg-black/40 backdrop-blur-sm border border-dark-gray/30 rounded-lg p-3 shadow-[0_0_15px_rgba(0,0,0,0.5)] group hover:border-accent-blue/30 transition-all">
        <div class="flex justify-between items-center text-[10px] mb-2 uppercase font-bold tracking-widest">
          <span class="text-accent-blue/90">CPU Usage</span>
          <span class="text-white drop-shadow-[0_0_5px_rgba(255,255,255,0.8)]">{Math.round(cpuData[cpuData.length - 1])}%</span>
        </div>
        <div class="h-12 w-full relative overflow-hidden rounded-sm border-b border-accent-blue/20 bg-gradient-to-t from-accent-blue/5 to-transparent">
          <svg viewBox="0 0 100 40" class="w-full h-full preserve-aspect-none" preserveAspectRatio="none">
            <path d="{getPath(cpuData, 40)} L 100 40 L 0 40 Z" fill="rgba(56, 189, 248, 0.1)" />
            <path d="{getPath(cpuData, 40)}" fill="none" stroke="#38bdf8" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" class="drop-shadow-[0_0_3px_rgba(56,189,248,0.8)] transition-all duration-300"/>
          </svg>
        </div>
      </div>

      <!-- RAM Chart -->
      <div class="bg-black/40 backdrop-blur-sm border border-dark-gray/30 rounded-lg p-3 shadow-[0_0_15px_rgba(0,0,0,0.5)] group hover:border-orange-500/30 transition-all">
        <div class="flex justify-between items-center text-[10px] mb-2 uppercase font-bold tracking-widest">
          <span class="text-orange-500/90">Memory Usage</span>
          <span class="text-white drop-shadow-[0_0_5px_rgba(255,255,255,0.8)]">{memGb} GB</span>
        </div>
        <div class="h-12 w-full relative overflow-hidden rounded-sm border-b border-orange-500/20 bg-gradient-to-t from-orange-500/5 to-transparent">
          <svg viewBox="0 0 100 40" class="w-full h-full preserve-aspect-none" preserveAspectRatio="none">
            <path d="{getPath(memData, 40)} L 100 40 L 0 40 Z" fill="rgba(249, 115, 22, 0.1)" />
            <path d="{getPath(memData, 40)}" fill="none" stroke="#f97316" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" class="drop-shadow-[0_0_3px_rgba(249,115,22,0.8)] transition-all duration-300"/>
          </svg>
        </div>
      </div>
    </div>

    <!-- Council Architecture Status Matrix -->
    <div class="pt-4 border-t border-dark-gray/50 shrink-0 min-h-0 flex flex-col flex-1">
      <h3 class="text-[9px] font-bold text-text-muted/60 uppercase mb-3 tracking-widest flex justify-between shrink-0">
        <span>Council Nodes</span>
        <span class="text-accent-blue">{activeNodesCount} ACTIVE</span>
      </h3>
      <div class="flex-1 overflow-y-auto space-y-2 custom-scrollbar pr-1 pb-4">
        {#each councilNodes as node, i}
          <div class="flex items-center justify-between p-2.5 rounded-lg border {node.active ? 'bg-black/60 border-dark-gray shadow-[0_2px_10px_rgba(0,0,0,0.5)]' : 'bg-transparent border-transparent opacity-60'} transition-all">
            <div class="flex items-center gap-3">
              <div class="w-6 h-6 rounded flex items-center justify-center shrink-0 {node.status === 'EXECUTING' ? 'bg-emerald-500/20 text-emerald-500 border border-emerald-500/50 shadow-[0_0_8px_rgba(16,185,129,0.4)]' : node.status === 'DELIBERATING' ? 'bg-amber-500/20 text-amber-500 border border-amber-500/50 shadow-[0_0_8px_rgba(245,158,11,0.4)]' : 'bg-dark-gray/30 text-text-muted border border-dark-gray/50'}">
                <Icon name={node.name === 'Architect' ? 'git' : node.name === 'Coder' ? 'terminal' : node.name === 'Critic' ? 'search' : 'cpu'} size={12} />
              </div>
              <div class="flex flex-col">
                <span class="text-[10px] font-bold text-white uppercase tracking-wider">{node.name}</span>
                <span class="text-[8px] font-mono tracking-widest {node.status === 'EXECUTING' ? 'text-emerald-500' : node.status === 'DELIBERATING' ? 'text-amber-500 animate-pulse' : 'text-text-muted/50'}">{node.status}</span>
              </div>
            </div>
            {#if node.active}
              <div class="flex gap-1">
                <div class="w-1 h-3 rounded-sm bg-accent-blue/40 animate-pulse" style="animation-delay: {i * 0.1}s"></div>
                <div class="w-1 h-3 rounded-sm bg-accent-blue/60 animate-pulse" style="animation-delay: {i * 0.2}s"></div>
                <div class="w-1 h-3 rounded-sm bg-accent-blue/80 animate-pulse" style="animation-delay: {i * 0.3}s"></div>
              </div>
            {/if}
          </div>
        {/each}
      </div>
    </div>

  </div>
</div>
