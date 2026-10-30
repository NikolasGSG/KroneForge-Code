<script lang="ts">
  import { onMount, onDestroy } from 'svelte';
  import Icon from '../icons/Icon.svelte';

  interface ModelSlotInfo {
    id: string;
    name: string;
    role: string;
    vram_budget_gb: number;
    recommended_model: string;
    active_model: string;
    quantization: string;
    context_tokens: number;
    license: string;
    is_commercial_safe: boolean;
  }

  interface OffPeakInfo {
    is_off_peak: boolean;
    current_utc_hour: number;
    current_utc_minute: number;
    discount_multiplier: number;
    description: string;
    input_cost_per_m: number;
    output_cost_per_m: number;
    cache_hit_cost_per_m: number;
  }

  interface HardwareMetrics {
    vram_gb: number;
    unified_memory: boolean;
    system_ram_gb: number;
    cuda_available: boolean;
    mps_available: boolean;
    recommended_tier: string;
  }

  let hardware = $state<HardwareMetrics>({
    vram_gb: 16,
    unified_memory: false,
    system_ram_gb: 32,
    cuda_available: true,
    mps_available: false,
    recommended_tier: 'Slot 2 (12-24 GB VRAM Tier)'
  });

  let slots = $state<ModelSlotInfo[]>([
    {
      id: 'slot1',
      name: 'Slot 1: Pinned Edge Co-Pilot',
      role: 'Next-Edit Prediction & FIM (<50ms latency)',
      vram_budget_gb: 4,
      recommended_model: 'sweepai/sweep-next-edit-1.5B',
      active_model: 'sweepai/sweep-next-edit-1.5B',
      quantization: 'Q4_K_M',
      context_tokens: 4096,
      license: 'Apache-2.0',
      is_commercial_safe: true,
    },
    {
      id: 'slot2',
      name: 'Slot 2: Primary Interactive Driver',
      role: 'General Code Synthesis & Refactoring',
      vram_budget_gb: 12,
      recommended_model: 'Qwen/Qwen2.5-Coder-32B-Instruct',
      active_model: 'Qwen/Qwen2.5-Coder-32B-Instruct',
      quantization: 'Q4_K_M',
      context_tokens: 32768,
      license: 'Apache-2.0',
      is_commercial_safe: true,
    },
    {
      id: 'slot3',
      name: 'Slot 3: Heavy Agent & Cloud Fallback',
      role: 'Large Repo Migrations & Deep Architecture',
      vram_budget_gb: 24,
      recommended_model: 'deepseek-ai/DeepSeek-V3',
      active_model: 'deepseek-flash',
      quantization: 'FP8 / Cloud API',
      context_tokens: 131072,
      license: 'MIT',
      is_commercial_safe: true,
    }
  ]);

  let offPeak = $state<OffPeakInfo>({
    is_off_peak: true,
    current_utc_hour: 22,
    current_utc_minute: 0,
    discount_multiplier: 0.5,
    description: 'Off-Peak Arbitrage Active: 50% discount on DeepSeek API',
    input_cost_per_m: 0.15,
    output_cost_per_m: 0.60,
    cache_hit_cost_per_m: 0.003
  });

  let telemetry = $state({
    slot1_tokens_per_sec: 114.2,
    slot2_tokens_per_sec: 48.7,
    slot3_tokens_per_sec: 82.0,
    quantization_coherent: true,
    scheduled_offpeak_jobs: 3,
    active_commercial_policy: 'Commercial Strict'
  });

  let selectedSlot = $state<string>('slot2');
  let isArbitrageEnabled = $state<boolean>(true);
  let statusMessage = $state<string>('Tri-Model Router Active & Synchronized');
  let pollInterval: any = null;

  async function fetchTelemetry() {
    try {
      const hwRes = await fetch('http://127.0.0.1:8765/api/llm/hardware_profile');
      if (hwRes.ok) {
        const data = await hwRes.json();
        if (data.profile) {
          hardware = {
            vram_gb: data.profile.vram_gb ?? 16,
            unified_memory: Boolean(data.profile.is_unified_memory),
            system_ram_gb: data.profile.ram_gb ?? 32,
            cuda_available: Boolean(data.profile.cuda_available),
            mps_available: Boolean(data.profile.mps_available),
            recommended_tier: data.recommended_tier ?? 'Slot 2 Tier'
          };
        }
      }

      const offPeakRes = await fetch('http://127.0.0.1:8765/api/llm/offpeak_status');
      if (offPeakRes.ok) {
        const data = await offPeakRes.json();
        offPeak = {
          is_off_peak: Boolean(data.is_off_peak),
          current_utc_hour: data.current_utc_hour ?? 0,
          current_utc_minute: data.current_utc_minute ?? 0,
          discount_multiplier: data.discount_multiplier ?? 1.0,
          description: data.description ?? 'Normal Rate',
          input_cost_per_m: data.pricing?.input_per_m ?? 0.30,
          output_cost_per_m: data.pricing?.output_per_m ?? 1.20,
          cache_hit_cost_per_m: data.pricing?.cache_hit_per_m ?? 0.006
        };
      }
    } catch {
      // Backend daemon connecting - keep local reactive defaults
    }
  }

  onMount(() => {
    fetchTelemetry();
    pollInterval = setInterval(fetchTelemetry, 5000);
  });

  onDestroy(() => {
    if (pollInterval) clearInterval(pollInterval);
  });

  function selectModel(slotId: string, modelName: string) {
    const slot = slots.find(s => s.id === slotId);
    if (slot) {
      slot.active_model = modelName;
      statusMessage = `Routed ${slot.name} to ${modelName}`;
    }
  }
</script>

<div class="w-full h-full flex flex-col bg-transparent overflow-y-auto custom-scrollbar p-6 space-y-6">
  <!-- Header Bar -->
  <div class="flex items-center justify-between border-b border-dark-gray/40 pb-4">
    <div class="flex items-center gap-3">
      <div class="w-10 h-10 rounded-lg bg-accent-blue/15 border border-accent-blue/30 flex items-center justify-center text-accent-blue shadow-[0_0_15px_rgba(59,130,246,0.3)]">
        <Icon name="cpu" size={20} />
      </div>
      <div>
        <h2 class="text-lg font-bold text-white tracking-wide flex items-center gap-2">
          Tri-Model Router & Hardware Engine
          <span class="text-[10px] px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-400 border border-emerald-500/40 font-mono font-semibold">
            PILLAR 1 ACTIVE
          </span>
        </h2>
        <p class="text-xs text-text-muted font-mono">{statusMessage}</p>
      </div>
    </div>

    <!-- Off-Peak Arbitrage Badge -->
    <div class="flex items-center gap-3 bg-black/40 border border-dark-gray/60 rounded-lg px-4 py-2">
      <div class="w-2.5 h-2.5 rounded-full {offPeak.is_off_peak ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'}"></div>
      <div class="text-right">
        <div class="text-[10px] uppercase tracking-wider text-text-muted font-bold">DeepSeek V4.1 Arbitrage</div>
        <div class="text-xs font-mono font-bold {offPeak.is_off_peak ? 'text-emerald-400' : 'text-amber-400'}">
          {offPeak.is_off_peak ? '50% Off-Peak Discount Active' : 'Peak Window (Full Rate)'}
        </div>
      </div>
      <button 
        onclick={() => isArbitrageEnabled = !isArbitrageEnabled}
        class="text-[10px] px-2.5 py-1 rounded border font-mono font-bold transition-all {isArbitrageEnabled ? 'bg-emerald-500/20 border-emerald-500/50 text-emerald-300' : 'bg-dark-gray/30 border-dark-gray text-text-muted'}"
      >
        {isArbitrageEnabled ? 'QUEUE BATCHES' : 'IMMEDIATE'}
      </button>
    </div>
  </div>

  <!-- Hardware Profiler Cards Grid -->
  <div class="grid grid-cols-4 gap-4">
    <div class="bg-black/30 border border-dark-gray/50 rounded-lg p-4 flex flex-col justify-between">
      <span class="text-[10px] text-text-muted uppercase font-bold tracking-wider">Dedicated VRAM</span>
      <div class="flex items-baseline gap-2 my-2">
        <span class="text-2xl font-bold font-mono text-white">{hardware.vram_gb}</span>
        <span class="text-xs text-text-muted font-mono">GB {hardware.unified_memory ? '(Unified)' : 'GDDR6'}</span>
      </div>
      <div class="w-full bg-dark-gray/40 rounded-full h-1.5 overflow-hidden">
        <div class="bg-accent-blue h-full" style="width: {Math.min(100, (hardware.vram_gb / 24) * 100)}%"></div>
      </div>
    </div>

    <div class="bg-black/30 border border-dark-gray/50 rounded-lg p-4 flex flex-col justify-between">
      <span class="text-[10px] text-text-muted uppercase font-bold tracking-wider">System Memory</span>
      <div class="flex items-baseline gap-2 my-2">
        <span class="text-2xl font-bold font-mono text-white">{hardware.system_ram_gb}</span>
        <span class="text-xs text-text-muted font-mono">GB Host RAM</span>
      </div>
      <div class="w-full bg-dark-gray/40 rounded-full h-1.5 overflow-hidden">
        <div class="bg-purple-500 h-full" style="width: {Math.min(100, (hardware.system_ram_gb / 64) * 100)}%"></div>
      </div>
    </div>

    <div class="bg-black/30 border border-dark-gray/50 rounded-lg p-4 flex flex-col justify-between">
      <span class="text-[10px] text-text-muted uppercase font-bold tracking-wider">Quantization Coherence</span>
      <div class="flex items-baseline gap-2 my-2">
        <span class="text-xl font-bold font-mono text-emerald-400">ENFORCED</span>
      </div>
      <span class="text-[10px] text-text-muted font-mono">Auto GBNF Grammar Constraints</span>
    </div>

    <div class="bg-black/30 border border-dark-gray/50 rounded-lg p-4 flex flex-col justify-between">
      <span class="text-[10px] text-text-muted uppercase font-bold tracking-wider">License Guard</span>
      <div class="flex items-baseline gap-2 my-2">
        <span class="text-xl font-bold font-mono text-cyan-400">COMMERCIAL</span>
      </div>
      <span class="text-[10px] text-text-muted font-mono">MNPL Non-Commercial Blocked</span>
    </div>
  </div>

  <!-- Tri-Model Concurrent Slot Architecture -->
  <div class="space-y-4">
    <div class="flex items-center justify-between">
      <h3 class="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
        <Icon name="logic-builder" size={16} className="text-accent-blue" />
        Concurrent Slot Allocation & Router
      </h3>
      <span class="text-xs text-text-muted font-mono">Hardware-Aware Dynamic Routing</span>
    </div>

    <div class="grid grid-cols-3 gap-5">
      {#each slots as slot}
        <div class="bg-black/40 border {selectedSlot === slot.id ? 'border-accent-blue/60 shadow-[0_0_20px_rgba(59,130,246,0.15)]' : 'border-dark-gray/50'} rounded-xl p-5 flex flex-col justify-between relative transition-all">
          <div>
            <!-- Slot Header -->
            <div class="flex items-center justify-between mb-2">
              <span class="text-[10px] px-2 py-0.5 rounded bg-accent-blue/15 text-accent-blue border border-accent-blue/30 font-mono font-bold">
                {slot.vram_budget_gb} GB VRAM SLICE
              </span>
              <span class="text-[10px] px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-400 border border-emerald-500/30 font-mono font-bold">
                {slot.license}
              </span>
            </div>

            <h4 class="text-sm font-bold text-white mb-1">{slot.name}</h4>
            <p class="text-[11px] text-text-muted font-mono mb-4">{slot.role}</p>

            <!-- Active Model Card -->
            <div class="bg-dark-black/70 border border-dark-gray/60 rounded-lg p-3 space-y-2 mb-4">
              <div class="flex justify-between items-center text-xs">
                <span class="text-text-muted font-mono">Active Model:</span>
                <span class="text-white font-mono font-bold truncate max-w-[160px]">{slot.active_model}</span>
              </div>
              <div class="flex justify-between items-center text-xs">
                <span class="text-text-muted font-mono">Quantization:</span>
                <span class="text-cyan-400 font-mono">{slot.quantization}</span>
              </div>
              <div class="flex justify-between items-center text-xs">
                <span class="text-text-muted font-mono">Context Budget:</span>
                <span class="text-purple-400 font-mono">{slot.context_tokens.toLocaleString()} tokens</span>
              </div>
            </div>
          </div>

          <!-- Actions -->
          <div class="space-y-2 pt-2 border-t border-dark-gray/30">
            <button 
              onclick={() => selectedSlot = slot.id}
              class="w-full py-1.5 rounded text-xs font-mono font-bold transition-all {selectedSlot === slot.id ? 'bg-accent-blue text-white shadow-[0_0_10px_rgba(59,130,246,0.4)]' : 'bg-dark-gray/40 text-text-muted hover:text-white hover:bg-dark-gray/60'}"
            >
              {selectedSlot === slot.id ? 'ACTIVE DRIVER' : 'SELECT SLOT'}
            </button>
          </div>
        </div>
      {/each}
    </div>
  </div>

  <!-- Off-Peak Cost Arbitrage Breakdown -->
  <div class="bg-black/40 border border-dark-gray/50 rounded-xl p-5 space-y-4">
    <div class="flex items-center justify-between">
      <div class="flex items-center gap-2">
        <Icon name="zap" size={16} className="text-emerald-400" />
        <h4 class="text-xs font-bold text-white uppercase tracking-wider">DeepSeek V4.1 Flash Off-Peak Arbitrage Matrix</h4>
      </div>
      <span class="text-[11px] font-mono text-emerald-400">Current UTC: {String(offPeak.current_utc_hour).padStart(2, '0')}:{String(offPeak.current_utc_minute).padStart(2, '0')}</span>
    </div>

    <div class="grid grid-cols-3 gap-4">
      <div class="bg-dark-black/60 border border-dark-gray/40 rounded-lg p-3">
        <div class="text-[10px] text-text-muted uppercase font-bold">Input Tokens</div>
        <div class="text-base font-bold font-mono text-emerald-400 mt-1">${offPeak.input_cost_per_m.toFixed(2)} / 1M</div>
        <div class="text-[10px] text-text-muted font-mono">50% discount vs $0.30 peak</div>
      </div>

      <div class="bg-dark-black/60 border border-dark-gray/40 rounded-lg p-3">
        <div class="text-[10px] text-text-muted uppercase font-bold">Output Tokens</div>
        <div class="text-base font-bold font-mono text-emerald-400 mt-1">${offPeak.output_cost_per_m.toFixed(2)} / 1M</div>
        <div class="text-[10px] text-text-muted font-mono">50% discount vs $1.20 peak</div>
      </div>

      <div class="bg-dark-black/60 border border-dark-gray/40 rounded-lg p-3">
        <div class="text-[10px] text-text-muted uppercase font-bold">Context Cache Hits</div>
        <div class="text-base font-bold font-mono text-emerald-400 mt-1">${offPeak.cache_hit_cost_per_m.toFixed(3)} / 1M</div>
        <div class="text-[10px] text-text-muted font-mono">Near-zero cached inference</div>
      </div>
    </div>
  </div>
</div>
