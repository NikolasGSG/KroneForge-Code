<script lang="ts">
  import Icon from '../icons/Icon.svelte';
  import { fade } from 'svelte/transition';

  let activeSection = $state<string>('intro');

  const sections = [
    { id: 'intro', title: 'Introduction', icon: 'zap' },
    { id: 'tri-model', title: 'Tri-Model & Arbitrage', icon: 'cpu' },
    { id: 'mcp-registry', title: '10X MCP Registry (63 Tools)', icon: 'plugin' },
    { id: 'virtual-staging', title: 'Virtual Staging & Bugbot', icon: 'git' },
    { id: 'next-edit', title: 'Next-Edit & Tab-to-Jump', icon: 'code' },
    { id: 'chat', title: 'Offline Chat & Council', icon: 'message-square' },
    { id: 'marketplace', title: 'Zero-Knowledge Registry', icon: 'box' },
    { id: 'hardware', title: 'Hardware Overdrive', icon: 'settings' }
  ];
</script>

<div class="absolute inset-0 flex flex-col bg-transparent">
  <div class="absolute inset-0 bg-grid-pattern opacity-[0.1] pointer-events-none mix-blend-overlay"></div>

  <!-- Header -->
  <div class="h-16 border-b border-dark-gray/50 flex items-center px-8 justify-between bg-dark-black/80 backdrop-blur-md z-10 shrink-0">
    <div>
      <h1 class="text-white text-lg font-bold tracking-wider flex items-center gap-3">
        <Icon name="help-circle" size={20} className="text-accent-blue" />
        KroneForge Code Architecture & Guide
      </h1>
      <p class="text-[10px] text-text-muted font-mono uppercase tracking-widest mt-0.5">Offline-First Enterprise AI Coding Suite</p>
    </div>
    <span class="text-[10px] px-2 py-0.5 rounded bg-accent-blue/15 text-accent-blue border border-accent-blue/30 font-mono font-bold">
      NEXT-GEN ARCHITECTURE
    </span>
  </div>

  <div class="flex-1 flex overflow-hidden relative z-10">
    <!-- Sidebar Navigation -->
    <div class="w-64 border-r border-dark-gray/50 bg-black/40 overflow-y-auto custom-scrollbar p-5 space-y-1">
      <h2 class="text-[10px] text-text-muted/60 uppercase tracking-widest font-bold mb-3 px-2 font-mono">Architecture Modules</h2>
      {#each sections as section}
        <button 
          onclick={() => activeSection = section.id}
          class="w-full text-left px-3.5 py-2.5 rounded-lg transition-all flex items-center gap-3 text-xs font-mono font-medium tracking-wide
            {activeSection === section.id 
              ? 'bg-accent-blue/15 text-white border border-accent-blue/40 shadow-[0_0_12px_rgba(59,130,246,0.2)]' 
              : 'text-text-muted border border-transparent hover:bg-dark-gray/30 hover:text-white'}"
        >
          <Icon name={section.icon} size={14} className={activeSection === section.id ? 'text-accent-blue' : ''} />
          {section.title}
        </button>
      {/each}
    </div>

    <!-- Main Content Area -->
    <div class="flex-1 overflow-y-auto custom-scrollbar p-8 bg-gradient-to-br from-transparent to-black/30 relative">
      <div class="max-w-4xl mx-auto pb-16 font-mono">
        {#if activeSection === 'intro'}
          <div transition:fade={{duration: 150}}>
            <h2 class="text-2xl font-bold text-white mb-4">Welcome to KroneForge Code</h2>
            <div class="text-xs text-text-muted space-y-4 leading-relaxed">
              <p class="text-text-main text-sm">
                KroneForge Code is an air-gapped, offline-first developer suite built on a triple-layer stack: high-performance Rust core (Merkle trees, streaming Myers diff, native Git), local Python AI Engine (tri-modal RAG, Priompt compiler, autonomous Bugbot), and a reactive Svelte 5 UI.
              </p>
              
              <div class="grid grid-cols-2 gap-4 mt-6">
                <div class="bg-dark-black border border-dark-gray/50 rounded-xl p-5">
                  <div class="w-8 h-8 rounded-lg bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 flex items-center justify-center mb-3">
                    <Icon name="shield" size={16} />
                  </div>
                  <h3 class="text-white font-bold mb-1">100% Air-Gapped Sovereignty</h3>
                  <p class="text-gray-400">Strict Content Security Policy allowing only local and loopback IPC (127.0.0.1:*). Zero telemetry leaks.</p>
                </div>
                
                <div class="bg-dark-black border border-dark-gray/50 rounded-xl p-5">
                  <div class="w-8 h-8 rounded-lg bg-purple-500/10 border border-purple-500/30 text-purple-400 flex items-center justify-center mb-3">
                    <Icon name="cpu" size={16} />
                  </div>
                  <h3 class="text-white font-bold mb-1">Dynamic Hardware Profiler</h3>
                  <p class="text-gray-400">Automatic detection of dedicated VRAM, host RAM, and unified memory with concurrent Tri-Model slot allocation.</p>
                </div>
              </div>
            </div>
          </div>
        {:else if activeSection === 'tri-model'}
          <div transition:fade={{duration: 150}}>
            <h2 class="text-2xl font-bold text-white mb-4">Pillar 1: Hardware-Aware Tri-Model Router</h2>
            <div class="text-xs text-text-muted space-y-4 leading-relaxed">
              <p class="text-text-main text-sm">
                Coordinates three concurrent inference slots optimized for low latency and high context:
              </p>
              <ul class="space-y-3 list-none p-0 mt-4">
                <li class="bg-black/50 border border-dark-gray/60 rounded-xl p-4">
                  <div class="font-bold text-white text-xs mb-1 text-accent-blue">Slot 1: Pinned Edge Co-Pilot (≤4 GB VRAM)</div>
                  <div>Continuous Next-Edit Prediction & FIM (sweepai/sweep-next-edit-1.5B, Zed Zeta 2.1) at &lt;50ms response latency.</div>
                </li>
                <li class="bg-black/50 border border-dark-gray/60 rounded-xl p-4">
                  <div class="font-bold text-white text-xs mb-1 text-purple-400">Slot 2: Primary Interactive Daily Driver (12–24 GB VRAM)</div>
                  <div>Qwen2.5-Coder 32B, Codestral 22B, Phi-4 reasoning for day-to-day code refactoring and interactive chats.</div>
                </li>
                <li class="bg-black/50 border border-dark-gray/60 rounded-xl p-4">
                  <div class="font-bold text-white text-xs mb-1 text-emerald-400">Slot 3: Heavy Asynchronous Agent & Off-Peak Arbitrage</div>
                  <div>DeepSeek V4.1 Flash background queue with automatic 50% discount scheduler outside peak weekday windows.</div>
                </li>
              </ul>
            </div>
          </div>
        {:else if activeSection === 'mcp-registry'}
          <div transition:fade={{duration: 150}}>
            <h2 class="text-2xl font-bold text-white mb-4">Pillar 7: 10X MCP Registry Expansion (63 Tools)</h2>
            <div class="text-xs text-text-muted space-y-4 leading-relaxed">
              <p class="text-text-main text-sm">
                63 production-grade MCP tools across 10 specialized domain packs with complete JSON Schema validation:
              </p>
              <div class="grid grid-cols-2 gap-3 mt-4">
                <div class="bg-dark-black border border-dark-gray/40 rounded-lg p-3">
                  <span class="text-cyan-400 font-bold block mb-1">Pack 1: AST Refactor (8 tools)</span>
                  <span>Tree-sitter structural editing, symbol renaming, AST diffing.</span>
                </div>
                <div class="bg-dark-black border border-dark-gray/40 rounded-lg p-3">
                  <span class="text-cyan-400 font-bold block mb-1">Pack 2: Git & VCS (8 tools)</span>
                  <span>Virtual shadow branch staging, atomic commits, predictive bisect.</span>
                </div>
                <div class="bg-dark-black border border-dark-gray/40 rounded-lg p-3">
                  <span class="text-cyan-400 font-bold block mb-1">Pack 3: LSP & Compiler (7 tools)</span>
                  <span>Incremental cargo check, tsc --noEmit, ruff lint, type hierarchy.</span>
                </div>
                <div class="bg-dark-black border border-dark-gray/40 rounded-lg p-3">
                  <span class="text-cyan-400 font-bold block mb-1">Pack 4: DB & Vector (7 tools)</span>
                  <span>LanceDB HNSW dense search, BM25 lexical search, reranker cache.</span>
                </div>
                <div class="bg-dark-black border border-dark-gray/40 rounded-lg p-3">
                  <span class="text-cyan-400 font-bold block mb-1">Pack 5: MicroVM Runtime (6 tools)</span>
                  <span>Isolated sandbox execution, VRAM allocation profiling, SHM telemetry.</span>
                </div>
                <div class="bg-dark-black border border-dark-gray/40 rounded-lg p-3">
                  <span class="text-cyan-400 font-bold block mb-1">Packs 6-10: Testing, UI, Sec, Arch</span>
                  <span>Unit synthesis, DOM snapshots, secret scanning, episodic memory.</span>
                </div>
              </div>
            </div>
          </div>
        {:else if activeSection === 'virtual-staging'}
          <div transition:fade={{duration: 150}}>
            <h2 class="text-2xl font-bold text-white mb-4">Pillar 2 & 6: Virtual Staging Area & Autonomous Bugbot</h2>
            <div class="text-xs text-text-muted space-y-4 leading-relaxed">
              <p class="text-text-main text-sm">
                Zero Working Tree Corruption: edits are staged into in-memory shadow branches and validated by Bugbot before disk mutation.
              </p>
              <div class="bg-black/40 border border-dark-gray rounded-xl p-5 space-y-2 mt-4">
                <div class="text-white font-bold text-xs">Quality Gate Verification Loop</div>
                <p>Bugbot automatically reviews AST diffs against contract rules, detects breaking API signatures, and synthesizes one-click fixes.</p>
              </div>
            </div>
          </div>
        {:else if activeSection === 'next-edit'}
          <div transition:fade={{duration: 150}}>
            <h2 class="text-2xl font-bold text-white mb-4">Pillar 6: Next-Edit Prediction & Tab-to-Jump</h2>
            <div class="text-xs text-text-muted space-y-4 leading-relaxed">
              <p class="text-text-main text-sm">
                Rolling ring-buffer of user edits supporting Sweep rewrite windows, Zed Zeta 2.1, and Codestral suffix/prefix prompts with distance badges.
              </p>
            </div>
          </div>
        {:else}
          <div transition:fade={{duration: 150}}>
            <h2 class="text-2xl font-bold text-white mb-4">{sections.find(s => s.id === activeSection)?.title}</h2>
            <p class="text-xs text-text-muted leading-relaxed">
              Refer to KroneForge system documentation or consult the Code Assistant in Ask mode.
            </p>
          </div>
        {/if}
      </div>
    </div>
  </div>
</div>
