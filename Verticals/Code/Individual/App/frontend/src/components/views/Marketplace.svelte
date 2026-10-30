<script lang="ts">
  import Icon from '../icons/Icon.svelte';
  import { onMount } from 'svelte';
  import { invoke } from '@tauri-apps/api/core';
  import { showToast } from '../../lib/store';

  export interface PluginItem {
    id: string;
    name: string;
    description: string;
    version: string;
    author: string;
    icon?: string;
    status?: 'Available' | 'Installing...' | 'Installed' | 'Failed';
    tags?: string[];
  }

  let registry = $state<PluginItem[]>([]);
  let isLoading = $state(true);
  let searchQuery = $state('');
  let selectedTag = $state('all');

  const INSTALLED_MCP_KEY = 'krone_installed_mcps';

  function getInstalledIds(): Set<string> {
    if (typeof window === 'undefined') return new Set();
    try {
      const data = localStorage.getItem(INSTALLED_MCP_KEY);
      return data ? new Set(JSON.parse(data)) : new Set();
    } catch {
      return new Set();
    }
  }

  function saveInstalledId(id: string) {
    if (typeof window === 'undefined') return;
    try {
      const current = getInstalledIds();
      current.add(id);
      localStorage.setItem(INSTALLED_MCP_KEY, JSON.stringify(Array.from(current)));
    } catch {}
  }

  onMount(async () => {
    try {
      const raw: any = await invoke('fetch_marketplace_registry');
      const installed = getInstalledIds();
      if (Array.isArray(raw)) {
        registry = raw.map(p => ({
          ...p,
          status: installed.has(p.id) ? 'Installed' : (p.status || 'Available')
        }));
      } else {
        registry = [];
      }
    } catch (e) {
      console.warn('Failed to fetch marketplace registry:', e);
      registry = [];
    } finally {
      isLoading = false;
    }
  });

  async function installPlugin(id: string) {
    const target = registry.find(p => p.id === id);
    if (!target) return;
    target.status = 'Installing...';
    registry = [...registry];

    try {
      await invoke('install_mcp', { pluginId: id });
      target.status = 'Installed';
      saveInstalledId(id);
      showToast(`${target.name} v${target.version} installed successfully.`, 'success', 'MCP Installed');
    } catch (e: any) {
      target.status = 'Failed';
      const err = typeof e === 'string' ? e : (e?.message || 'Plugin installation failed.');
      showToast(err, 'error', `Installation Failed: ${target.name}`);
    }
    registry = [...registry];
  }

  let allTags = $derived.by(() => {
    const tags = new Set<string>();
    for (const p of registry) {
      for (const t of (p.tags || [])) tags.add(t);
    }
    return Array.from(tags).sort();
  });

  let filteredRegistry = $derived(
    registry.filter(p => {
      const matchesSearch = p.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
        p.description.toLowerCase().includes(searchQuery.toLowerCase());
      const matchesTag = selectedTag === 'all' || (p.tags || []).includes(selectedTag);
      return matchesSearch && matchesTag;
    })
  );

  const iconColors: Record<string, string> = {
    'folder':   '#3b82f6',
    'globe':    '#8b5cf6',
    'database': '#10b981',
    'server':   '#f59e0b',
    'anchor':   '#06b6d4',
    'shield':   '#ef4444',
    'activity': '#f97316',
    'git':      '#a855f7',
    'terminal': '#22d3ee',
    'cpu':      '#6366f1',
    'zap':      '#eab308',
    'plugin':   '#ec4899',
    'bug':      '#84cc16',
    'code':     '#38bdf8',
    'box':      '#94a3b8',
  };

  function getIconColor(plugin: PluginItem): string {
    if (plugin.status === 'Installed') return '#10b981';
    return iconColors[plugin.icon || 'box'] || '#3b82f6';
  }
</script>

<div class="absolute inset-0 flex flex-col bg-transparent">
  <div class="absolute inset-0 bg-grid-pattern opacity-[0.15] pointer-events-none mix-blend-overlay"></div>

  <!-- Header -->
  <div class="h-16 border-b-2 border-black flex items-center px-6 justify-between bg-transparent backdrop-blur-md z-10 shrink-0 shadow-lg">
    <div class="flex items-center gap-3 text-white uppercase tracking-widest font-bold text-sm">
      <Icon name="cpu" size={18} className="text-accent-blue glow-accent" />
      Zero-Knowledge Agent Registry
    </div>
    
    <div class="flex items-center gap-3">
      {#if allTags.length > 0}
        <div class="flex items-center gap-1 bg-black/60 border border-dark-gray rounded p-1">
          <button
            onclick={() => selectedTag = 'all'}
            class="px-2 py-0.5 text-[9px] font-bold uppercase tracking-widest rounded transition-colors {selectedTag === 'all' ? 'bg-accent-blue/20 text-accent-blue border border-accent-blue/50' : 'text-text-muted hover:text-white'}"
          >All</button>
          {#each allTags.slice(0, 5) as tag}
            <button
              onclick={() => selectedTag = selectedTag === tag ? 'all' : tag}
              class="px-2 py-0.5 text-[9px] font-bold uppercase tracking-widest rounded transition-colors {selectedTag === tag ? 'bg-accent-blue/20 text-accent-blue border border-accent-blue/50' : 'text-text-muted hover:text-white'}"
            >{tag}</button>
          {/each}
        </div>
      {/if}

      <div class="flex items-center bg-black/60 border border-dark-gray rounded px-3 py-1.5 focus-within:border-accent-blue transition-colors">
        <Icon name="search" size={14} className="text-text-muted mr-2" />
        <input 
          type="text" 
          bind:value={searchQuery}
          placeholder="Filter registry..." 
          class="bg-transparent border-none text-[10px] text-text-main placeholder-text-muted focus:outline-none uppercase tracking-widest font-bold w-48 font-mono"
        />
      </div>
    </div>
  </div>

  <div class="flex-1 overflow-y-auto p-8 relative z-10 custom-scrollbar">
    <div class="max-w-6xl mx-auto">
      {#if isLoading}
        <div class="flex flex-col items-center justify-center h-64 text-accent-blue">
          <Icon name="loader" size={32} className="animate-spin mb-4" />
          <div class="text-[10px] uppercase tracking-widest font-bold font-mono">Syncing Offline Agent Registry...</div>
        </div>
      {:else if registry.length === 0}
        <div class="flex flex-col items-center justify-center h-64 text-text-muted">
          <Icon name="cloud-off" size={32} className="mb-4" />
          <div class="text-[10px] uppercase tracking-widest font-bold font-mono">No extensions currently installed.</div>
        </div>
      {:else}
        <div class="grid grid-cols-2 xl:grid-cols-3 gap-5">
          {#each filteredRegistry as plugin (plugin.id)}
            {@const accentColor = getIconColor(plugin)}
            <div class="tech-border bg-black/40 rounded-xl p-5 relative overflow-hidden group hover:border-accent-blue/60 transition-all duration-300 flex flex-col" style="box-shadow: 0 0 0 0 {accentColor}; transition: box-shadow 0.3s;">
              {#if plugin.status === 'Installed'}
                <div class="absolute inset-0 bg-gradient-to-br from-emerald-500/[0.06] to-transparent pointer-events-none rounded-xl"></div>
              {/if}

              <div class="flex items-start gap-4 mb-4 relative z-10">
                <div class="w-12 h-12 rounded-xl flex items-center justify-center shrink-0 relative overflow-hidden" 
                     style="background: linear-gradient(135deg, {accentColor}18, {accentColor}08); border: 1px solid {accentColor}40; box-shadow: 0 0 16px {accentColor}22;">
                  <Icon name={plugin.icon || 'box'} size={24} color={accentColor} />
                </div>

                <div class="flex-1 min-w-0">
                  <h3 class="text-sm font-bold text-white tracking-wide truncate">{plugin.name}</h3>
                  <div class="text-[9px] text-text-muted font-mono tracking-widest flex items-center gap-1.5 mt-0.5">
                    <span class="text-text-muted/70 truncate max-w-[90px]">{plugin.author}</span>
                    <span class="text-dark-gray">·</span>
                    <span class="font-bold" style="color: {accentColor}90">v{plugin.version}</span>
                  </div>
                  {#if plugin.status === 'Installed'}
                    <span class="inline-flex items-center gap-1 mt-1 px-1.5 py-0.5 rounded bg-emerald-500/10 border border-emerald-500/30 text-[8px] text-emerald-500 font-bold uppercase tracking-widest">
                      <div class="w-1 h-1 rounded-full bg-emerald-500 animate-pulse"></div>
                      Active
                    </span>
                  {/if}
                </div>
              </div>
              
              <p class="text-xs text-text-muted leading-relaxed mb-5 flex-1 relative z-10 line-clamp-2 font-mono">
                {plugin.description}
              </p>
              
              <div class="flex items-center justify-between border-t border-dark-gray/20 pt-3 relative z-10">
                <div class="flex items-center gap-1 flex-wrap">
                  {#each plugin.tags || [] as tag}
                    <span class="px-1.5 py-0.5 rounded text-[8px] uppercase tracking-widest font-bold" 
                          style="background: {accentColor}12; border: 1px solid {accentColor}30; color: {accentColor}cc">
                      {tag}
                    </span>
                  {/each}
                </div>
                
                <button 
                  onclick={() => installPlugin(plugin.id)}
                  disabled={plugin.status === 'Installing...' || plugin.status === 'Installed'}
                  class="px-3 py-1.5 rounded-lg text-[10px] uppercase tracking-widest font-bold transition-all flex items-center gap-1.5 border shrink-0 ml-2 font-mono
                    {plugin.status === 'Installed' ? 'bg-emerald-500/10 border-emerald-500/40 text-emerald-400 cursor-default' : 
                     plugin.status === 'Installing...' ? 'border-accent-blue/50 text-accent-blue cursor-wait opacity-70' : 
                     'bg-dark-black border-dark-gray text-text-main hover:text-white hover:border-accent-blue/70 hover:bg-accent-blue/10'}"
                >
                  {#if plugin.status === 'Installed'}
                    <Icon name="check" size={11} /> Installed
                  {:else if plugin.status === 'Installing...'}
                    <Icon name="loader" size={11} className="animate-spin" /> Installing
                  {:else}
                    <Icon name="download" size={11} /> Install
                  {/if}
                </button>
              </div>
            </div>
          {/each}
        </div>
      {/if}
    </div>
  </div>
</div>
