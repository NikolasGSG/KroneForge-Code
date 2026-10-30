<script lang="ts">
  import Icon from '../icons/Icon.svelte';
  import { activeTab, globalWorkspace } from '../../lib/store';
  import { t } from '../../lib/i18n';
  import { invoke } from '@tauri-apps/api/core';
  import { open } from '@tauri-apps/plugin-dialog';
  import { onMount } from 'svelte';
  import logoImg from '../../assets/logo.png';

  interface TabItem { id: string; icon: string; label: string; badge?: string; color?: string; }
  interface MenuGroup { title: string; items: TabItem[]; }

  const menuGroups: MenuGroup[] = [
    {
      title: 'ENTERPRISE AUTOMATION',
      items: [
        { id: 'ci-cd', icon: 'zap', label: 'Self-Healing CI/CD', badge: 'PRO', color: 'text-blue-400' },
        { id: 'architecture', icon: 'layers', label: 'Architecture Canvas', badge: 'PRO', color: 'text-purple-400' },
        { id: 'time-travel', icon: 'clock', label: 'Git Time-Travel', badge: 'PRO', color: 'text-teal-400' },
        { id: 'red-team', icon: 'shield', label: 'Zero-Day Sandbox', badge: 'PRO', color: 'text-red-400' }
      ]
    },
    {
      title: 'DEVELOPMENT',
      items: [
        { id: 'chat', icon: 'message-square', label: 'Code Assistant' },
        { id: 'virtual-staging', icon: 'git', label: 'Virtual Staging & Bugbot', badge: 'NEXT-GEN', color: 'text-purple-400' },
        { id: 'mcp-registry', icon: 'plugin', label: '10X MCP Registry (63 Tools)', badge: '63 TOOLS', color: 'text-cyan-400' },
        { id: 'sandbox', icon: 'code', label: 'Live Sandbox' },
        { id: 'logic-builder', icon: 'logic-builder', label: 'Logic Builder' },
        { id: 'file-graph', icon: 'folder', label: 'Codebase Graph' },
      ]
    },
    {
      title: 'SYSTEM CONTROL',
      items: [
        { id: 'tri-model', icon: 'cpu', label: 'Tri-Model Router & Arbitrage', badge: '50% OFF', color: 'text-emerald-400' },
        { id: 'marketplace', icon: 'cpu', label: 'Agent Registry' },
        { id: 'hardware', icon: 'zap', label: 'Hardware Engine' },
        { id: 'settings', icon: 'settings', label: 'Settings' },
        { id: 'help', icon: 'help-circle', label: 'Help & Docs' }
      ]
    }
  ];

  let osUser = $state('Fetching...');
  let isAuth = $state(false);

  onMount(async () => {
    try {
      const authState = await invoke<any>('verify_os_auth');
      if (authState) { 
        osUser = authState.username || 'Local User'; 
        isAuth = Boolean(authState.authenticated); 
      }
    } catch {
      osUser = 'Local_Offline'; 
      isAuth = false;
    }
  });

  async function selectWorkspace() {
    try {
      const selected = await open({ directory: true, multiple: false });
      if (selected && typeof selected === 'string') {
        $globalWorkspace = selected;
      }
    } catch (e) {
      console.error("Failed to select workspace directory:", e);
    }
  }
</script>

<div class="w-full h-full flex flex-col flex-shrink-0 z-20 tech-border relative bg-transparent">
  <!-- Brand Logo Area -->
  <div class="h-20 flex items-center px-6 border-b-2 border-black space-x-4 shrink-0 bg-transparent">
    <img src={logoImg} alt="KroneForge Logo" class="w-10 h-10 object-contain drop-shadow-[0_0_10px_rgba(59,130,246,0.5)]" />
    <div class="flex flex-col">
      <span class="font-bold text-base tracking-wide text-white">KroneForge Code</span>
      <span class="text-[10px] text-accent-blue font-bold tracking-widest leading-none mt-1">INDIVIDUAL SUITE</span>
    </div>
  </div>

  <!-- Navigation Groups -->
  <div class="flex-1 overflow-y-auto py-6 space-y-8 custom-scrollbar relative">
    {#each menuGroups as group}
      <div class="px-4 relative z-10">
        {#if group.title}
          <h3 class="text-[10px] font-bold text-text-muted/60 uppercase tracking-widest mb-3 px-2 flex items-center gap-2">
            <div class="w-1.5 h-1.5 rounded-full border border-text-muted/40"></div>
            {group.title}
          </h3>
        {/if}
        <div class="space-y-1">
          {#each group.items as tab}
            <button 
              onclick={() => $activeTab = tab.id}
              class="w-full flex items-center px-3 py-2.5 rounded-lg transition-all border {$activeTab === tab.id ? 'bg-accent-blue/15 border-accent-blue/40 text-white shadow-[0_0_12px_rgba(59,130,246,0.2)]' : 'border-transparent text-text-muted hover:text-white hover:bg-white/5'}"
            >
              <div class="w-6 h-6 flex items-center justify-center rounded bg-black/40 mr-3 shrink-0 {$activeTab === tab.id ? 'text-accent-blue' : (tab.color || 'text-gray-400')}">
                <Icon name={tab.icon} size={14} />
              </div>
              
              <span class="text-xs font-bold tracking-wide truncate">{tab.label}</span>
              
              {#if tab.badge}
                <span class="ml-auto px-1.5 py-0.5 text-[9px] font-black uppercase rounded {$activeTab === tab.id ? 'bg-accent-blue text-white' : 'bg-dark-gray/60 text-text-muted'}">
                  {tab.badge}
                </span>
              {/if}
            </button>
          {/each}
        </div>
      </div>
    {/each}
  </div>

  <!-- Bottom Profile/Settings -->
  <div class="p-4 border-t border-black shrink-0 bg-black/40 flex flex-col gap-3 backdrop-blur-md">
    <button onclick={selectWorkspace} class="w-full py-2.5 bg-dark-black border border-dark-gray hover:border-accent-blue text-text-muted hover:text-white rounded-lg text-[10px] font-bold uppercase tracking-widest transition-colors flex items-center justify-center gap-2 group">
      <Icon name="folder" size={14} className="group-hover:text-accent-blue transition-colors" /> 
      <span class="truncate max-w-[120px]">{$globalWorkspace ? $globalWorkspace.split(/[\\/]/).pop() : 'Set Active Workspace'}</span>
    </button>
    <div class="flex items-center justify-between px-2">
      <div class="flex items-center gap-2">
        <div class="w-2 h-2 rounded-full {isAuth ? 'bg-emerald-500 shadow-[0_0_8px_#10b981]' : 'bg-accent-blue shadow-[0_0_8px_#3b82f6]'}"></div>
        <span class="text-xs font-mono text-text-muted truncate max-w-[110px]">{osUser}</span>
      </div>
      <span class="text-[9px] px-1.5 py-0.5 rounded bg-black/60 border border-dark-gray text-text-muted uppercase font-bold tracking-widest">
        {isAuth ? 'VERIFIED' : 'LOCAL'}
      </span>
    </div>
  </div>
</div>
