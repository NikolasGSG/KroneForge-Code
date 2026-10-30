<script lang="ts">
  import { activeTab } from '../lib/store';
  import GlobalSettings from './views/GlobalSettings.svelte';
  import LeftSidebar from './layout/LeftSidebar.svelte';
  import Marketplace from './views/Marketplace.svelte';
  import HardwareOverdrive from './views/HardwareOverdrive.svelte';
  import SwarmCanvas from './views/SwarmCanvas.svelte';
  import HelpView from './views/HelpView.svelte';

  let initialized = $state(true);
</script>

<main class="w-full h-screen bg-[#020408] text-white flex overflow-hidden font-sans">
  {#if !initialized}
    <div class="flex-1 flex items-center justify-center">
      <div class="animate-spin rounded-full h-12 w-12 border-b-2 border-purple-500"></div>
    </div>
  {:else}
    <LeftSidebar />
    <div class="flex-1 flex flex-col relative">
      <div class="absolute inset-0 bg-gradient-to-br from-purple-500/5 to-transparent pointer-events-none"></div>
      
      {#if $activeTab === 'swarm-canvas'}
        <SwarmCanvas />
      {:else if $activeTab === 'marketplace'}
        <Marketplace />
      {:else if $activeTab === 'hardware'}
        <HardwareOverdrive />
      {:else if $activeTab === 'settings'}
        <GlobalSettings />
      {:else if $activeTab === 'help'}
        <HelpView />
      {:else}
        <div class="flex-1 flex items-center justify-center flex-col gap-4 text-center">
          <div class="w-16 h-16 rounded-2xl bg-dark-gray/30 flex items-center justify-center border border-gray-800">
            <svg class="w-8 h-8 text-gray-500" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 11H5m14 0a2 2 0 012 2v6a2 2 0 01-2 2H5a2 2 0 01-2-2v-6a2 2 0 012-2m14 0V9a2 2 0 00-2-2M5 11V9a2 2 0 002-2m0 0V5a2 2 0 012-2h6a2 2 0 012 2v2M7 7h10" /></svg>
          </div>
          <h2 class="text-xl font-bold text-gray-400 tracking-wide">Development in Progress</h2>
          <p class="text-sm text-gray-500 max-w-sm">The {$activeTab} dashboard is currently under active development.</p>
        </div>
      {/if}
    </div>
  {/if}
</main>
