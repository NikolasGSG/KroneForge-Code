<script lang="ts">
  import LeftSidebar from './components/layout/LeftSidebar.svelte';
  import Icon from './components/icons/Icon.svelte';
  import RightSidebar from './components/layout/RightSidebar.svelte';
  import ChatView from './components/chat/ChatView.svelte';
  
  import Marketplace from './components/views/Marketplace.svelte';
  import HardwareOverdrive from './components/views/HardwareOverdrive.svelte';
  import GlobalSettings from './components/views/GlobalSettings.svelte';
  import LogicBuilder from './components/views/LogicBuilder.svelte';
  import ImportModelModal from './components/views/ImportModelModal.svelte';
  import KroneSandbox from './components/views/KroneSandbox.svelte';
  import FileGraph from './components/views/FileGraph.svelte';
  import FirstRunOverlay from './components/views/FirstRunOverlay.svelte';
  import HelpView from './components/views/HelpView.svelte';
  import SelfHealingCI from './components/views/SelfHealingCI.svelte';
  import ArchitectureCanvas from './components/views/ArchitectureCanvas.svelte';
  import GitTimeTravel from './components/views/GitTimeTravel.svelte';
  import ZeroDaySandbox from './components/views/ZeroDaySandbox.svelte';
  import TriModelDashboard from './components/views/TriModelDashboard.svelte';
  import McpRegistryExplorer from './components/views/McpRegistryExplorer.svelte';
  import VirtualStagingDrawer from './components/views/VirtualStagingDrawer.svelte';
  import ModeSwitcherBar from './components/workflow/ModeSwitcherBar.svelte';
  import CustomModeStudioModal from './components/workflow/CustomModeStudioModal.svelte';
  import ToastNotificationManager from './components/layout/ToastNotificationManager.svelte';
  import { activeTab, isImportModalOpen, kroneFirstRunCompleted } from './lib/store';
  import { onMount } from 'svelte';

  let leftSidebarWidth = $state(256);
  let rightSidebarWidth = $state(320);
  
  let searchShortcutKey1 = $state('⌘');
  let searchShortcutKey2 = $state('P');
  let searchPlaceholder = $state('Universal Search (cmd+p)...');
  let searchModalOpen = $state(false);

  function handleKeydown(e: KeyboardEvent) {
    if ((e.ctrlKey || e.metaKey) && (e.key === 'p' || e.key === 'P')) {
      e.preventDefault();
      searchModalOpen = !searchModalOpen;
    }
    if (e.key === 'Escape' && searchModalOpen) {
      searchModalOpen = false;
    }
  }

  onMount(() => {
    if (navigator.platform.toUpperCase().indexOf('WIN') >= 0 || navigator.platform.toUpperCase().indexOf('LINUX') >= 0) {
      searchShortcutKey1 = 'CTRL';
      searchShortcutKey2 = 'P';
      searchPlaceholder = 'Universal Search (ctrl+p)...';
    }
  });
  
  let isDraggingLeft = $state(false);
  let isDraggingRight = $state(false);

  function handleMouseUp() {
    isDraggingLeft = false;
    isDraggingRight = false;
  }

  function handleMouseMove(e: MouseEvent) {
    if (isDraggingLeft) {
      leftSidebarWidth = Math.max(150, Math.min(e.clientX, 600));
    }
    if (isDraggingRight) {
      rightSidebarWidth = Math.max(200, Math.min(window.innerWidth - e.clientX, 800));
    }
  }
</script>

<svelte:window onmouseup={handleMouseUp} onmousemove={handleMouseMove} onkeydown={handleKeydown} />

<main class="h-screen w-screen flex flex-col bg-gradient-to-t from-[#020614] via-[#051329] to-[#0a1a3a] text-text-main overflow-hidden relative"
      style="cursor: {isDraggingLeft || isDraggingRight ? 'col-resize' : 'default'}">
  <!-- Actual Smoke Texture Overlay -->
  <img 
    src="/smoke.png" 
    alt="Smoke Texture" 
    class="absolute bottom-0 left-0 w-full h-[85vh] object-cover opacity-[0.03] mix-blend-screen pointer-events-none scale-105 -translate-y-2 grayscale brightness-[15%] drop-shadow-2xl"
  />

  <!-- Top Bar: Universal Search and Workflow Mode -->
  <div class="h-12 border-b-2 border-black flex items-center px-6 shrink-0 bg-black/40 backdrop-blur-md relative z-20 shadow-[0_2px_10px_rgba(0,0,0,0.5)] justify-between">
    <div class="flex items-center gap-2">
      <ModeSwitcherBar />
    </div>
    <div class="w-full max-w-xl relative flex items-center bg-dark-black border border-dark-gray rounded px-3 py-1.5 focus-within:border-accent-blue focus-within:shadow-[0_0_10px_rgba(59,130,246,0.2)] transition-all">
      <div class="text-text-muted/60 mr-2">
        <Icon name="search" size={14} />
      </div>
      <input 
        type="text" 
        placeholder={searchPlaceholder} 
        class="w-full bg-transparent border-none text-xs font-mono text-text-main placeholder-text-muted/50 focus:outline-none focus:ring-0 cursor-pointer"
        readonly
        onclick={() => searchModalOpen = true}
      />
      <div class="flex gap-1 ml-2">
        <span class="px-1.5 py-0.5 rounded bg-black border border-dark-gray text-[9px] text-text-muted font-bold">{searchShortcutKey1}</span>
        <span class="px-1.5 py-0.5 rounded bg-black border border-dark-gray text-[9px] text-text-muted font-bold">{searchShortcutKey2}</span>
      </div>
    </div>
  </div>

  <!-- Main Layout -->
  <div class="relative z-10 flex flex-1 min-h-0 w-full">
    <!-- Left Sidebar -->
    <div style="width: {leftSidebarWidth}px; min-width: 150px; max-width: 600px;" class="flex-shrink-0 flex flex-col border-r-2 border-black bg-black/20 overflow-hidden">
      <LeftSidebar />
    </div>

    <!-- Draggable Divider Left -->
    <button type="button" aria-label="Resize left sidebar" class="w-1 cursor-col-resize hover:bg-accent-blue/50 active:bg-accent-blue transition-colors z-30 shrink-0 border-none p-0 outline-none"
         onmousedown={() => isDraggingLeft = true}></button>

    <div class="flex-1 flex flex-col min-w-0">
      <!-- Main Area -->
      <div class="flex-1 relative min-h-0 flex flex-col">
        {#if $activeTab === 'chat'}
          <ChatView />
        {:else if $activeTab === 'marketplace'}
          <Marketplace />
        {:else if $activeTab === 'hardware'}
          <HardwareOverdrive />
        {:else if $activeTab === 'settings'}
          <GlobalSettings />
        {:else if $activeTab === 'logic-builder'}
          <LogicBuilder />
        {:else if $activeTab === 'sandbox'}
          <KroneSandbox />
        {:else if $activeTab === 'file-graph'}
          <FileGraph />
        {:else if $activeTab === 'help'}
          <HelpView />
        {:else if $activeTab === 'ci-cd'}
          <SelfHealingCI />
        {:else if $activeTab === 'architecture'}
          <ArchitectureCanvas />
        {:else if $activeTab === 'time-travel'}
          <GitTimeTravel />
        {:else if $activeTab === 'red-team'}
          <ZeroDaySandbox />
        {:else if $activeTab === 'tri-model'}
          <TriModelDashboard />
        {:else if $activeTab === 'mcp-registry'}
          <McpRegistryExplorer />
        {:else if $activeTab === 'virtual-staging'}
          <VirtualStagingDrawer />
        {/if}
      </div>

    </div>

    <!-- Draggable Divider Right -->
    <button type="button" aria-label="Resize right sidebar" class="w-1 cursor-col-resize hover:bg-accent-blue/50 active:bg-accent-blue transition-colors z-30 shrink-0 border-none p-0 outline-none"
         onmousedown={() => isDraggingRight = true}></button>

    <!-- Right Sidebar -->
    <div style="width: {rightSidebarWidth}px; min-width: 200px; max-width: 800px;" class="flex-shrink-0 flex flex-col bg-black/20 overflow-hidden border-l-2 border-black">
      <RightSidebar />
    </div>
  </div>

  {#if searchModalOpen}
    <div class="absolute inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-start justify-center pt-24 px-6">
      <div class="w-full max-w-2xl bg-[#05080e] border border-accent-blue/30 rounded-lg overflow-hidden shadow-[0_0_50px_rgba(59,130,246,0.15)] relative">
        <!-- Search Header -->
        <div class="flex items-center gap-3 px-4 py-3 border-b border-dark-gray/40">
          <Icon name="search" size={16} className="text-text-muted shrink-0" />
          <input 
            type="text"
            placeholder="Search files and folders by name..."
            class="flex-1 bg-transparent text-sm text-text-main placeholder-text-muted/50 focus:outline-none font-mono"
          />
          <button 
            onclick={() => searchModalOpen = false}
            class="text-text-muted hover:text-white transition-colors"
          >
            <Icon name="x" size={18} />
          </button>
        </div>
        <!-- Results hint -->
        <div class="p-4 text-center text-xs text-text-muted/50 font-mono">
          <div class="mb-2 flex items-center justify-center gap-2">
            <Icon name="folder" size={14} className="text-accent-blue/60" />
            File Graph for full folder navigation
          </div>
          <div class="text-[10px] text-text-muted/30">Type to filter files and folders across the open project</div>
          <div class="mt-3 flex items-center justify-center gap-3">
            <span class="px-2 py-0.5 rounded bg-dark-black border border-dark-gray text-[9px] text-text-muted font-bold">↑↓ Navigate</span>
            <span class="px-2 py-0.5 rounded bg-dark-black border border-dark-gray text-[9px] text-text-muted font-bold">↵ Open</span>
            <span class="px-2 py-0.5 rounded bg-dark-black border border-dark-gray text-[9px] text-text-muted font-bold">ESC Close</span>
          </div>
        </div>
      </div>
    </div>
  {/if}

  {#if $isImportModalOpen}
    <ImportModelModal />
  {/if}

  {#if !$kroneFirstRunCompleted}
    <FirstRunOverlay />
  {/if}
  <CustomModeStudioModal />
  <ToastNotificationManager />
</main>


