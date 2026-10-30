<script lang="ts">
  import Icon from "../icons/Icon.svelte";
  import { invoke } from '@tauri-apps/api/core';
  import { onMount } from 'svelte';
  import { chatSessions, currentSessionId, kroneFirstRunCompleted, requestConfirm, showToast } from '../../lib/store';
  import { t, currentLanguage, availableLanguages } from '../../lib/i18n';

  let temperature = $state(0.7);
  let maxContextSize = $state(32768);
  let developerMode = $state(true);
  let activeModel = $state('qwen2.5-coder-1.5b.gguf');
  let appRamGb = $state(8);
  let initialized = false;
  let availableModels = $state<any[]>([]);

  // Advanced Capabilities toggles
  let advancedThinkingEnabled = $state(false);
  let autoTrainingEnabled = $state(false);
  let autoDocumenter = $state(false);
  let autoPipelineFixer = $state(false);
  
  // Memory settings
  let deleteTrainingContext = $state(false);

  // Secrets Manager
  let newSecretKey = $state('');
  let newSecretVal = $state('');
  let configuredSecrets = $state<{ key: string; masked: string }[]>([]);

  const SECRETS_STORAGE_KEY = 'krone_vault_secrets_meta';

  function loadConfiguredSecrets() {
    if (typeof window === 'undefined') return;
    try {
      const data = localStorage.getItem(SECRETS_STORAGE_KEY);
      if (data) configuredSecrets = JSON.parse(data);
    } catch {
      configuredSecrets = [];
    }
  }

  function addSecret() {
    const k = newSecretKey.trim().toUpperCase();
    const v = newSecretVal.trim();
    if (!k || !v) return;

    const masked = v.length > 4 ? `${v.slice(0, 2)}••••••••${v.slice(-2)}` : '••••••••';
    configuredSecrets = [...configuredSecrets.filter(s => s.key !== k), { key: k, masked }];
    try {
      localStorage.setItem(SECRETS_STORAGE_KEY, JSON.stringify(configuredSecrets));
    } catch {}

    newSecretKey = '';
    newSecretVal = '';
  }

  function removeSecret(key: string) {
    configuredSecrets = configuredSecrets.filter(s => s.key !== key);
    try {
      localStorage.setItem(SECRETS_STORAGE_KEY, JSON.stringify(configuredSecrets));
    } catch {}
  }

  async function clearMemory() {
    const confirmed = await requestConfirm({
      title: 'Clear Conversation History',
      message: 'Are you sure you want to clear all conversation history and active session state? This operation cannot be undone.',
      confirmLabel: 'Clear All Sessions',
      isDestructive: true
    });
    if (confirmed) {
      $chatSessions = [];
      $currentSessionId = '';
      if (deleteTrainingContext) {
        invoke('purge_training_context').catch(e => {
          console.warn("Notice: purge_training_context not available or failed:", e);
        });
      }
      showToast('All conversation sessions cleared.', 'info', 'History Cleared');
    }
  }

  async function rerunInitialSetup() {
    const confirmed = await requestConfirm({
      title: 'Re-run Initial Setup',
      message: 'Are you sure you want to re-run the initial hardware profiler and model setup wizard?',
      confirmLabel: 'Re-run Setup',
      isDestructive: false
    });
    if (confirmed) {
      $kroneFirstRunCompleted = false;
      showToast('Setup overlay activated.', 'info');
    }
  }

  onMount(async () => {
    loadConfiguredSecrets();
    try {
      const settings = await invoke<any>('fetch_global_settings');
      if (settings) {
        temperature = settings.temperature ?? 0.7;
        maxContextSize = settings.maxContextSize ?? 32768;
        developerMode = settings.developerMode ?? true;
        activeModel = settings.activeModel ?? 'qwen2.5-coder-1.5b.gguf';
        appRamGb = settings.appRamGb ?? 8;
        advancedThinkingEnabled = settings.advancedThinkingEnabled ?? false;
        autoTrainingEnabled = settings.autoTrainingEnabled ?? false;
        autoDocumenter = settings.autoDocumenter ?? false;
        autoPipelineFixer = settings.autoPipelineFixer ?? false;
      }
      const data: any = await invoke('fetch_local_models');
      if (data && data.models) {
        availableModels = data.models;
      }
    } catch (e) {
      console.error("Failed to load settings from backend:", e);
    }
    initialized = true;
  });

  let debounceTimer: ReturnType<typeof setTimeout> | null = null;

  $effect(() => {
    if (!initialized) return;
    
    const payload = {
      temperature,
      maxContextSize,
      developerMode,
      activeModel,
      appRamGb,
      advancedThinkingEnabled,
      autoTrainingEnabled,
      autoDocumenter,
      autoPipelineFixer
    };

    if (debounceTimer) clearTimeout(debounceTimer);
    debounceTimer = setTimeout(() => {
      invoke('update_global_settings', { settings: payload })
        .catch(e => console.error("Failed to sync settings:", e));
    }, 300);
  });
</script>

<div class="absolute inset-0 flex flex-col bg-transparent">
  <div class="absolute inset-0 bg-grid-pattern opacity-[0.15] pointer-events-none mix-blend-overlay"></div>

  <!-- Header -->
  <div class="h-16 border-b-2 border-black flex items-center px-6 justify-between bg-transparent backdrop-blur-md z-10 shrink-0 shadow-lg">
    <div class="flex items-center gap-3 text-white uppercase tracking-widest font-bold text-sm">
      <Icon name="settings" size={18} className="text-accent-blue glow-accent" />
      {$t('settings.title')}
    </div>
  </div>

  <div class="flex-1 overflow-y-auto p-8 relative z-10 custom-scrollbar">
    <div class="max-w-4xl mx-auto flex flex-col gap-8">
      
      <!-- System Setup -->
      <div class="tech-border bg-black/40 rounded p-6">
        <div class="text-[10px] text-accent-blue/80 uppercase tracking-widest font-bold mb-6 flex items-center gap-2">
          <Icon name="zap" size={14} /> System Setup
        </div>
        <div class="space-y-4">
          <p class="text-xs text-text-muted">Re-run the initial setup overlay to automatically re-evaluate local hardware and manage downloaded models.</p>
          <button 
            onclick={rerunInitialSetup}
            class="px-4 py-2 border border-accent-blue/50 text-accent-blue hover:bg-accent-blue hover:text-white rounded text-xs font-bold uppercase tracking-widest transition-colors flex items-center gap-2"
          >
            <Icon name="zap" size={14} /> Re-run Initial Setup
          </button>
        </div>
      </div>

      <!-- User Interface Settings -->
      <div class="tech-border bg-black/40 rounded p-6">
        <div class="text-[10px] text-blue-500/80 uppercase tracking-widest font-bold mb-6 flex items-center gap-2">
          <Icon name="globe" size={14} /> {$t('settings.ui')}
        </div>
        
        <div class="space-y-6">
          <div>
            <label for="lang-select" class="block text-xs text-text-muted uppercase tracking-widest font-bold mb-2">{$t('settings.language')}</label>
            <select id="lang-select" bind:value={$currentLanguage} class="w-full max-w-sm bg-dark-black border border-dark-gray rounded px-4 py-2 text-sm text-text-main focus:border-accent-blue focus:outline-none transition-colors appearance-none cursor-pointer">
              {#each availableLanguages as lang}
                <option value={lang.code}>{lang.name}</option>
              {/each}
            </select>
          </div>
        </div>
      </div>

      <!-- Inference Settings -->
      <div class="tech-border bg-black/40 rounded p-6">
        <div class="text-[10px] text-accent-blue/80 uppercase tracking-widest font-bold mb-6 flex items-center gap-2">
          <Icon name="cpu" size={14} /> Inference Engine
        </div>
        
        <div class="space-y-6">
          <div>
            <label for="model-select" class="block text-xs text-text-muted uppercase tracking-widest font-bold mb-2">Active Model</label>
            <select id="model-select" bind:value={activeModel} class="w-full bg-dark-black border border-dark-gray rounded px-4 py-2 text-sm text-text-main focus:border-accent-blue focus:outline-none transition-colors appearance-none cursor-pointer">
              {#if availableModels.length === 0}
                <option value="qwen2.5-coder-1.5b.gguf">Qwen2.5 Coder 1.5B (GGUF/Q4)</option>
                <option value="llama-3-8b-instruct.gguf">Llama 3 8B Instruct (GGUF/Q4)</option>
              {:else}
                {#each availableModels as m}
                  <option value={m.id}>{m.name} ({m.type})</option>
                {/each}
              {/if}
            </select>
          </div>

          <div class="grid grid-cols-3 gap-6">
            <div>
              <div class="flex justify-between items-center mb-2">
                <label for="temp-slider" class="text-xs text-text-muted uppercase tracking-widest font-bold">Temperature</label>
                <span class="text-xs font-mono text-accent-blue">{temperature.toFixed(2)}</span>
              </div>
              <input id="temp-slider" type="range" min="0" max="2" step="0.1" bind:value={temperature} class="w-full accent-accent-blue cursor-pointer h-1.5 bg-dark-black rounded-lg appearance-none border border-dark-gray/50" />
            </div>
            <div>
              <div class="flex justify-between items-center mb-2">
                <label for="ctx-slider" class="text-xs text-text-muted uppercase tracking-widest font-bold">Context Size (Tokens)</label>
                <span class="text-xs font-mono text-accent-blue">{maxContextSize}</span>
              </div>
              <input id="ctx-slider" type="range" min="4096" max="131072" step="4096" bind:value={maxContextSize} class="w-full accent-accent-blue cursor-pointer h-1.5 bg-dark-black rounded-lg appearance-none border border-dark-gray/50" />
            </div>
            <div>
              <div class="flex justify-between items-center mb-2">
                <label for="ram-slider" class="text-xs text-text-muted uppercase tracking-widest font-bold">Max RAM Allocation</label>
                <span class="text-xs font-mono text-accent-blue">{appRamGb} GB</span>
              </div>
              <input id="ram-slider" type="range" min="2" max="128" step="2" bind:value={appRamGb} class="w-full accent-accent-blue cursor-pointer h-1.5 bg-dark-black rounded-lg appearance-none border border-dark-gray/50" />
            </div>
          </div>
        </div>
      </div>

      <!-- Agent Security -->
      <div class="tech-border bg-black/40 rounded p-6">
        <div class="text-[10px] text-emerald-500/80 uppercase tracking-widest font-bold mb-6 flex items-center gap-2">
          <Icon name="shield" size={14} /> Security & Sandbox
        </div>
        
        <div class="space-y-4">
          <label class="flex items-center gap-4 cursor-pointer group">
            <div class="relative">
              <input type="checkbox" bind:checked={developerMode} class="sr-only" />
              <div class="w-10 h-5 bg-dark-black border border-dark-gray rounded-full transition-colors group-hover:border-accent-blue {developerMode ? 'bg-accent-blue/20 border-accent-blue' : ''}"></div>
              <div class="absolute top-1 left-1 w-3 h-3 bg-dark-gray rounded-full transition-transform {developerMode ? 'translate-x-5 bg-accent-blue shadow-[0_0_8px_rgba(59,130,246,0.8)]' : ''}"></div>
            </div>
            <div>
              <div class="text-sm font-bold text-text-main">Developer Mode</div>
              <div class="text-xs text-text-muted">Allow agents to access the local file system outside MicroVMs.</div>
            </div>
          </label>
        </div>
      </div>

      <!-- Advanced Capabilities -->
      <div class="tech-border bg-black/40 rounded p-6">
        <div class="text-[10px] text-purple-500/80 uppercase tracking-widest font-bold mb-6 flex items-center gap-2">
          <Icon name="zap" size={14} /> {$t('settings.advanced')}
        </div>
        
        <div class="space-y-6">
          <button type="button" class="flex items-center gap-4 cursor-pointer group text-left w-full" onclick={() => advancedThinkingEnabled = !advancedThinkingEnabled} onkeydown={(e) => e.key === 'Enter' && (advancedThinkingEnabled = !advancedThinkingEnabled)}>
            <div class="relative shrink-0">
              <div class="w-10 h-5 rounded-full transition-colors duration-200 border {advancedThinkingEnabled ? 'bg-purple-500/30 border-purple-500' : 'bg-dark-black border-dark-gray group-hover:border-purple-500/50'}"></div>
              <div class="absolute top-1 left-1 w-3 h-3 rounded-full transition-all duration-200 {advancedThinkingEnabled ? 'translate-x-5 bg-purple-400 shadow-[0_0_8px_rgba(168,85,247,0.8)]' : 'bg-dark-gray'}"></div>
            </div>
            <div>
              <div class="text-sm font-bold {advancedThinkingEnabled ? 'text-purple-300' : 'text-text-main'} transition-colors">Advanced Thinking Modes</div>
              <div class="text-xs text-text-muted">Enable Tree of Thoughts (ToT) and Self-Consistency for complex problem solving.</div>
            </div>
          </button>

          <button type="button" class="flex items-center gap-4 cursor-pointer group text-left w-full" onclick={() => autoTrainingEnabled = !autoTrainingEnabled} onkeydown={(e) => e.key === 'Enter' && (autoTrainingEnabled = !autoTrainingEnabled)}>
            <div class="relative shrink-0">
              <div class="w-10 h-5 rounded-full transition-colors duration-200 border {autoTrainingEnabled ? 'bg-purple-500/30 border-purple-500' : 'bg-dark-black border-dark-gray group-hover:border-purple-500/50'}"></div>
              <div class="absolute top-1 left-1 w-3 h-3 rounded-full transition-all duration-200 {autoTrainingEnabled ? 'translate-x-5 bg-purple-400 shadow-[0_0_8px_rgba(168,85,247,0.8)]' : 'bg-dark-gray'}"></div>
            </div>
            <div>
              <div class="text-sm font-bold {autoTrainingEnabled ? 'text-purple-300' : 'text-text-main'} transition-colors">Local Auto-Training</div>
              <div class="text-xs text-text-muted">Allow the model to dynamically fine-tune LoRA adapters based on your workflow.</div>
            </div>
          </button>

          <button type="button" class="flex items-center gap-4 cursor-pointer group text-left w-full" onclick={() => autoDocumenter = !autoDocumenter} onkeydown={(e) => e.key === 'Enter' && (autoDocumenter = !autoDocumenter)}>
            <div class="relative shrink-0">
              <div class="w-10 h-5 rounded-full transition-colors duration-200 border {autoDocumenter ? 'bg-purple-500/30 border-purple-500' : 'bg-dark-black border-dark-gray group-hover:border-purple-500/50'}"></div>
              <div class="absolute top-1 left-1 w-3 h-3 rounded-full transition-all duration-200 {autoDocumenter ? 'translate-x-5 bg-purple-400 shadow-[0_0_8px_rgba(168,85,247,0.8)]' : 'bg-dark-gray'}"></div>
            </div>
            <div>
              <div class="text-sm font-bold {autoDocumenter ? 'text-purple-300' : 'text-text-main'} transition-colors">{$t('settings.auto_documenter')}</div>
              <div class="text-xs text-text-muted">{$t('settings.auto_documenter_desc')}</div>
            </div>
          </button>

          <button type="button" class="flex items-center gap-4 cursor-pointer group text-left w-full" onclick={() => autoPipelineFixer = !autoPipelineFixer} onkeydown={(e) => e.key === 'Enter' && (autoPipelineFixer = !autoPipelineFixer)}>
            <div class="relative shrink-0">
              <div class="w-10 h-5 rounded-full transition-colors duration-200 border {autoPipelineFixer ? 'bg-purple-500/30 border-purple-500' : 'bg-dark-black border-dark-gray group-hover:border-purple-500/50'}"></div>
              <div class="absolute top-1 left-1 w-3 h-3 rounded-full transition-all duration-200 {autoPipelineFixer ? 'translate-x-5 bg-purple-400 shadow-[0_0_8px_rgba(168,85,247,0.8)]' : 'bg-dark-gray'}"></div>
            </div>
            <div>
              <div class="text-sm font-bold {autoPipelineFixer ? 'text-purple-300' : 'text-text-main'} transition-colors">{$t('settings.auto_pipeline')}</div>
              <div class="text-xs text-text-muted">{$t('settings.auto_pipeline_desc')}</div>
            </div>
          </button>
        </div>
      </div>

      <!-- Chat Memory & Privacy -->
      <div class="tech-border bg-black/40 rounded p-6">
        <div class="text-[10px] text-red-500/80 uppercase tracking-widest font-bold mb-6 flex items-center gap-2">
          <Icon name="database" size={14} /> {$t('settings.memory')}
        </div>
        
        <div class="space-y-6">
          <button type="button" class="flex items-center gap-4 cursor-pointer group text-left w-full" onclick={() => deleteTrainingContext = !deleteTrainingContext} onkeydown={(e) => e.key === 'Enter' && (deleteTrainingContext = !deleteTrainingContext)}>
            <div class="relative shrink-0">
              <div class="w-10 h-5 rounded-full transition-colors duration-200 border {deleteTrainingContext ? 'bg-red-500/30 border-red-500' : 'bg-dark-black border-dark-gray group-hover:border-red-500/50'}"></div>
              <div class="absolute top-1 left-1 w-3 h-3 rounded-full transition-all duration-200 {deleteTrainingContext ? 'translate-x-5 bg-red-400 shadow-[0_0_8px_rgba(239,68,68,0.8)]' : 'bg-dark-gray'}"></div>
            </div>
            <div>
              <div class="text-sm font-bold {deleteTrainingContext ? 'text-red-300' : 'text-text-main'} transition-colors">{$t('settings.clear_context')}</div>
              <div class="text-xs text-text-muted">When clearing memory, also purge any AI RAG vectors and auto-training data derived from the sessions.</div>
            </div>
          </button>

          <div class="pt-2 border-t border-dark-gray/30">
            <button onclick={clearMemory} class="w-full flex items-center justify-center gap-2 px-4 py-2 border border-red-500/30 rounded bg-red-500/10 text-xs uppercase font-bold text-red-400 hover:bg-red-500 hover:text-white transition-colors">
              <Icon name="trash" size={14} />
              {$t('settings.clear_chat')}
            </button>
            <p class="text-[10px] text-text-muted/60 text-center mt-2">Currently storing {$chatSessions.length} past session(s) locally.</p>
          </div>
        </div>
      </div>

      <!-- Secrets Manager -->
      <div class="tech-border bg-black/40 rounded p-6">
        <div class="text-[10px] text-orange-500/80 uppercase tracking-widest font-bold mb-6 flex items-center gap-2">
          <Icon name="key" size={14} /> Secrets Manager
        </div>
        
        <div class="space-y-4">
          <div class="text-xs text-text-muted mb-4">Manage API keys and local credentials for MCP tools securely.</div>
          <form onsubmit={(e) => { e.preventDefault(); addSecret(); }} class="flex gap-2">
            <input type="text" placeholder="Secret Key (e.g. GITHUB_TOKEN)" bind:value={newSecretKey} class="w-1/3 bg-dark-black border border-dark-gray rounded px-3 py-1.5 text-xs text-text-main focus:border-accent-blue focus:outline-none transition-colors" />
            <input type="password" placeholder="Secret Value" bind:value={newSecretVal} class="flex-1 bg-dark-black border border-dark-gray rounded px-3 py-1.5 text-xs text-text-main focus:border-accent-blue focus:outline-none transition-colors" />
            <button type="submit" class="px-4 py-1.5 bg-accent-blue/20 text-accent-blue hover:bg-accent-blue hover:text-white border border-accent-blue rounded text-[10px] font-bold uppercase tracking-widest transition-colors">Add</button>
          </form>
          <div class="mt-4 border border-dark-gray/50 rounded bg-dark-black p-3 space-y-2">
            {#if configuredSecrets.length === 0}
              <div class="text-xs text-text-muted italic text-center">No secrets configured.</div>
            {:else}
              {#each configuredSecrets as secret}
                <div class="flex items-center justify-between text-xs py-1 px-2 rounded bg-black/40 border border-dark-gray/30">
                  <span class="font-mono font-bold text-accent-blue">{secret.key}</span>
                  <div class="flex items-center gap-3">
                    <span class="font-mono text-text-muted">{secret.masked}</span>
                    <button type="button" onclick={() => removeSecret(secret.key)} class="text-red-400 hover:text-red-300">
                      <Icon name="trash" size={12} />
                    </button>
                  </div>
                </div>
              {/each}
            {/if}
          </div>
        </div>
      </div>

    </div>
  </div>
</div>
