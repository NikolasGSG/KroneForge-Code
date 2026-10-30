<script lang="ts">
  import Icon from '../icons/Icon.svelte';
  import { onMount, onDestroy, tick } from 'svelte';
  import { invoke } from '@tauri-apps/api/core';
  import { listen } from '@tauri-apps/api/event';
  import type { UnlistenFn } from '@tauri-apps/api/event';
  import { open, save } from '@tauri-apps/plugin-dialog';

  import { chatSessions, currentSessionId, activeLogicGraph, globalWorkspace, showToast, requestConfirm } from '../../lib/store';
  import { presets } from '../../lib/presets';
  import { t } from '../../lib/i18n';
  import type { ChatSession, ChatMessage } from '../../lib/store';
  
  import { marked } from 'marked';
  import DOMPurify from 'dompurify';
  import hljs from 'highlight.js';
  import 'highlight.js/styles/atom-one-dark.css';

  marked.setOptions({
    highlight: function (code, lang) {
      const language = hljs.getLanguage(lang) ? lang : 'plaintext';
      return hljs.highlight(code, { language }).value;
    },
  });

  function parseMarkdown(content: string) {
    return DOMPurify.sanitize(marked.parse(content) as string);
  }

  let currentMessage = $state('');
  let currentDebateLogs = $state<{agent: string, message: string, timestamp: string, isStreaming?: boolean}[]>([]);
  let isDebating = $state(false);
  let currentProgress = $state(0);
  
  // Derived messages for the UI to read
  let messages = $derived($chatSessions.find(s => s.id === $currentSessionId)?.messages || []);

  let unlistenCouncil: UnlistenFn | null = null;
  let messagesContainer: HTMLDivElement;
  let debateContainer: HTMLDivElement;

  function createNewSession() {
    const newId = crypto.randomUUID();
    $chatSessions = [...$chatSessions, {
      id: newId,
      name: `New Session`,
      messages: [],
      timestamp: Date.now()
    }];
    $currentSessionId = newId;
  }

  function updateCurrentSessionMessages(newMessages: ChatMessage[]) {
    $chatSessions = $chatSessions.map(s => {
      if (s.id === $currentSessionId) {
        return { ...s, messages: newMessages };
      }
      return s;
    });
  }

  async function setupCouncilListener() {
    try {
      unlistenCouncil = await listen('council-task-update', (event: any) => {
      const payload = event.payload;
      currentProgress = payload.progress_percent || 0;
      
      let msgs = [...messages];
      let lastMsg = msgs[msgs.length - 1];
      
      if (!lastMsg || lastMsg.sender !== 'agent' || lastMsg.isStreaming === false) {
        lastMsg = {
          id: crypto.randomUUID(),
          sender: 'agent', 
          content: '', 
          timestamp: new Date().toLocaleTimeString('en-US', { hour12: false }), 
          isStreaming: true 
        };
        msgs.push(lastMsg);
      }
      
      if (payload.is_completed) {
         lastMsg.content = payload.status_message;
         lastMsg.isStreaming = false;
         isDebating = false;
         setTimeout(() => { currentProgress = 0; }, 2000);
      } else {
         isDebating = true;
         const agentName = payload.agent_name || 'System';
         
         if (payload.is_streaming_token) {
           if (currentDebateLogs.length > 0 && currentDebateLogs[currentDebateLogs.length - 1].agent === agentName && currentDebateLogs[currentDebateLogs.length - 1].isStreaming) {
             currentDebateLogs[currentDebateLogs.length - 1].message += payload.status_message;
           } else {
             currentDebateLogs = [...currentDebateLogs, {
                agent: agentName,
                message: payload.status_message,
                timestamp: new Date().toLocaleTimeString('en-US', { hour12: false }),
                isStreaming: true
             }];
           }
         } else {
             currentDebateLogs = [...currentDebateLogs, {
                agent: agentName,
                message: payload.status_message,
                timestamp: new Date().toLocaleTimeString('en-US', { hour12: false }),
                isStreaming: false
             }];
         }
      }
      
      updateCurrentSessionMessages(msgs);
      
      if (messagesContainer) {
        setTimeout(() => {
          messagesContainer.scrollTop = messagesContainer.scrollHeight;
        }, 10);
      }
      if (debateContainer) {
        setTimeout(() => {
          debateContainer.scrollTop = debateContainer.scrollHeight;
        }, 10);
      }
    });
    } catch (e) {
      console.warn('Council listener setup deferred:', e);
    }
  }

  onMount(() => {
    if (!$currentSessionId || !$chatSessions.find(s => s.id === $currentSessionId)) {
      createNewSession();
    }
    setupCouncilListener();
  });

  onDestroy(() => {
    if (unlistenCouncil) {
      unlistenCouncil();
      unlistenCouncil = null;
    }
  });



  async function clearMessages() {
    const confirmed = await requestConfirm({
      title: 'Clear Session Messages',
      message: 'Are you sure you want to clear messages in this chat session?',
      confirmLabel: 'Clear Messages',
      isDestructive: true
    });
    if (confirmed) {
      updateCurrentSessionMessages([]);
      showToast('Chat session cleared.', 'info');
    }
  }

  async function exportMessages() {
    if (messages.length === 0) return;
    const text = messages.map(m => `[${m.timestamp}] ${m.sender.toUpperCase()}:\n${m.content}`).join('\n\n');
    const path = await save({ filters: [{ name: 'Text', extensions: ['txt'] }] });
    if (path) {
      await invoke('save_log_file', { path, content: text });
    }
  }

  async function sendMessage() {
    if (!currentMessage.trim()) return;
    
    const prompt = currentMessage;
    
    // Auto-name session on first message
    if (messages.length === 0) {
      const words = prompt.split(' ').slice(0, 4).join(' ');
      const sessionName = words.length < prompt.length ? words + '...' : words;
      
      $chatSessions = $chatSessions.map(s => {
        if (s.id === $currentSessionId) {
          return { ...s, name: sessionName };
        }
        return s;
      });
    }

    updateCurrentSessionMessages([...messages, {
      id: crypto.randomUUID(),
      sender: 'user', 
      content: prompt,
      timestamp: new Date().toLocaleTimeString('en-US', { hour12: false })
    }]);
    currentMessage = '';

    // Get current logic graph string representation or id
    let logicGraphData = null;
    activeLogicGraph.subscribe(val => logicGraphData = val)();

    isDebating = true;
    currentProgress = 1;
    currentDebateLogs = [{
       agent: 'System',
       message: 'Initializing Council logic sequence...',
       timestamp: new Date().toLocaleTimeString('en-US', { hour12: false }),
       isStreaming: false
    }];

    // Build full conversation history for the AI
    const allMessages = [...messages, { sender: 'user', content: prompt }];
    const historyText = allMessages.map(m => `${m.sender.toUpperCase()}: ${m.content}`).join('\n\n');

    try {
      if (logicGraphData && logicGraphData !== "null") {
        await invoke('execute_logic_graph', {
          graphJson: typeof logicGraphData === 'string' ? logicGraphData : JSON.stringify(logicGraphData),
          initialPrompt: historyText,
          targetDirectory: $globalWorkspace || ''
        });
      } else {
        await invoke('execute_swarm_task', { 
          taskDescription: historyText,
          targetDirectory: $globalWorkspace || ''
        });
      }
    } catch (e) {
      console.error(e);
      updateCurrentSessionMessages([...messages, {
        id: crypto.randomUUID(),
        sender: 'agent',
        content: 'IPC Error: ' + e,
        timestamp: new Date().toLocaleTimeString('en-US', { hour12: false }),
        isStreaming: false
      }]);
    }
  }
</script>

<div class="absolute inset-0 flex flex-col bg-transparent overflow-hidden">
  <div class="absolute inset-0 bg-grid-pattern opacity-[0.15] pointer-events-none mix-blend-overlay"></div>

  <!-- Main Chat Column -->
  <div class="flex-1 flex flex-col relative z-10 h-full">
    <!-- Chat Header -->
    <div class="h-16 border-b-2 border-black flex items-center px-6 justify-between bg-transparent backdrop-blur-md z-10 shrink-0 shadow-lg">
      <div class="flex items-center gap-4">
        <!-- Conversation History Selector -->
        <div class="flex items-center gap-2">
          <button 
            onclick={createNewSession} 
            disabled={messages.length === 0}
            class="flex items-center gap-1.5 px-3 py-1 bg-black border-2 border-black hover:border-accent-blue disabled:hover:border-black disabled:opacity-50 disabled:cursor-not-allowed rounded shadow-[inset_0_0_10px_rgba(0,0,0,0.8)] transition-colors text-accent-blue hover:text-white disabled:hover:text-accent-blue" 
            title="New Session"
          >
            <Icon name="plus" size={14} />
            <span class="text-[10px] font-bold uppercase tracking-widest">New Session</span>
          </button>
          <div class="relative group flex items-center bg-black border-2 border-black rounded shadow-[inset_0_0_10px_rgba(0,0,0,0.8)] focus-within:border-accent-blue transition-colors">
            <div class="pl-2 pr-1 text-text-muted">
              <Icon name="clock" size={14} />
            </div>
            <select bind:value={$currentSessionId} class="appearance-none bg-transparent border-none px-2 py-1 text-[11px] font-bold tracking-widest text-white uppercase cursor-pointer pr-8 outline-none w-48 h-full">
              {#each $chatSessions as session}
                <option value={session.id}>{session.name}</option>
              {/each}
            </select>
            <div class="absolute right-2 top-1/2 -translate-y-1/2 pointer-events-none text-text-muted">
              <Icon name="chevron-down" size={12} />
            </div>
          </div>
        </div>
      </div>
      
      <div class="flex gap-2">
        <button onclick={clearMessages} class="px-2 py-1 border border-dark-gray rounded bg-dark-black text-[10px] uppercase font-bold text-text-muted hover:text-white hover:border-text-muted transition-colors">Clear</button>
        <button onclick={exportMessages} class="px-2 py-1 border border-accent-blue/30 rounded bg-accent-blue/10 text-[10px] uppercase font-bold text-accent-blue hover:bg-accent-blue hover:text-white transition-colors">Export</button>
      </div>
    </div>

    <!-- Messages Area -->
    <div bind:this={messagesContainer} class="flex-1 overflow-y-auto p-6 space-y-8 relative z-10 custom-scrollbar">
      {#each messages as msg}
        <div class="w-full max-w-4xl mx-auto flex flex-col gap-2 relative">
          {#if msg.sender === 'user'}
            <!-- User Prompt Block -->
            <div class="border-l-2 border-dark-gray/50 pl-4 py-1">
              <div class="text-[10px] text-text-muted/40 uppercase tracking-widest font-bold mb-2 flex items-center gap-2">
                <span class="w-1.5 h-1.5 bg-dark-gray/50 rounded-sm"></span> 
                USER_PROMPT <span class="text-dark-gray/30">•</span> {msg.timestamp || 'Just now'}
              </div>
              <div class="text-sm text-text-main/90 font-mono">
                {msg.content}
              </div>
            </div>
          {:else}
            <!-- AI Workflow Block -->
            <div class="border-l-2 border-accent-blue/50 pl-4 py-1 bg-gradient-to-r from-accent-blue/[0.02] to-transparent">
              <div class="text-[10px] text-accent-blue/60 uppercase tracking-widest font-bold mb-3 flex items-center gap-2">
                <span class="w-1.5 h-1.5 bg-accent-blue/80 rounded-sm shadow-[0_0_8px_rgba(59,130,246,0.8)] {msg.isStreaming ? 'animate-ping' : ''}"></span> 
                {#if msg.isStreaming}
                  Krone's Council is deliberating...
                {:else}
                  Krone's Council consensus reached
                {/if}
                <span class="text-dark-gray/30">•</span> {msg.timestamp || 'Just now'}
              </div>
              
              {#if msg.isStreaming}
                <div class="flex items-center gap-3 mb-4 mt-2">
                  <div class="w-8 h-8 rounded border border-accent-blue/40 bg-accent-blue/10 flex items-center justify-center text-accent-blue animate-pulse">
                    <Icon name="cpu" size={16} />
                  </div>
                  <div class="w-8 h-8 rounded border border-emerald-400/40 bg-emerald-400/10 flex items-center justify-center text-emerald-400 animate-pulse" style="animation-delay: 150ms">
                    <Icon name="database" size={16} />
                  </div>
                  <div class="w-8 h-8 rounded border border-purple-400/40 bg-purple-400/10 flex items-center justify-center text-purple-400 animate-pulse" style="animation-delay: 300ms">
                    <Icon name="zap" size={16} />
                  </div>
                </div>
              {:else if msg.content}
                <div class="text-sm text-text-main leading-relaxed bg-black/20 p-4 rounded-md border border-dark-gray/20 font-mono markdown-body">
                  {@html parseMarkdown(msg.content)}
                </div>
              {/if}
            </div>
          {/if}
        </div>
      {/each}
    </div>

    <!-- Input Area -->
    <div class="pt-6 p-2 pb-1 border-t-2 border-dark-gray/30 bg-[#05080e] shrink-0 relative z-10">
      <div class="max-w-4xl mx-auto relative flex items-end bg-[#0a0f18] border border-dark-gray/50 rounded-lg p-1.5 focus-within:border-accent-blue focus-within:shadow-[0_0_15px_rgba(59,130,246,0.15)] transition-all">
        <div class="absolute top-5 left-2 z-10">
          <select 
            bind:value={$activeLogicGraph.presetName} 
            onchange={() => {
              if ($activeLogicGraph.presetName === 'Custom') return;
              const p = (presets as any)[$activeLogicGraph.presetName];
              if (p) {
                $activeLogicGraph = { ...$activeLogicGraph, nodes: p.nodes, edges: p.edges };
              }
            }}
            class="appearance-none bg-black border border-dark-gray text-text-main text-[10px] uppercase font-bold py-1 px-3 rounded outline-none cursor-pointer max-w-[280px] hover:border-accent-blue transition-colors focus:border-accent-blue shadow-sm"
          >
            <option value="Custom">Custom Logic</option>
            {#each Object.keys(presets) as preset}
              <option value={preset}>{preset.replace(/_/g, ' ')}</option>
            {/each}
          </select>
        </div>
        
        <textarea 
          bind:value={currentMessage}
          placeholder={$t('chat.placeholder')}
          class="w-full bg-transparent border-none focus:ring-0 resize-none max-h-24 min-h-[60px] text-xs pt-12 pb-8 px-3 text-text-main placeholder-text-muted/50 font-medium custom-scrollbar"
          rows="1"
          onkeydown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); } }}
        ></textarea>
        
        <div class="absolute bottom-2 left-2 flex gap-2 z-10">
          <button class="p-1.5 text-text-muted hover:text-accent-blue transition-colors rounded hover:bg-accent-blue/10" title="Attach Image for AI Vision">
            <Icon name="image" size={14} />
          </button>
          <button class="p-1.5 text-text-muted hover:text-accent-blue transition-colors rounded hover:bg-accent-blue/10" title="Attach Document">
            <Icon name="paperclip" size={14} />
          </button>
        </div>

        {#if isDebating}
          <button 
            onclick={() => invoke('cancel_current_task')}
            class="mb-0.5 mr-0.5 w-8 h-8 flex items-center justify-center rounded border border-red-500 bg-red-500/20 hover:bg-red-500 text-red-500 hover:text-white transition-colors shrink-0 shadow-[0_0_10px_rgba(239,68,68,0.3)]"
            title="Stop Generation"
          >
            <div class="w-3 h-3 bg-current rounded-sm"></div>
          </button>
        {:else}
          <button 
            onclick={sendMessage}
            class="mb-0.5 mr-0.5 w-8 h-8 flex items-center justify-center rounded border border-accent-blue bg-accent-blue/20 hover:bg-accent-blue text-accent-blue hover:text-white transition-colors shrink-0 shadow-[0_0_10px_rgba(59,130,246,0.3)]"
          >
            <Icon name="send" size={14} />
          </button>
        {/if}
      </div>
    </div>
    <div class="text-center mt-3 flex items-center justify-between gap-4">
      <div class="flex items-center gap-4">
        <label class="flex items-center gap-2 cursor-pointer group">
          <input type="checkbox" class="sr-only peer" />
          <div class="w-6 h-3.5 bg-dark-black border border-dark-gray rounded-full peer-checked:bg-emerald-500/20 peer-checked:border-emerald-500 transition-colors relative after:content-[''] after:absolute after:top-[1px] after:left-[1px] after:w-2.5 after:h-2.5 after:bg-text-muted after:rounded-full after:transition-all peer-checked:after:translate-x-[10px] peer-checked:after:bg-emerald-500"></div>
          <span class="text-[9px] text-text-muted font-bold uppercase tracking-widest group-hover:text-white transition-colors">Local Sandbox</span>
        </label>
        <label class="flex items-center gap-2 cursor-pointer group" title="Firecracker MicroVMs">
          <input type="checkbox" class="sr-only peer" />
          <div class="w-6 h-3.5 bg-dark-black border border-dark-gray rounded-full peer-checked:bg-red-500/20 peer-checked:border-red-500 transition-colors relative after:content-[''] after:absolute after:top-[1px] after:left-[1px] after:w-2.5 after:h-2.5 after:bg-text-muted after:rounded-full after:transition-all peer-checked:after:translate-x-[10px] peer-checked:after:bg-red-500"></div>
          <span class="text-[9px] text-text-muted font-bold uppercase tracking-widest group-hover:text-white transition-colors">Secure VM Tester</span>
        </label>
      </div>

      <div class="flex items-center gap-3">
        <button onclick={() => { currentMessage = "Please auto document my codebase."; sendMessage(); }} class="flex items-center gap-1.5 px-3 py-1 bg-dark-black border border-dark-gray hover:border-accent-blue rounded text-[9px] font-bold uppercase tracking-widest text-text-muted hover:text-white transition-colors">
          <Icon name="file-text" size={12} /> Auto Documenter
        </button>
        <button onclick={() => { currentMessage = "Please auto fix my pipeline."; sendMessage(); }} class="flex items-center gap-1.5 px-3 py-1 bg-dark-black border border-dark-gray hover:border-emerald-500 rounded text-[9px] font-bold uppercase tracking-widest text-text-muted hover:text-emerald-500 transition-colors">
          <Icon name="tool" size={12} /> Auto Pipeline Fixer
        </button>
      </div>
    </div>
  </div>

  <!-- Autonomous Dev Team Collaboration Panel -->
  <div class="h-48 border-t-2 border-black bg-black/60 relative z-10 flex flex-col shrink-0">
    {#if isDebating}
      <div class="absolute top-0 left-0 right-0 h-0.5 bg-dark-gray/30 overflow-hidden z-20">
        <div class="h-full bg-accent-blue shadow-[0_0_10px_rgba(59,130,246,0.8)] transition-all duration-300" style="width: {currentProgress}%"></div>
      </div>
    {/if}
    <div class="bg-black/80 px-4 py-1.5 border-b border-dark-gray/30 flex items-center justify-between shadow-[0_2px_10px_rgba(0,0,0,0.5)]">
      <div class="flex items-center gap-2">
        <Icon name="users" size={12} className="text-accent-blue" />
        <span class="text-[9px] uppercase tracking-widest font-bold text-text-muted">Council Debate</span>
        {#if isDebating}
          <span class="text-[9px] uppercase font-bold text-accent-blue ml-2">{currentProgress}%</span>
        {/if}
      </div>
      <div class="flex gap-1.5">
        <div class="w-1.5 h-1.5 rounded-full bg-emerald-500 shadow-[0_0_5px_rgba(16,185,129,0.5)] {isDebating ? 'animate-pulse' : ''}"></div>
      </div>
    </div>
    <div bind:this={debateContainer} class="flex-1 relative min-h-0 p-4 overflow-y-auto custom-scrollbar flex flex-col gap-2">
      {#if currentDebateLogs.length === 0 && !isDebating}
        <div class="text-[10px] font-mono text-dark-gray italic flex items-center justify-center h-full">Waiting for task delegation to spark debate...</div>
      {:else}
        {#each currentDebateLogs as log}
          <div class="text-[10px] font-mono leading-tight">
            <span class="text-text-muted/50">[{log.timestamp}]</span>
            <span class="font-bold text-{log.agent === 'System' ? 'emerald-500' : 'accent-blue'}">{log.agent}:</span>
            <span class="text-text-main/80 whitespace-pre-wrap">{log.message}</span>
            {#if log.isStreaming && isDebating && log === currentDebateLogs[currentDebateLogs.length - 1]}
              <span class="inline-block w-1.5 h-3 bg-accent-blue/80 animate-pulse ml-0.5 align-middle"></span>
            {/if}
          </div>
        {/each}
      {/if}
    </div>
  </div>
</div>

<style>
  :global(.markdown-body) {
    word-break: break-word;
    overflow-wrap: break-word;
  }
  :global(.markdown-body p) {
    white-space: pre-wrap;
    margin-bottom: 1rem;
  }
  :global(.markdown-body pre) {
    overflow-x: auto;
  }
</style>
