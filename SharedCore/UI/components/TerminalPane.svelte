<script lang="ts">
  import Icon from '../icons/Icon.svelte';
  import { onMount, onDestroy } from 'svelte';
  import { invoke } from '@tauri-apps/api/core';
  import { Terminal } from 'xterm';
  import { FitAddon } from '@xterm/addon-fit';
  import 'xterm/css/xterm.css';

  let terminalContainer: HTMLElement;
  let term: Terminal;
  let fitAddon: FitAddon;
  let currentCommand = '';

  onMount(() => {
    term = new Terminal({
      theme: {
        background: '#090d16',
        foreground: '#e2e8f0',
        cursor: '#3b82f6',
        black: '#000000',
        red: '#ef4444',
        green: '#10b981',
        yellow: '#f59e0b',
        blue: '#3b82f6',
        magenta: '#8b5cf6',
        cyan: '#06b6d4',
        white: '#ffffff',
      },
      fontFamily: 'Consolas, monospace',
      fontSize: 12,
      cursorBlink: true
    });

    fitAddon = new FitAddon();
    term.loadAddon(fitAddon);
    term.open(terminalContainer);
    
    // Fit needs to happen slightly after DOM mount to get correct dimensions
    setTimeout(() => {
      try {
        fitAddon.fit();
      } catch (e) {}
    }, 50);

    term.writeln('\x1b[36mWelcome to the Krone Interactive Shell\x1b[0m');
    term.write('\r\nkrone> ');

    term.onData((data) => {
      const code = data.charCodeAt(0);
      if (code === 13) { // Enter
        term.write('\r\n');
        executeCommand(currentCommand);
      } else if (code === 127 || code === 8) { // Backspace
        if (currentCommand.length > 0) {
          currentCommand = currentCommand.slice(0, -1);
          term.write('\b \b');
        }
      } else if (code >= 32 && code <= 126) {
        currentCommand += data;
        term.write(data);
      }
    });

    const resizeObserver = new ResizeObserver(() => {
      try {
        fitAddon.fit();
      } catch (e) {}
    });
    resizeObserver.observe(terminalContainer);

    return () => {
      resizeObserver.disconnect();
      term.dispose();
    };
  });

  async function executeCommand(cmd: string) {
    if (cmd.trim() === 'clear') {
      term.clear();
      currentCommand = '';
      term.write('krone> ');
      return;
    }

    if (cmd.trim() !== '') {
      try {
        const output = await invoke<string>('execute_terminal_command', { command: cmd });
        if (output) {
          // Replace newlines with \r\n for xterm
          const formattedOutput = output.replace(/\n/g, '\r\n');
          // Fix standalone \r without \n
          term.write(formattedOutput);
        }
      } catch (e) {
        term.writeln(`\x1b[31mError: ${e}\x1b[0m`);
      }
    }
    
    currentCommand = '';
    term.write('\r\nkrone> ');
  }
</script>

<div class="h-full flex flex-col bg-[#090d16] tech-border relative overflow-hidden">
  <div class="flex items-center justify-between px-4 py-1.5 border-b border-dark-gray/80 bg-[#05080e] relative z-10 shrink-0">
    <div class="flex items-center gap-3 text-text-muted text-[10px] uppercase tracking-widest font-bold">
      <span class="flex items-center gap-1.5 text-accent-blue">
        <Icon name="terminal" size={12} />
        Interactive Shell
      </span>
      <span class="border-l border-dark-gray pl-3">krone-CLI</span>
    </div>
    <div class="flex gap-2">
      <div class="px-1.5 py-0.5 rounded border border-emerald-500/30 bg-emerald-500/10 text-emerald-500 text-[9px] uppercase font-bold tracking-widest">
        Connected
      </div>
    </div>
  </div>

  <div class="flex-1 w-full relative z-10 overflow-hidden p-2" bind:this={terminalContainer}>
    <!-- xterm.js will be mounted here -->
  </div>
</div>
