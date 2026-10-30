<script lang="ts">
  import { onMount, onDestroy } from 'svelte';
  import * as monaco from 'monaco-editor';
  import { invoke } from '@tauri-apps/api/core';

  export let value = '';
  export let language = 'javascript';
  export let theme = 'vs-dark';

  let editorContainer: HTMLDivElement;
  let editor: monaco.editor.IStandaloneCodeEditor;

  onMount(() => {
    // Register custom KroneForge AI theme
    monaco.editor.defineTheme('krone-dark', {
      base: 'vs-dark',
      inherit: true,
      rules: [
        { token: 'comment', foreground: '5c6370', fontStyle: 'italic' },
        { token: 'keyword', foreground: 'c678dd' },
        { token: 'string', foreground: '98c379' },
      ],
      colors: {
        'editor.background': '#020614',
        'editor.foreground': '#abb2bf',
        'editor.lineHighlightBackground': '#1e2430',
        'editorCursor.foreground': '#528bff',
        'editor.selectionBackground': '#3e4451',
      }
    });

    editor = monaco.editor.create(editorContainer, {
      value,
      language,
      theme: 'krone-dark',
      automaticLayout: true,
      minimap: { enabled: false },
      fontSize: 14,
      fontFamily: "'Fira Code', 'JetBrains Mono', monospace",
      fontLigatures: true,
      padding: { top: 16, bottom: 16 },
      scrollBeyondLastLine: false,
      smoothScrolling: true,
      cursorBlinking: 'smooth',
      cursorSmoothCaretAnimation: 'on',
      formatOnPaste: true,
      suggest: {
        showIcons: true,
        showStatusBar: true,
      }
    });

    // Implement Language Server Protocol (LSP) connection to Rust backend
    editor.onDidChangeModelContent(async () => {
      const currentContent = editor.getValue();
      value = currentContent;
      
      // Send content to Rust LSP for parsing and AI completion
      try {
        await invoke('lsp_did_change', { 
          uri: 'inmemory://model/1', 
          text: currentContent 
        });
      } catch (error) {
        console.error("LSP Sync Error:", error);
      }
    });

    // Register a custom Completion Item Provider for AI suggestions
    monaco.languages.registerCompletionItemProvider(language, {
      triggerCharacters: ['.', ':', ' '],
      provideCompletionItems: async (model, position) => {
        try {
          const suggestions: any = await invoke('lsp_completion', {
            uri: 'inmemory://model/1',
            line: position.lineNumber,
            character: position.column
          });

          return {
            suggestions: suggestions.map((s: any) => ({
              label: s.label,
              kind: monaco.languages.CompletionItemKind.Snippet,
              insertText: s.insertText,
              insertTextRules: monaco.languages.CompletionItemInsertTextRule.InsertAsSnippet,
              detail: 'Krone AI',
              documentation: s.documentation
            }))
          };
        } catch (error) {
          return { suggestions: [] };
        }
      }
    });
  });

  onDestroy(() => {
    if (editor) {
      editor.dispose();
    }
  });

  export function getEditorValue() {
    return editor ? editor.getValue() : value;
  }

  export function setEditorValue(newValue: string) {
    if (editor && editor.getValue() !== newValue) {
      editor.setValue(newValue);
    }
  }
</script>

<div class="w-full h-full rounded-lg overflow-hidden border border-gray-800 shadow-2xl relative">
  <!-- Status bar for AI connectivity -->
  <div class="absolute bottom-0 right-0 z-10 px-3 py-1 bg-blue-600/20 backdrop-blur-md text-blue-400 text-[10px] font-bold uppercase tracking-widest rounded-tl-lg border-t border-l border-blue-500/30 flex items-center gap-2">
    <div class="w-2 h-2 rounded-full bg-blue-400 animate-pulse"></div>
    AI LSP Connected
  </div>
  
  <div bind:this={editorContainer} class="w-full h-full"></div>
</div>

<style>
  /* Ensure the container stretches fully */
  div {
    min-height: 400px;
  }
</style>
