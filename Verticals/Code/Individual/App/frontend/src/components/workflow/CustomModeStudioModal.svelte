<script lang="ts">
  import { customModeModalOpen, workflowMode, customModesList } from '../../lib/store';
  import type { CustomModeConfig } from '../../lib/types/workflow';

  let modeId = $state('custom_specialist');
  let modeName = $state('Custom Specialist');
  let description = $state('Specialized engineer with tailored prompts and tool constraints.');
  let systemPrompt = $state('You are a specialized engineering co-pilot. Focus exclusively on precision refactoring and code invariants.');
  let modelSlot = $state('slot2_driver');

  let selectedAllowedTools = $state<string[]>([
    'read_file_range', 'semantic_symbol_rename', 'lsp_get_diagnostics', 'run_cargo_check'
  ]);
  let selectedApprovalTools = $state<string[]>([
    'apply_ast_refactor', 'git_commit_staged'
  ]);

  const availableTools = [
    'read_file_range', 'apply_ast_refactor', 'semantic_symbol_rename', 'find_references_structural',
    'git_status_json', 'git_stage_virtual_hunk', 'git_commit_staged', 'git_generate_pr_summary',
    'lsp_get_diagnostics', 'lsp_goto_definition', 'run_cargo_check', 'run_tsc_no_emit', 'run_ruff_linter',
    'lancedb_vector_query', 'bm25_lexical_search', 'hybrid_search_fusion',
    'microvm_launch_sandbox', 'microvm_execute_isolated', 'audit_secret_leakage'
  ];

  function toggleAllowed(tool: string) {
    if (selectedAllowedTools.includes(tool)) {
      selectedAllowedTools = selectedAllowedTools.filter(t => t !== tool);
    } else {
      selectedAllowedTools = [...selectedAllowedTools, tool];
    }
  }

  function toggleApproval(tool: string) {
    if (selectedApprovalTools.includes(tool)) {
      selectedApprovalTools = selectedApprovalTools.filter(t => t !== tool);
    } else {
      selectedApprovalTools = [...selectedApprovalTools, tool];
    }
  }

  async function handleSaveAndActivate() {
    const config: CustomModeConfig = {
      mode_id: modeId,
      name: modeName,
      description: description,
      system_prompt: systemPrompt,
      model_slot: modelSlot,
      allowed_tools: selectedAllowedTools,
      requires_approval_tools: selectedApprovalTools,
    };

    try {
      await fetch('http://127.0.0.1:8000/api/modes/custom', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config),
      });

      // Switch to the newly created custom mode
      await fetch('http://127.0.0.1:8000/api/modes/switch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode: 'custom', custom_id: modeId }),
      });
    } catch (err) {
      console.warn('Backend custom mode registration fallback:', err);
    }

    customModesList.update(list => [...list.filter(m => m.mode_id !== modeId), config]);
    workflowMode.update(st => ({
      ...st,
      current_mode: 'custom',
      is_read_only: false,
      requires_approval_for_writes: selectedApprovalTools.length > 0,
      autonomous_tool_execution: true,
      active_slot: modelSlot,
      custom_mode_id: modeId,
    }));

    customModeModalOpen.set(false);
  }
</script>

{#if $customModeModalOpen}
  <div class="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4">
    <div class="relative w-full max-w-2xl rounded-xl border border-indigo-500/30 bg-gray-950 p-6 text-gray-200 shadow-2xl">
      <!-- Modal Header -->
      <div class="flex items-center justify-between border-b border-gray-800 pb-3">
        <div class="flex items-center gap-2">
          <span class="rounded bg-indigo-500/20 p-1 text-indigo-400 font-bold">⚙</span>
          <h2 class="text-base font-semibold text-white">Custom Mode Studio</h2>
        </div>
        <button
          onclick={() => customModeModalOpen.set(false)}
          class="rounded p-1 text-gray-400 hover:bg-gray-800 hover:text-white transition-colors"
        >
          ✕
        </button>
      </div>

      <!-- Form Body -->
      <div class="mt-4 space-y-4 max-h-[70vh] overflow-y-auto pr-1 text-xs">
        <div class="grid grid-cols-2 gap-3">
          <div>
            <label class="block mb-1 text-gray-400 font-medium">Mode Identifier (Slug)</label>
            <input
              type="text"
              bind:value={modeId}
              class="w-full rounded border border-gray-800 bg-black/50 px-3 py-1.5 text-white focus:border-indigo-500 focus:outline-none"
            />
          </div>
          <div>
            <label class="block mb-1 text-gray-400 font-medium">Display Name</label>
            <input
              type="text"
              bind:value={modeName}
              class="w-full rounded border border-gray-800 bg-black/50 px-3 py-1.5 text-white focus:border-indigo-500 focus:outline-none"
            />
          </div>
        </div>

        <div>
          <label class="block mb-1 text-gray-400 font-medium">Description</label>
          <input
            type="text"
            bind:value={description}
            class="w-full rounded border border-gray-800 bg-black/50 px-3 py-1.5 text-white focus:border-indigo-500 focus:outline-none"
          />
        </div>

        <div>
          <label class="block mb-1 text-gray-400 font-medium">System Instructions / Prompts</label>
          <textarea
            rows="3"
            bind:value={systemPrompt}
            class="w-full rounded border border-gray-800 bg-black/50 px-3 py-2 text-white font-mono text-xs focus:border-indigo-500 focus:outline-none"
          ></textarea>
        </div>

        <div>
          <label class="block mb-1 text-gray-400 font-medium">Model Slot Binding</label>
          <select
            bind:value={modelSlot}
            class="w-full rounded border border-gray-800 bg-black/50 px-3 py-1.5 text-white focus:border-indigo-500 focus:outline-none"
          >
            <option value="slot1_edge">Slot 1 (Pinned Edge FIM • ≤8 GB VRAM • Sweep/Qwen/Zeta)</option>
            <option value="slot2_driver">Slot 2 (Primary Daily Driver • 12–24 GB VRAM • Gemma/Codestral/Qwen3)</option>
            <option value="slot3_heavy">Slot 3 (Heavy Agent / Cloud Fallback • DeepSeek/GLM/Kimi)</option>
          </select>
        </div>

        <!-- Tool Permission Whitelist Grid -->
        <div>
          <label class="block mb-1 text-gray-400 font-medium">Allowed Tools (Whitelist)</label>
          <div class="grid grid-cols-2 gap-1.5 rounded border border-gray-900 bg-black/40 p-2 max-h-36 overflow-y-auto">
            {#each availableTools as tool}
              <label class="flex items-center gap-1.5 cursor-pointer text-[11px] text-gray-300 hover:text-white">
                <input
                  type="checkbox"
                  checked={selectedAllowedTools.includes(tool)}
                  onchange={() => toggleAllowed(tool)}
                  class="rounded border-gray-700 bg-gray-900 text-indigo-500 focus:ring-0"
                />
                <span class="font-mono">{tool}</span>
              </label>
            {/each}
          </div>
        </div>

        <div>
          <label class="block mb-1 text-gray-400 font-medium">Require Developer Approval For:</label>
          <div class="grid grid-cols-2 gap-1.5 rounded border border-gray-900 bg-black/40 p-2 max-h-28 overflow-y-auto">
            {#each selectedAllowedTools as tool}
              <label class="flex items-center gap-1.5 cursor-pointer text-[11px] text-amber-300 hover:text-amber-200">
                <input
                  type="checkbox"
                  checked={selectedApprovalTools.includes(tool)}
                  onchange={() => toggleApproval(tool)}
                  class="rounded border-gray-700 bg-gray-900 text-amber-500 focus:ring-0"
                />
                <span class="font-mono">{tool}</span>
              </label>
            {/each}
          </div>
        </div>
      </div>

      <!-- Modal Footer -->
      <div class="mt-6 flex items-center justify-end gap-3 border-t border-gray-800 pt-3">
        <button
          onclick={() => customModeModalOpen.set(false)}
          class="rounded px-3 py-1.5 text-xs text-gray-400 hover:bg-gray-800 hover:text-white transition-colors"
        >
          Cancel
        </button>
        <button
          onclick={handleSaveAndActivate}
          class="rounded bg-indigo-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500 transition-colors shadow-[0_0_12px_rgba(99,102,241,0.4)]"
        >
          Save & Activate Mode
        </button>
      </div>
    </div>
  </div>
{/if}
