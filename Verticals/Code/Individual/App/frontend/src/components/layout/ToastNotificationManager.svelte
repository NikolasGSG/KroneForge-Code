<script lang="ts">
  import Icon from '../icons/Icon.svelte';
  import { toasts, dismissToast, confirmDialog } from '../../lib/store';

  function handleConfirm() {
    if ($confirmDialog.onConfirm) {
      $confirmDialog.onConfirm();
    }
  }

  function handleCancel() {
    if ($confirmDialog.onCancel) {
      $confirmDialog.onCancel();
    }
  }
</script>

<!-- Toast Notification Container (Bottom Right) -->
<div class="fixed bottom-5 right-5 z-50 flex flex-col gap-2.5 max-w-sm pointer-events-none">
  {#each $toasts as toast (toast.id)}
    <div class="pointer-events-auto bg-[#070b14]/95 border {toast.type === 'error' ? 'border-rose-500/60 shadow-[0_0_20px_rgba(244,63,94,0.25)]' : toast.type === 'warning' ? 'border-amber-500/60 shadow-[0_0_20px_rgba(245,158,11,0.25)]' : toast.type === 'success' ? 'border-emerald-500/60 shadow-[0_0_20px_rgba(16,185,129,0.25)]' : 'border-accent-blue/60 shadow-[0_0_20px_rgba(59,130,246,0.25)]'} rounded-xl p-3.5 backdrop-blur-md toast-animate-in flex items-start gap-3">
      <div class="shrink-0 mt-0.5">
        {#if toast.type === 'error'}
          <Icon name="alert-triangle" size={16} className="text-rose-400" />
        {:else if toast.type === 'warning'}
          <Icon name="alert-triangle" size={16} className="text-amber-400" />
        {:else if toast.type === 'success'}
          <Icon name="check-circle" size={16} className="text-emerald-400" />
        {:else}
          <Icon name="zap" size={16} className="text-accent-blue" />
        {/if}
      </div>

      <div class="flex-1 min-w-0">
        {#if toast.title}
          <div class="text-xs font-bold font-mono text-white mb-0.5">{toast.title}</div>
        {/if}
        <p class="text-xs text-text-muted font-mono leading-relaxed break-words">{toast.message}</p>
      </div>

      <button 
        onclick={() => dismissToast(toast.id)}
        class="shrink-0 text-text-muted hover:text-white transition-colors p-0.5"
        aria-label="Dismiss toast"
      >
        <Icon name="x" size={13} />
      </button>
    </div>
  {/each}
</div>

<!-- Non-Blocking Confirmation Modal Dialog -->
{#if $confirmDialog.isOpen}
  <div class="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
    <div class="bg-[#05080e] border {$confirmDialog.isDestructive ? 'border-rose-500/60 shadow-[0_0_50px_rgba(244,63,94,0.2)]' : 'border-accent-blue/50 shadow-[0_0_50px_rgba(59,130,246,0.2)]'} rounded-2xl max-w-md w-full p-6 space-y-4">
      <div class="flex items-center gap-3">
        <div class="w-10 h-10 rounded-xl {$confirmDialog.isDestructive ? 'bg-rose-500/15 border border-rose-500/30 text-rose-400' : 'bg-accent-blue/15 border border-accent-blue/30 text-accent-blue'} flex items-center justify-center shrink-0">
          <Icon name={$confirmDialog.isDestructive ? 'alert-triangle' : 'shield'} size={20} />
        </div>
        <div>
          <h3 class="text-sm font-bold font-mono text-white uppercase tracking-wider">{$confirmDialog.title || 'Confirmation Required'}</h3>
          <span class="text-[10px] text-text-muted font-mono">NON-BLOCKING MODAL GATE</span>
        </div>
      </div>

      <p class="text-xs text-text-muted font-mono leading-relaxed">
        {$confirmDialog.message}
      </p>

      <div class="flex items-center justify-end gap-3 pt-2 border-t border-dark-gray/30">
        <button 
          onclick={handleCancel}
          class="px-4 py-2 rounded-lg border border-dark-gray text-xs font-mono font-bold text-text-muted hover:text-white hover:bg-dark-gray/40 transition-all"
        >
          {$confirmDialog.cancelLabel || 'Cancel'}
        </button>
        <button 
          onclick={handleConfirm}
          class="px-5 py-2 rounded-lg {$confirmDialog.isDestructive ? 'bg-rose-600 hover:bg-rose-500 text-white shadow-[0_0_15px_rgba(244,63,94,0.4)]' : 'bg-accent-blue hover:bg-accent-blue/80 text-white shadow-[0_0_15px_rgba(59,130,246,0.4)]'} text-xs font-mono font-bold transition-all"
        >
          {$confirmDialog.confirmLabel || 'Confirm'}
        </button>
      </div>
    </div>
  </div>
{/if}
