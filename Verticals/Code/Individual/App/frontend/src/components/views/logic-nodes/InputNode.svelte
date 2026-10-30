<script lang="ts">
  import { Handle, Position } from '@xyflow/svelte';
  
</script>

<div class="bg-[#05080e] tech-border p-3 w-48 shadow-[0_0_20px_rgba(59,130,246,0.1)]">
  <div class="text-accent-blue text-xs uppercase font-bold tracking-widest mb-1 border-b border-accent-blue/30 pb-1 flex items-center gap-2">
    <div class="w-1.5 h-1.5 bg-accent-blue rounded-full"></div>
    Chat Context
  </div>
  <div class="text-[10px] text-text-muted mt-2 italic">Injects prompt from Chat View</div>
  <Handle type="source" position={Position.Right} class="w-3 h-3 bg-accent-blue border border-[#05080e] rounded-full shadow-[0_0_5px_rgba(59,130,246,0.8)] right-[-6px]" />
</div>
