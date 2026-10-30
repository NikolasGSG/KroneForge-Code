<script lang="ts">
  import { Handle, Position } from '@xyflow/svelte';
</script>

<div class="bg-[#05080e] tech-border p-3 w-48 shadow-[0_0_20px_rgba(16,185,129,0.1)]">
  <Handle type="target" position={Position.Left} class="w-3 h-3 bg-emerald-500 border border-[#05080e] rounded-full shadow-[0_0_5px_rgba(16,185,129,0.8)] left-[-6px]" />
  
  <div class="text-emerald-500 text-xs uppercase font-bold tracking-widest border-b border-emerald-500/30 pb-1 flex items-center gap-2">
    <div class="w-1.5 h-1.5 bg-emerald-500 rounded-full"></div>
    Output Node
  </div>
  <div class="text-text-muted text-[10px] mt-2 italic">Yields final result to log stream</div>
</div>
