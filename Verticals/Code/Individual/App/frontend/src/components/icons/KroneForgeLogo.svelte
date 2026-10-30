<script lang="ts">
  export let variant: 'base' | 'code' = 'base';
  export let className: string = 'w-8 h-8';
</script>

<svg class={className} viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="logo-grad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#60a5fa" />
      <stop offset="100%" stop-color="#2563eb" />
    </linearGradient>
    <filter id="logo-glow" x="-20%" y="-20%" width="140%" height="140%">
      <feGaussianBlur stdDeviation="1.2" result="blur" />
      <feMerge>
        <feMergeNode in="blur" />
        <feMergeNode in="SourceGraphic" />
      </feMerge>
    </filter>
  </defs>

  <!-- Outer Omni Hexagon (Shared Base for all apps) -->
  <polygon 
    points="16,3 28,10 28,22 16,29 4,22 4,10" 
    stroke="url(#logo-grad)" 
    stroke-width="2" 
    fill="none" 
    filter="url(#logo-glow)"
  />

  {#if variant === 'base'}
    <!-- Inner solid hexagon for Base App -->
    <polygon 
      points="16,9 22,12.5 22,19.5 16,23 10,19.5 10,12.5" 
      fill="url(#logo-grad)" 
      filter="url(#logo-glow)"
      opacity="0.9"
    />
  {:else if variant === 'code'}
    <!-- Code Brackets for KroneForge-Code -->
    <g stroke="url(#logo-grad)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" filter="url(#logo-glow)">
      <path d="M12 11L7 16L12 21" />
      <path d="M20 11L25 16L20 21" />
      <path d="M18 9L14 23" stroke-width="1.5" opacity="0.8" />
    </g>
  {/if}
</svg>
