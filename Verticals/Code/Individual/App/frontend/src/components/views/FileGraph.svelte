<script lang="ts">
  import { invoke } from '@tauri-apps/api/core';
  import Icon from "krone-ui/components/Icon.svelte";
  import { open } from '@tauri-apps/plugin-dialog';
  import { onMount } from 'svelte';

  // ─── Types ───────────────────────────────────────────────────────────────────
  interface FileNode {
    id: string;
    name: string;
    path: string;
    isDir: boolean;
    children: FileNode[];
    expanded: boolean;
    x: number;
    y: number;
    // visual
    depth: number;
    parentId: string | null;
  }

  // ─── State ───────────────────────────────────────────────────────────────────
  let rootPath = $state<string | null>(null);
  let rootNode = $state<FileNode | null>(null);
  let isLoading = $state(false);

  // ─── Layout constants ────────────────────────────────────────────────────────
  const H_SPACING = 240;
  const V_SPACING = 48;
  const NODE_W = 160;
  const NODE_H = 40;

  // ─── Core: Build a flat map of visible nodes + edges ────────────────────────
  let visibleNodes = $derived.by(() => {
    if (!rootNode) return [];
    const result: FileNode[] = [];
    collectVisible(rootNode, result);
    return result;
  });

  let edges = $derived.by(() => {
    const lines: { x1: number; y1: number; x2: number; y2: number; id: string }[] = [];
    if (!rootNode) return lines;
    collectEdges(rootNode, lines);
    return lines;
  });

  function collectVisible(node: FileNode, acc: FileNode[]) {
    acc.push(node);
    if (node.expanded) {
      for (const child of node.children) {
        collectVisible(child, acc);
      }
    }
  }

  function collectEdges(node: FileNode, acc: any[]) {
    if (node.expanded) {
      for (const child of node.children) {
        acc.push({
          id: `${node.id}-${child.id}`,
          x1: node.x + NODE_W,
          y1: node.y + NODE_H / 2,
          x2: child.x,
          y2: child.y + NODE_H / 2,
        });
        collectEdges(child, acc);
      }
    }
  }

  // ─── Layout: Assign x/y positions recursively ────────────────────────────────
  function layoutNode(node: FileNode, depth: number, yOffset: number): number {
    node.x = depth * H_SPACING + 40;
    node.depth = depth;

    // Place the node at the current cursor
    node.y = yOffset;
    let cursor = yOffset + V_SPACING;

    // Recursively place children below
    if (node.expanded && node.children.length > 0) {
      for (const child of node.children) {
        cursor = layoutNode(child, depth + 1, cursor);
      }
    }

    return cursor;
  }

  function relayout() {
    if (rootNode) {
      layoutNode(rootNode, 0, 40);
      // Trigger reactivity
      rootNode = { ...rootNode };
    }
  }

  // ─── SVG canvas size ─────────────────────────────────────────────────────────
  let canvasWidth = $derived.by(() => {
    if (!visibleNodes.length) return 800;
    return Math.max(...visibleNodes.map(n => n.x + NODE_W + 60));
  });
  let canvasHeight = $derived.by(() => {
    if (!visibleNodes.length) return 600;
    return Math.max(...visibleNodes.map(n => n.y + NODE_H + 60));
  });

  // ─── File system loading ──────────────────────────────────────────────────────
  async function pickRootFolder() {
    const selected = await open({ directory: true, multiple: false });
    if (selected && typeof selected === 'string') {
      rootPath = selected;
      await loadDirectory(selected, null);
    }
  }

  async function loadDirectory(path: string, parentId: string | null): Promise<void> {
    isLoading = true;
    try {
      const entries: { name: string; path: string; is_dir: boolean }[] = await invoke('list_directory_entries', { path });
      const id = path;
      const name = path.split(/[\\/]/).pop() || path;

      const children: FileNode[] = entries.map(e => ({
        id: e.path,
        name: e.name,
        path: e.path,
        isDir: e.is_dir,
        children: [],
        expanded: false,
        x: 0,
        y: 0,
        depth: 0,
        parentId: id,
      }));

      if (parentId === null) {
        // Building root
        rootNode = {
          id,
          name,
          path,
          isDir: true,
          children,
          expanded: true,
          x: 0,
          y: 0,
          depth: 0,
          parentId: null,
        };
      } else {
        // Update existing node in the tree
        if (rootNode) {
          updateNodeChildren(rootNode, parentId, children);
          rootNode = { ...rootNode };
        }
      }
      relayout();
    } catch (e: any) {
      console.error('Failed to list directory:', e);
    } finally {
      isLoading = false;
    }
  }

  function updateNodeChildren(node: FileNode, targetId: string, children: FileNode[]) {
    if (node.id === targetId) {
      node.children = children;
      return;
    }
    for (const child of node.children) {
      updateNodeChildren(child, targetId, children);
    }
  }

  // ─── Toggle node ──────────────────────────────────────────────────────────────
  async function toggleNode(node: FileNode) {
    if (!node.isDir) {
      // Double-click handled separately; single click on file does nothing
      return;
    }
    node.expanded = !node.expanded;

    if (node.expanded && node.children.length === 0) {
      // Lazy load children
      await loadDirectory(node.path, node.id);
    } else {
      relayout();
      rootNode = { ...rootNode! };
    }
  }

  async function handleNodeDoubleClick(node: FileNode) {
    if (!node.isDir) {
      try {
        await invoke('launch_kronecode', { openPath: node.path });
      } catch (e) {
        console.error('Failed to launch KroneCode IDE:', e);
        alert(`Failed to launch IDE: ${e}`);
      }
    }
  }

  // ─── Pan/Zoom ─────────────────────────────────────────────────────────────────
  let svgEl = $state<SVGSVGElement | null>(null);
  let panX = $state(0);
  let panY = $state(0);
  let scale = $state(1);
  let isPanning = $state(false);
  let lastMouse = { x: 0, y: 0 };

  function onMouseDown(e: MouseEvent) {
    if ((e.target as SVGElement).closest('.graph-node')) return;
    isPanning = true;
    lastMouse = { x: e.clientX, y: e.clientY };
  }
  function onMouseMove(e: MouseEvent) {
    if (!isPanning) return;
    panX += e.clientX - lastMouse.x;
    panY += e.clientY - lastMouse.y;
    lastMouse = { x: e.clientX, y: e.clientY };
  }
  function onMouseUp() { isPanning = false; }
  function onWheel(e: WheelEvent) {
    e.preventDefault();
    const delta = e.deltaY > 0 ? 0.9 : 1.1;
    scale = Math.max(0.2, Math.min(3, scale * delta));
  }

  // ─── Icon color per node type ────────────────────────────────────────────────
  function nodeAccent(node: FileNode): string {
    if (node.isDir) return node.expanded ? '#3b82f6' : '#6b7280';
    const ext = node.name.split('.').pop()?.toLowerCase();
    if (['ts', 'tsx', 'js', 'jsx'].includes(ext || '')) return '#f59e0b';
    if (['svelte'].includes(ext || '')) return '#f97316';
    if (['rs'].includes(ext || '')) return '#ef4444';
    if (['py'].includes(ext || '')) return '#10b981';
    if (['json', 'toml', 'yaml', 'yml'].includes(ext || '')) return '#8b5cf6';
    if (['md', 'txt'].includes(ext || '')) return '#6b7280';
    return '#475569';
  }

  onMount(() => {
    // Nothing auto-loaded — user picks the folder
  });
</script>

<div class="absolute inset-0 flex flex-col bg-transparent">
  <div class="absolute inset-0 bg-grid-pattern opacity-[0.15] pointer-events-none mix-blend-overlay"></div>

  <!-- Header -->
  <div class="h-16 border-b-2 border-black flex items-center px-6 justify-between bg-transparent backdrop-blur-md z-10 shrink-0 shadow-lg">
    <div class="flex items-center gap-3 text-white uppercase tracking-widest font-bold text-sm">
      <Icon name="folder" size={18} className="text-accent-blue glow-accent" />
      File Graph
      {#if rootPath}
        <span class="text-[10px] font-mono text-text-muted normal-case tracking-normal ml-1 truncate max-w-xs">
          — {rootPath.split(/[\\/]/).pop()}
        </span>
      {/if}
    </div>
    <div class="flex items-center gap-4">
      {#if isLoading}
        <div class="flex items-center gap-2 text-[9px] text-accent-blue uppercase tracking-widest font-bold">
          <div class="w-1.5 h-1.5 bg-accent-blue rounded-full animate-ping"></div>
          Loading...
        </div>
      {/if}
      <button
        onclick={pickRootFolder}
        class="flex items-center gap-2 px-4 py-1.5 bg-accent-blue/20 border border-accent-blue hover:bg-accent-blue hover:text-white text-accent-blue rounded uppercase tracking-widest font-bold text-[10px] transition-all"
      >
        <Icon name="folder" size={14} /> Open Folder
      </button>
      <!-- Zoom controls -->
      <div class="flex items-center gap-1 border border-dark-gray rounded overflow-hidden">
        <button onclick={() => scale = Math.min(3, scale * 1.2)} class="px-2 py-1 text-text-muted hover:text-white hover:bg-dark-gray text-xs transition-colors">+</button>
        <span class="px-2 text-[9px] font-mono text-text-muted">{Math.round(scale * 100)}%</span>
        <button onclick={() => scale = Math.max(0.2, scale * 0.8)} class="px-2 py-1 text-text-muted hover:text-white hover:bg-dark-gray text-xs transition-colors">−</button>
        <button onclick={() => { scale = 1; panX = 0; panY = 0; }} class="px-2 py-1 text-text-muted hover:text-white hover:bg-dark-gray text-xs transition-colors border-l border-dark-gray">⌖</button>
      </div>
    </div>
  </div>

  <!-- Canvas -->
  <div class="flex-1 relative min-h-0 overflow-hidden">
    {#if !rootNode}
      <!-- Empty state -->
      <div class="absolute inset-0 flex flex-col items-center justify-center gap-4">
        <div class="w-20 h-20 rounded-2xl border-2 border-dashed border-dark-gray flex items-center justify-center">
          <Icon name="folder" size={36} className="text-text-muted/40" />
        </div>
        <div class="text-center">
          <div class="text-sm font-bold text-text-muted uppercase tracking-widest">No Folder Open</div>
          <div class="text-xs text-text-muted/50 mt-1">Click "Open Folder" to visualize your project as a graph</div>
        </div>
        <button
          onclick={pickRootFolder}
          class="flex items-center gap-2 px-6 py-2.5 bg-accent-blue/20 border border-accent-blue hover:bg-accent-blue hover:text-white text-accent-blue rounded uppercase tracking-widest font-bold text-xs transition-all shadow-[0_0_20px_rgba(59,130,246,0.2)]"
        >
          <Icon name="folder" size={16} /> Open Folder
        </button>
      </div>
    {:else}
      <!-- Graph SVG canvas -->
      <!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
      <svg
        bind:this={svgEl}
        class="w-full h-full cursor-{isPanning ? 'grabbing' : 'grab'}"
        style="background: transparent;"
        onmousedown={onMouseDown}
        onmousemove={onMouseMove}
        onmouseup={onMouseUp}
        onwheel={onWheel}
        role="img"
        aria-label="File graph"
      >
        <defs>
          <marker id="arrow" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
            <path d="M0,0 L0,6 L6,3 z" fill="rgba(59,130,246,0.4)" />
          </marker>
        </defs>

        <g transform="translate({panX},{panY}) scale({scale})">
          <!-- Edges -->
          {#each edges as edge (edge.id)}
            <path
              d="M{edge.x1},{edge.y1} L{edge.x1 + 40},{edge.y1} L{edge.x1 + 40},{edge.y2} L{edge.x2},{edge.y2}"
              fill="none"
              stroke="rgba(59,130,246,0.25)"
              stroke-width="1.5"
              marker-end="url(#arrow)"
            />
          {/each}

          <!-- Nodes -->
          {#each visibleNodes as node (node.id)}
            {@const accent = nodeAccent(node)}
            <!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
            <g
              class="graph-node cursor-pointer"
              transform="translate({node.x},{node.y})"
              onclick={() => toggleNode(node)}
              ondblclick={() => handleNodeDoubleClick(node)}
              role="button"
              tabindex="0"
              aria-label={node.name}
              onkeydown={(e) => e.key === 'Enter' && toggleNode(node)}
            >
              <!-- Node background -->
              <rect
                x="0" y="0"
                width={NODE_W} height={NODE_H}
                rx="6"
                fill="rgba(5,8,14,0.95)"
                stroke={accent}
                stroke-width="1.5"
                style="filter: drop-shadow(0 0 6px {accent}44);"
              />

              <!-- Folder open/close indicator -->
              {#if node.isDir}
                <rect
                  x="0" y="0"
                  width="4" height={NODE_H}
                  rx="3"
                  fill={node.expanded ? accent : 'rgba(107,114,128,0.4)'}
                />
                <!-- Chevron icon -->
                <text x="12" y={NODE_H / 2 + 5} font-size="12" fill={accent} font-family="monospace">
                  {node.expanded ? '▾' : '▸'}
                </text>
              {:else}
                <!-- File dot -->
                <circle cx="8" cy={NODE_H / 2} r="3" fill={accent} style="filter: drop-shadow(0 0 4px {accent});" />
              {/if}

              <!-- Node label -->
              <text
                x={node.isDir ? 30 : 18}
                y={NODE_H / 2 + 4}
                font-size="11"
                font-family="'JetBrains Mono', 'Fira Code', monospace"
                fill={node.isDir ? 'white' : '#94a3b8'}
                font-weight={node.isDir ? 'bold' : 'normal'}
              >
                {node.name.length > 16 ? node.name.slice(0, 14) + '…' : node.name}
              </text>

              <!-- File extension badge -->
              {#if !node.isDir}
                {@const ext = node.name.split('.').pop()}
                {#if ext && ext !== node.name}
                  <rect x={NODE_W - 34} y={NODE_H / 2 - 8} width={28} height={14} rx="3" fill="rgba(0,0,0,0.5)" stroke={accent} stroke-width="0.5" />
                  <text x={NODE_W - 20} y={NODE_H / 2 + 3} font-size="7" fill={accent} text-anchor="middle" font-family="monospace" font-weight="bold">
                    .{ext.toUpperCase().slice(0, 4)}
                  </text>
                {/if}
              {/if}

              <!-- Expanded children count badge for dirs -->
              {#if node.isDir && !node.expanded && node.children.length > 0}
                <circle cx={NODE_W - 10} cy="10" r="8" fill={accent} opacity="0.8" />
                <text x={NODE_W - 10} y="14" font-size="8" fill="white" text-anchor="middle" font-weight="bold">
                  {node.children.length}
                </text>
              {/if}
            </g>
          {/each}
        </g>
      </svg>

      <!-- Legend -->
      <div class="absolute bottom-4 left-4 flex items-center gap-4 bg-black/80 backdrop-blur-sm border border-dark-gray/50 rounded px-3 py-2">
        <span class="text-[9px] text-text-muted/50 uppercase tracking-widest font-bold">Legend</span>
        <span class="flex items-center gap-1 text-[9px] text-text-muted"><span class="w-2 h-2 rounded-sm bg-[#3b82f6]"></span> Folder</span>
        <span class="flex items-center gap-1 text-[9px] text-text-muted"><span class="w-2 h-2 rounded-full bg-[#f59e0b]"></span> JS/TS</span>
        <span class="flex items-center gap-1 text-[9px] text-text-muted"><span class="w-2 h-2 rounded-full bg-[#f97316]"></span> Svelte</span>
        <span class="flex items-center gap-1 text-[9px] text-text-muted"><span class="w-2 h-2 rounded-full bg-[#ef4444]"></span> Rust</span>
        <span class="flex items-center gap-1 text-[9px] text-text-muted"><span class="w-2 h-2 rounded-full bg-[#10b981]"></span> Python</span>
        <span class="text-[9px] text-text-muted/40 ml-2">Click to expand · Double-click file to open in IDE</span>
      </div>
    {/if}
  </div>
</div>
