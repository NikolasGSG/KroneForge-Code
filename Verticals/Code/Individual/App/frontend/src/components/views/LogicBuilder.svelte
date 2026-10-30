<script lang="ts">
  import { SvelteFlow, Controls, Background, BackgroundVariant, type Node, type Edge } from '@xyflow/svelte';
  import '@xyflow/svelte/dist/style.css';
  import InputNode from './logic-nodes/InputNode.svelte';
  import AgentNode from './logic-nodes/AgentNode.svelte';
  import OutputNode from './logic-nodes/OutputNode.svelte';
  import Icon from "krone-ui/components/Icon.svelte";
  import { activeLogicGraph } from '../../lib/store';
  import { onMount } from 'svelte';
  import { get } from 'svelte/store';

  const nodeTypes = {
    inputNode: InputNode,
    agentNode: AgentNode,
    outputNode: OutputNode
  };



  let currentPreset = $derived($activeLogicGraph.presetName || 'Custom');
  
  let nodes = $state<Node[]>([]);
  let edges = $state<Edge[]>([]);

  // Keep local state in sync with the global store so SvelteFlow renders properly
  $effect(() => {
    if ($activeLogicGraph) {
      nodes = $activeLogicGraph.nodes.map((n: any) => {
        if (n.type === 'agentNode') {
          return {
            ...n,
            data: { 
              ...n.data, 
              updateAgent: (val: string) => updateNodeData(n.id, { agent: val }),
              updateMCPs: (vals: string[]) => updateNodeData(n.id, { mcps: vals }),
              updateSkills: (vals: string[]) => updateNodeData(n.id, { skills: vals })
            }
          };
        }
        return n;
      });
      edges = $activeLogicGraph.edges;
    }
  });

  function updateNodeData(id: string, newData: any) {
    activeLogicGraph.update(g => {
        const updatedNodes = g.nodes.map((n: any) => {
            if (n.id === id) {
                return { ...n, data: { ...n.data, ...newData } };
            }
            return n;
        });
        return { ...g, nodes: updatedNodes, presetName: 'Custom' };
    });
  }

  async function saveGraph() {
    activeLogicGraph.set({
      nodes: nodes,
      edges: edges,
      presetName: currentPreset
    });
    
    try {
      const { invoke } = await import('@tauri-apps/api/core');
      await invoke('save_workflow', { 
        workflow: {
          nodes: nodes,
          edges: edges,
          presetName: currentPreset
        }
      });
    } catch (e) {
      console.error("Failed to save workflow to disk:", e);
    }
  }

  function addNode(type: 'inputNode' | 'agentNode' | 'outputNode') {
    const newNodeId = `${type}-${Date.now()}`;
    const newNode: Node = {
      id: newNodeId,
      type: type,
      position: { x: Math.random() * 200 + 100, y: Math.random() * 200 + 100 },
      data: type === 'agentNode' ? { 
        agent: 'Architect Agent', 
        mcps: [], 
        skills: [],
      } : {
        label: type === 'inputNode' ? 'USER_PROMPT' : 'RETURN_RESPONSE'
      }
    };
    
    activeLogicGraph.update(g => {
        return { ...g, nodes: [...g.nodes, newNode], presetName: 'Custom' };
    });
  }

  function onEdgeCreate(connection: any) {
    const newEdge: Edge = {
      id: `e${connection.source}-${connection.target}`,
      source: connection.source,
      target: connection.target,
      type: 'default',
      animated: true,
      style: "stroke: #3b82f6; stroke-width: 2px;"
    };
    activeLogicGraph.update(g => {
        return { ...g, edges: [...g.edges, newEdge], presetName: 'Custom' };
    });
    return newEdge;
  }
</script>

<div class="absolute inset-0 flex flex-col bg-transparent z-10 overflow-hidden">
  <div class="h-14 border-b-2 border-black flex items-center justify-between px-6 bg-black/60 shrink-0 relative z-10 backdrop-blur-sm">
    <div class="flex items-center gap-3">
      <div class="text-accent-blue bg-accent-blue/10 p-1.5 rounded border border-accent-blue/30 shadow-[0_0_10px_rgba(59,130,246,0.2)]">
        <Icon name="git-merge" size={18} />
      </div>
      <div>
        <h2 class="text-sm font-bold text-white uppercase tracking-widest drop-shadow-[0_0_5px_rgba(255,255,255,0.5)]">Logic Builder</h2>
        <div class="text-[10px] text-accent-blue uppercase tracking-widest flex items-center gap-2">
          <span class="w-1.5 h-1.5 bg-accent-blue rounded-full animate-pulse shadow-[0_0_5px_rgba(59,130,246,0.8)]"></span>
          Preset: {currentPreset}
        </div>
      </div>
    </div>
    
    <div class="flex items-center gap-2">
      <button onclick={() => addNode('inputNode')} class="px-3 py-1 bg-dark-black border border-dark-gray text-text-muted hover:text-white hover:border-emerald-400 rounded text-[10px] font-bold uppercase tracking-widest transition-colors flex items-center gap-1"><Icon name="plus" size={12}/> Input</button>
      <button onclick={() => addNode('agentNode')} class="px-3 py-1 bg-dark-black border border-dark-gray text-text-muted hover:text-white hover:border-accent-blue rounded text-[10px] font-bold uppercase tracking-widest transition-colors flex items-center gap-1"><Icon name="plus" size={12}/> Agent</button>
      <button onclick={() => addNode('outputNode')} class="px-3 py-1 bg-dark-black border border-dark-gray text-text-muted hover:text-white hover:border-purple-400 rounded text-[10px] font-bold uppercase tracking-widest transition-colors flex items-center gap-1"><Icon name="plus" size={12}/> Output</button>
      <div class="w-px h-6 bg-dark-gray/50 mx-2"></div>
      <button 
        onclick={saveGraph}
        class="flex items-center gap-2 px-4 py-1.5 bg-accent-blue/20 border border-accent-blue hover:bg-accent-blue hover:text-white text-accent-blue rounded uppercase tracking-widest font-bold text-[10px] transition-all shadow-[0_0_15px_rgba(59,130,246,0.3)] hover:shadow-[0_0_25px_rgba(59,130,246,0.5)]"
      >
        <Icon name="save" size={14} />
        Set Active Workflow
      </button>
    </div>
  </div>

  <div class="flex-1 w-full relative min-h-0">
    <div class="absolute inset-0">
      <SvelteFlow 
        bind:nodes={nodes as any} 
        bind:edges={edges as any} 
        nodeTypes={nodeTypes as any} 
        fitView 
        minZoom={0.2} 
        maxZoom={2}
        onedgecreate={onEdgeCreate}
        nodesDraggable={true}
        nodesConnectable={true}
        elementsSelectable={true}
        deleteKeyCode={['Backspace', 'Delete']}
      >
        <Background variant={BackgroundVariant.Lines} bgColor="#1a1f2e" gap={20} size={1} />
        <Controls />
      </SvelteFlow>
    </div>
  </div>
</div>

<style>
  :global(.svelte-flow) {
    background-color: transparent !important;
  }
  :global(.svelte-flow__panel.svelte-flow__controls) {
    background: rgba(0, 0, 0, 0.8);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 4px;
    overflow: hidden;
  }
  :global(.svelte-flow__controls-button) {
    background: transparent;
    border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    fill: #8892b0;
    transition: all 0.2s;
  }
  :global(.svelte-flow__controls-button:hover) {
    background: rgba(59, 130, 246, 0.2);
    fill: #fff;
  }
  :global(.svelte-flow__edge-path) {
    stroke: rgba(59, 130, 246, 0.5);
    stroke-width: 2;
  }
</style>
