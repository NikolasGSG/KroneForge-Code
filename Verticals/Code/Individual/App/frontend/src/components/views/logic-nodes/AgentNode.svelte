<script lang="ts">
  import { Handle, Position } from '@xyflow/svelte';
  
  export let data: { 
    agent: string; 
    mcps: string[]; 
    skills: string[]; 
    updateAgent: (val: string) => void;
    updateMCPs: (vals: string[]) => void;
    updateSkills: (vals: string[]) => void;
  };
  
  const agents = [
    'Architect', 'Coder', 'Critic', 'Data Analyst', 'Healer',
    'Security Auditor', 'Security Scanner', 'Auto Documenter', 'UX/UI Designer', 'Database Admin',
    'DevOps Engineer', 'QA Tester', 'Tech Lead', 'Lead Software Engineer'
  ];

  const availableMCPs = ['File System', 'Playwright', 'GitHub', 'Postgres', 'Web Search'];
  const availableSkills = ['Code Execution', 'API Calling', 'Web Scraping', 'Data Visualization', 'AST Parsing'];

  // Initialize arrays if they are undefined
  let selectedMCPs: string[] = data.mcps || [];
  let selectedSkills: string[] = data.skills || [];

  function toggleMCP(mcp: string) {
    if (selectedMCPs.includes(mcp)) {
      selectedMCPs = selectedMCPs.filter(m => m !== mcp);
    } else {
      selectedMCPs = [...selectedMCPs, mcp];
    }
    if (data.updateMCPs) data.updateMCPs(selectedMCPs);
  }

  function toggleSkill(skill: string) {
    if (selectedSkills.includes(skill)) {
      selectedSkills = selectedSkills.filter(s => s !== skill);
    } else {
      selectedSkills = [...selectedSkills, skill];
    }
    if (data.updateSkills) data.updateSkills(selectedSkills);
  }
</script>

<div class="bg-[#05080e] tech-border p-3 w-56 shadow-[0_0_20px_rgba(139,92,246,0.1)] flex flex-col gap-3">
  <Handle type="target" position={Position.Left} class="w-3 h-3 bg-purple-500 border border-[#05080e] rounded-full shadow-[0_0_5px_rgba(139,92,246,0.8)] left-[-6px]" />
  
  <div class="text-purple-500 text-xs uppercase font-bold tracking-widest border-b border-purple-500/30 pb-1 flex items-center gap-2">
    <div class="w-1.5 h-1.5 bg-purple-500 rounded-full"></div>
    Agent Node
  </div>
  
  <div class="flex flex-col gap-1">
    <label class="text-[9px] text-text-muted uppercase tracking-widest font-bold" for="role-select">Role</label>
    <select 
      id="role-select"
      class="w-full bg-black/50 border border-[#1a1f2e] text-text-main text-[10px] p-1.5 outline-none focus:border-purple-500/50 rounded-sm appearance-none cursor-pointer"
      bind:value={data.agent}
      onchange={() => data.updateAgent(data.agent)}
    >
      {#each agents as agent}
        <option value={agent}>{agent}</option>
      {/each}
    </select>
  </div>

  <div class="flex flex-col gap-1.5 mt-1">
    <label class="text-[9px] text-text-muted uppercase tracking-widest font-bold" for="mcps-group">Capabilities (MCPs)</label>
    <div id="mcps-group" class="flex flex-wrap gap-1">
      {#each availableMCPs as mcp}
        <button 
          class="text-[8px] px-1.5 py-0.5 rounded border transition-colors {selectedMCPs.includes(mcp) ? 'bg-purple-500/20 border-purple-500 text-purple-400' : 'bg-black/50 border-dark-gray/30 text-text-muted hover:border-dark-gray'}"
          onclick={() => toggleMCP(mcp)}
        >
          {mcp}
        </button>
      {/each}
    </div>
  </div>

  <div class="flex flex-col gap-1.5 mt-1">
    <label class="text-[9px] text-text-muted uppercase tracking-widest font-bold" for="skills-group">Skills</label>
    <div id="skills-group" class="flex flex-wrap gap-1">
      {#each availableSkills as skill}
        <button 
          class="text-[8px] px-1.5 py-0.5 rounded border transition-colors {selectedSkills.includes(skill) ? 'bg-purple-500/20 border-purple-500 text-purple-400' : 'bg-black/50 border-dark-gray/30 text-text-muted hover:border-dark-gray'}"
          onclick={() => toggleSkill(skill)}
        >
          {skill}
        </button>
      {/each}
    </div>
  </div>

  <Handle type="source" position={Position.Right} class="w-3 h-3 bg-purple-500 border border-[#05080e] rounded-full shadow-[0_0_5px_rgba(139,92,246,0.8)] right-[-6px]" />
</div>
