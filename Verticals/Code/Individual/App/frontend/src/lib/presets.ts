export const presets: any = {
  'preset_fast': {
    nodes: [
      { id: 'in', type: 'inputNode', position: { x: 40, y: 200 }, data: {} },
      { id: '1', type: 'agentNode', data: { agent: 'Senior Coder', mcps: ['File System'], skills: ['Code Execution'] }, position: { x: 280, y: 200 } },
      { id: '2', type: 'agentNode', data: { agent: 'Code Reviewer', mcps: [], skills: ['AST Parsing'] }, position: { x: 520, y: 200 } },
      { id: 'out', type: 'outputNode', position: { x: 760, y: 200 }, data: {} }
    ],
    edges: [
      { id: 'e1', source: 'in', target: '1' },
      { id: 'e2', source: '1', target: '2' },
      { id: 'e3', source: '2', target: 'out' }
    ]
  },
  'preset_general': {
    nodes: [
      { id: 'in', type: 'inputNode', position: { x: 40, y: 200 }, data: {} },
      { id: '1', type: 'agentNode', data: { agent: 'Tech Lead', mcps: [], skills: [] }, position: { x: 280, y: 200 } },
      { id: '2', type: 'agentNode', data: { agent: 'Coder', mcps: ['File System'], skills: ['Code Execution'] }, position: { x: 520, y: 200 } },
      { id: '3', type: 'agentNode', data: { agent: 'QA Tester', mcps: ['Playwright'], skills: [] }, position: { x: 760, y: 200 } },
      { id: 'out', type: 'outputNode', position: { x: 1000, y: 200 }, data: {} }
    ],
    edges: [
      { id: 'e1', source: 'in', target: '1' },
      { id: 'e2', source: '1', target: '2' },
      { id: 'e3', source: '2', target: '3' },
      { id: 'e4', source: '3', target: 'out' }
    ]
  },
  'preset_deep': {
    nodes: [
      { id: 'in', type: 'inputNode', position: { x: 40, y: 280 }, data: {} },
      { id: '1', type: 'agentNode', data: { agent: 'System Architect', mcps: [], skills: [] }, position: { x: 270, y: 280 } },
      { id: '2', type: 'agentNode', data: { agent: 'Database Admin', mcps: ['Postgres'], skills: [] }, position: { x: 510, y: 130 } },
      { id: '3', type: 'agentNode', data: { agent: 'Backend Engineer', mcps: ['File System'], skills: ['Code Execution'] }, position: { x: 510, y: 280 } },
      { id: '4', type: 'agentNode', data: { agent: 'Frontend Engineer', mcps: ['Playwright'], skills: ['Web Scraping'] }, position: { x: 510, y: 430 } },
      { id: '5', type: 'agentNode', data: { agent: 'Integration Lead', mcps: [], skills: [] }, position: { x: 760, y: 280 } },
      { id: '6', type: 'agentNode', data: { agent: 'QA Tester', mcps: [], skills: ['Code Execution'] }, position: { x: 1000, y: 280 } },
      { id: 'out', type: 'outputNode', position: { x: 1240, y: 280 }, data: {} }
    ],
    edges: [
      { id: 'e1', source: 'in', target: '1' },
      { id: 'e2', source: '1', target: '2' },
      { id: 'e3', source: '1', target: '3' },
      { id: 'e4', source: '1', target: '4' },
      { id: 'e5', source: '2', target: '5' },
      { id: 'e6', source: '3', target: '5' },
      { id: 'e7', source: '4', target: '5' },
      { id: 'e8', source: '5', target: '6' },
      { id: 'e9', source: '6', target: 'out' }
    ]
  },
  'preset_security': {
    nodes: [
      { id: 'in', type: 'inputNode', position: { x: 40, y: 200 }, data: {} },
      { id: '1', type: 'agentNode', data: { agent: 'Security Analyst', mcps: [], skills: ['AST Parsing'] }, position: { x: 280, y: 200 } },
      { id: '2', type: 'agentNode', data: { agent: 'Penetration Tester', mcps: ['Playwright'], skills: ['Code Execution'] }, position: { x: 520, y: 200 } },
      { id: '3', type: 'agentNode', data: { agent: 'Healer', mcps: ['File System'], skills: [] }, position: { x: 760, y: 200 } },
      { id: 'out', type: 'outputNode', position: { x: 1000, y: 200 }, data: {} }
    ],
    edges: [
      { id: 'e1', source: 'in', target: '1' },
      { id: 'e2', source: '1', target: '2' },
      { id: 'e3', source: '2', target: '3' },
      { id: 'e4', source: '3', target: 'out' }
    ]
  },
  'preset_uiux': {
    nodes: [
      { id: 'in', type: 'inputNode', position: { x: 40, y: 200 }, data: {} },
      { id: '1', type: 'agentNode', data: { agent: 'UX/UI Designer', mcps: ['Playwright'], skills: ['Web Scraping'] }, position: { x: 280, y: 200 } },
      { id: '2', type: 'agentNode', data: { agent: 'Frontend Engineer', mcps: ['File System'], skills: ['Code Execution'] }, position: { x: 520, y: 200 } },
      { id: '3', type: 'agentNode', data: { agent: 'Accessibility Checker', mcps: [], skills: ['AST Parsing'] }, position: { x: 760, y: 200 } },
      { id: 'out', type: 'outputNode', position: { x: 1000, y: 200 }, data: {} }
    ],
    edges: [
      { id: 'e1', source: 'in', target: '1' },
      { id: 'e2', source: '1', target: '2' },
      { id: 'e3', source: '2', target: '3' },
      { id: 'e4', source: '3', target: 'out' }
    ]
  },
  'preset_data_science': {
    nodes: [
      { id: 'in', type: 'inputNode', position: { x: 40, y: 200 }, data: {} },
      { id: '1', type: 'agentNode', data: { agent: 'Data Engineer', mcps: ['Postgres'], skills: ['Code Execution'] }, position: { x: 280, y: 200 } },
      { id: '2', type: 'agentNode', data: { agent: 'ML Researcher', mcps: [], skills: ['Model Training'] }, position: { x: 520, y: 200 } },
      { id: '3', type: 'agentNode', data: { agent: 'Data Visualization Expert', mcps: ['File System'], skills: ['Code Execution'] }, position: { x: 760, y: 200 } },
      { id: 'out', type: 'outputNode', position: { x: 1000, y: 200 }, data: {} }
    ],
    edges: [
      { id: 'e1', source: 'in', target: '1' },
      { id: 'e2', source: '1', target: '2' },
      { id: 'e3', source: '2', target: '3' },
      { id: 'e4', source: '3', target: 'out' }
    ]
  },
  'preset_cloud_devops': {
    nodes: [
      { id: 'in', type: 'inputNode', position: { x: 40, y: 200 }, data: {} },
      { id: '1', type: 'agentNode', data: { agent: 'DevOps Architect', mcps: ['GitHub'], skills: [] }, position: { x: 280, y: 200 } },
      { id: '2', type: 'agentNode', data: { agent: 'Cloud Security Specialist', mcps: [], skills: ['AST Parsing'] }, position: { x: 520, y: 100 } },
      { id: '3', type: 'agentNode', data: { agent: 'Infrastructure Coder', mcps: ['File System'], skills: ['Code Execution'] }, position: { x: 520, y: 300 } },
      { id: 'out', type: 'outputNode', position: { x: 760, y: 200 }, data: {} }
    ],
    edges: [
      { id: 'e1', source: 'in', target: '1' },
      { id: 'e2', source: '1', target: '2' },
      { id: 'e3', source: '1', target: '3' },
      { id: 'e4', source: '2', target: 'out' },
      { id: 'e5', source: '3', target: 'out' }
    ]
  },
  'preset_performance': {
    nodes: [
      { id: 'in', type: 'inputNode', position: { x: 40, y: 200 }, data: {} },
      { id: '1', type: 'agentNode', data: { agent: 'Performance Profiler', mcps: [], skills: ['Profiling'] }, position: { x: 280, y: 200 } },
      { id: '2', type: 'agentNode', data: { agent: 'Low-Level Coder', mcps: ['File System'], skills: ['Code Execution'] }, position: { x: 520, y: 200 } },
      { id: '3', type: 'agentNode', data: { agent: 'Load Tester', mcps: ['Playwright'], skills: [] }, position: { x: 760, y: 200 } },
      { id: 'out', type: 'outputNode', position: { x: 1000, y: 200 }, data: {} }
    ],
    edges: [
      { id: 'e1', source: 'in', target: '1' },
      { id: 'e2', source: '1', target: '2' },
      { id: 'e3', source: '2', target: '3' },
      { id: 'e4', source: '3', target: 'out' }
    ]
  },
  'preset_legacy': {
    nodes: [
      { id: 'in', type: 'inputNode', position: { x: 40, y: 200 }, data: {} },
      { id: '1', type: 'agentNode', data: { agent: 'Legacy Code Analyst', mcps: ['File System'], skills: ['AST Parsing'] }, position: { x: 280, y: 200 } },
      { id: '2', type: 'agentNode', data: { agent: 'Modernization Lead', mcps: [], skills: [] }, position: { x: 520, y: 200 } },
      { id: '3', type: 'agentNode', data: { agent: 'Coder', mcps: ['File System'], skills: ['Code Execution'] }, position: { x: 760, y: 100 } },
      { id: '4', type: 'agentNode', data: { agent: 'Unit Tester', mcps: [], skills: ['Code Execution'] }, position: { x: 760, y: 300 } },
      { id: 'out', type: 'outputNode', position: { x: 1000, y: 200 }, data: {} }
    ],
    edges: [
      { id: 'e1', source: 'in', target: '1' },
      { id: 'e2', source: '1', target: '2' },
      { id: 'e3', source: '2', target: '3' },
      { id: 'e4', source: '2', target: '4' },
      { id: 'e5', source: '3', target: 'out' },
      { id: 'e6', source: '4', target: 'out' }
    ]
  },
  'preset_documentation': {
    nodes: [
      { id: 'in', type: 'inputNode', position: { x: 40, y: 200 }, data: {} },
      { id: '1', type: 'agentNode', data: { agent: 'Code Reader', mcps: ['File System'], skills: ['AST Parsing'] }, position: { x: 280, y: 200 } },
      { id: '2', type: 'agentNode', data: { agent: 'Technical Writer', mcps: [], skills: [] }, position: { x: 520, y: 200 } },
      { id: '3', type: 'agentNode', data: { agent: 'API Documenter', mcps: [], skills: [] }, position: { x: 760, y: 200 } },
      { id: 'out', type: 'outputNode', position: { x: 1000, y: 200 }, data: {} }
    ],
    edges: [
      { id: 'e1', source: 'in', target: '1' },
      { id: 'e2', source: '1', target: '2' },
      { id: 'e3', source: '2', target: '3' },
      { id: 'e4', source: '3', target: 'out' }
    ]
  },
  'preset_mobile': {
    nodes: [
      { id: 'in', type: 'inputNode', position: { x: 40, y: 200 }, data: {} },
      { id: '1', type: 'agentNode', data: { agent: 'Mobile Architect', mcps: [], skills: [] }, position: { x: 280, y: 200 } },
      { id: '2', type: 'agentNode', data: { agent: 'iOS Coder', mcps: ['File System'], skills: ['Code Execution'] }, position: { x: 520, y: 100 } },
      { id: '3', type: 'agentNode', data: { agent: 'Android Coder', mcps: ['File System'], skills: ['Code Execution'] }, position: { x: 520, y: 300 } },
      { id: '4', type: 'agentNode', data: { agent: 'QA Tester', mcps: ['Playwright'], skills: [] }, position: { x: 760, y: 200 } },
      { id: 'out', type: 'outputNode', position: { x: 1000, y: 200 }, data: {} }
    ],
    edges: [
      { id: 'e1', source: 'in', target: '1' },
      { id: 'e2', source: '1', target: '2' },
      { id: 'e3', source: '1', target: '3' },
      { id: 'e4', source: '2', target: '4' },
      { id: 'e5', source: '3', target: '4' },
      { id: 'e6', source: '4', target: 'out' }
    ]
  },
  'preset_game': {
    nodes: [
      { id: 'in', type: 'inputNode', position: { x: 40, y: 200 }, data: {} },
      { id: '1', type: 'agentNode', data: { agent: 'Game Designer', mcps: [], skills: [] }, position: { x: 280, y: 200 } },
      { id: '2', type: 'agentNode', data: { agent: 'Gameplay Programmer', mcps: ['File System'], skills: ['Code Execution'] }, position: { x: 520, y: 200 } },
      { id: '3', type: 'agentNode', data: { agent: 'Engine Specialist', mcps: ['File System'], skills: ['Code Execution'] }, position: { x: 760, y: 200 } },
      { id: 'out', type: 'outputNode', position: { x: 1000, y: 200 }, data: {} }
    ],
    edges: [
      { id: 'e1', source: 'in', target: '1' },
      { id: 'e2', source: '1', target: '2' },
      { id: 'e3', source: '2', target: '3' },
      { id: 'e4', source: '3', target: 'out' }
    ]
  }
};
