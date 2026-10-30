<script lang="ts">
  interface Props {
    name: string;
    size?: number;
    color?: string;
    className?: string;
  }

  let {
    name,
    size = 24,
    color = 'currentColor',
    className = ''
  }: Props = $props();

  const paths: Record<string, string> = {
    'message-square': `
      <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5"/>
      <path d="M9 9h6 M9 13h4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
      <circle cx="19" cy="5" r="1" fill="currentColor"/>
    `,
    'settings': `
      <path d="M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6z" fill="currentColor" fill-opacity="0.2" stroke="currentColor" stroke-width="1.5" />
      <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z" stroke="currentColor" stroke-width="1.5" />
      <circle cx="12" cy="12" r="1.5" fill="currentColor" />
    `,
    'terminal': `
      <rect x="2" y="4" width="20" height="16" rx="2" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5"/>
      <path d="M6 8l4 4-4 4 M12 16h6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="4" cy="6" r="1" fill="currentColor" opacity="0.5"/>
      <circle cx="7" cy="6" r="1" fill="currentColor" opacity="0.5"/>
    `,
    'cpu': `
      <rect x="4" y="4" width="16" height="16" rx="2" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5"/>
      <rect x="9" y="9" width="6" height="6" fill="currentColor" fill-opacity="0.3" stroke="currentColor" stroke-width="1.5"/>
      <path d="M9 1v3 M15 1v3 M9 20v3 M15 20v3 M20 9h3 M20 14h3 M1 9h3 M1 14h3" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
      <circle cx="12" cy="12" r="1" fill="currentColor"/>
    `,
    'send': `
      <path d="M22 2l-7 20-4-9-9-4 20-7z" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
      <path d="M22 2L11 13" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
      <circle cx="11" cy="13" r="1.5" fill="currentColor"/>
    `,
    'user': `
      <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
      <circle cx="12" cy="7" r="4" fill="currentColor" fill-opacity="0.2" stroke="currentColor" stroke-width="1.5"/>
      <path d="M12 11v2" stroke="currentColor" stroke-width="1.5" stroke-dasharray="1 2"/>
    `,
    'bot': `
      <rect x="3" y="11" width="18" height="10" rx="2" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5"/>
      <path d="M12 8v3 M8 11v3 M16 11v3" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
      <circle cx="12" cy="5" r="3" fill="currentColor" fill-opacity="0.2" stroke="currentColor" stroke-width="1.5"/>
      <circle cx="9" cy="16" r="1.5" fill="currentColor"/>
      <circle cx="15" cy="16" r="1.5" fill="currentColor"/>
    `,
    'search': `
      <circle cx="11" cy="11" r="8" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5"/>
      <path d="M21 21l-4.35-4.35" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
      <circle cx="11" cy="11" r="3" stroke="currentColor" stroke-width="0.5" stroke-dasharray="2 2" fill="none"/>
    `,
    'shield': `
      <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
      <path d="M12 8v4 M9 10h6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
      <circle cx="12" cy="16" r="1" fill="currentColor"/>
    `,
    'bug': `
      <path d="M20.9 14.5a2.5 2.5 0 0 1-2.4 2.5h-1v2.5a2.5 2.5 0 0 1-2.5 2.5h-6a2.5 2.5 0 0 1-2.5-2.5v-2.5h-1a2.5 2.5 0 0 1-2.4-2.5 M20.9 9.5a2.5 2.5 0 0 0-2.4-2.5h-1v-2.5a2.5 2.5 0 0 0-2.5-2.5h-6a2.5 2.5 0 0 0-2.5 2.5v2.5h-1a2.5 2.5 0 0 0-2.4 2.5" stroke="currentColor" stroke-width="1.5" fill="currentColor" fill-opacity="0.1" stroke-linejoin="round"/>
      <path d="M8 14h8 M8 10h8 M12 2v20 M15 19l2 3 M9 19l-2 3 M15 5l2-3 M9 5L7 2" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
      <circle cx="12" cy="12" r="1.5" fill="currentColor"/>
    `,
    'zap': `
      <path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z" fill="currentColor" fill-opacity="0.2" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
      <path d="M10 12h4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
    `,
    'plugin': `
      <path d="M19 11v6a2 2 0 0 1-2 2h-6v-2a2 2 0 0 0-4 0v2H5a2 2 0 0 1-2-2v-6h2a2 2 0 0 0 0-4H3V5a2 2 0 0 1 2-2h6v2a2 2 0 0 0 4 0V3h6a2 2 0 0 1 2 2v6h-2a2 2 0 0 0 0 4h2z" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
      <circle cx="12" cy="12" r="2" fill="currentColor"/>
      <circle cx="5" cy="5" r="1" fill="currentColor"/>
      <circle cx="19" cy="19" r="1" fill="currentColor"/>
    `,
    'folder': `
      <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
      <path d="M8 12h8 M8 16h5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
      <circle cx="18" cy="12" r="1" fill="currentColor"/>
    `,
    'git': `
      <path d="M6 3v12 M18 9v6 M6 9a9 9 0 0 0 9 9" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="6" cy="18" r="2" fill="currentColor" stroke="currentColor" stroke-width="1" fill-opacity="0.5"/>
      <circle cx="18" cy="18" r="2" fill="currentColor" stroke="currentColor" stroke-width="1" fill-opacity="0.5"/>
      <circle cx="18" cy="6" r="2" fill="currentColor" stroke="currentColor" stroke-width="1" fill-opacity="0.5"/>
      <path d="M18 16l-2-2 2-2" stroke="currentColor" stroke-width="1" fill="none" stroke-linecap="round"/>
    `,
    'activity': `
      <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" />
      <circle cx="15" cy="21" r="1.5" fill="currentColor" />
      <circle cx="9" cy="3" r="1.5" fill="currentColor" />
      <path d="M22 12h-4" stroke="currentColor" stroke-width="1.5" opacity="0.3" stroke-linecap="round" />
      <path d="M6 12H2" stroke="currentColor" stroke-width="1.5" opacity="0.3" stroke-linecap="round" />
    `,
    'logic-builder': `
      <!-- Nodes -->
      <rect x="2" y="4" width="5" height="5" rx="1" fill="currentColor" fill-opacity="0.15" stroke="currentColor" stroke-width="1.5"/>
      <rect x="2" y="15" width="5" height="5" rx="1" fill="currentColor" fill-opacity="0.15" stroke="currentColor" stroke-width="1.5"/>
      <rect x="10" y="9" width="6" height="6" rx="1.5" fill="currentColor" fill-opacity="0.25" stroke="currentColor" stroke-width="1.5"/>
      <circle cx="21" cy="12" r="2" fill="currentColor" stroke="currentColor" stroke-width="1.5"/>
      
      <!-- Connections -->
      <path d="M7 6.5h1.5 M8.5 6.5v4 M8.5 10.5h1.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M7 17.5h1.5 M8.5 17.5v-4 M8.5 13.5h1.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M16 12h3" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
      
      <!-- Tech accents -->
      <circle cx="4.5" cy="6.5" r="0.5" fill="currentColor"/>
      <circle cx="4.5" cy="17.5" r="0.5" fill="currentColor"/>
      <circle cx="13" cy="12" r="0.5" fill="currentColor"/>
    `,
    'local-models': `
      <path d="M12 2v6 M12 16v6 M6 12H2 M22 12h-4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
      <rect x="7" y="7" width="10" height="10" rx="2" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5"/>
      <circle cx="12" cy="12" r="2" fill="currentColor"/>
      <path d="M7 7l-3-3 M17 7l3-3 M7 17l-3 3 M17 17l3 3" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
    `,
    'code': `
      <polyline points="16 18 22 12 16 6" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
      <polyline points="8 6 2 12 8 18" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
      <line x1="12" y1="3" x2="12" y2="21" stroke="currentColor" stroke-width="1" stroke-dasharray="2 3" opacity="0.4"/>
    `,
    'database': `
      <ellipse cx="12" cy="5" rx="9" ry="3" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5"/>
      <path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3" stroke="currentColor" stroke-width="1.5" fill="none"/>
      <path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5" stroke="currentColor" stroke-width="1.5" fill="none"/>
      <circle cx="12" cy="12" r="1" fill="currentColor" opacity="0.5"/>
    `,
    'server': `
      <rect x="2" y="2" width="20" height="8" rx="2" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5"/>
      <rect x="2" y="14" width="20" height="8" rx="2" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5"/>
      <circle cx="6" cy="6" r="1" fill="currentColor"/>
      <circle cx="6" cy="18" r="1" fill="currentColor"/>
      <path d="M10 6h8 M10 18h8" stroke="currentColor" stroke-width="1" stroke-linecap="round" opacity="0.4"/>
    `,
    'anchor': `
      <circle cx="12" cy="5" r="3" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5"/>
      <line x1="12" y1="22" x2="12" y2="8" stroke="currentColor" stroke-width="1.5"/>
      <path d="M5 12H2a10 10 0 0 0 20 0h-3" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
    `,
    'globe': `
      <circle cx="12" cy="12" r="10" fill="currentColor" fill-opacity="0.05" stroke="currentColor" stroke-width="1.5"/>
      <path d="M2 12h20 M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z" stroke="currentColor" stroke-width="1.5" fill="none"/>
    `,
    'key': `
      <path d="M21 2l-2 2m-7.61 7.61a5.5 5.5 0 1 1-7.778 7.778 5.5 5.5 0 0 1 7.777-7.777zm0 0L15.5 7.5m0 0l3 3L22 7l-3-3m-3.5 3.5L19 4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
    `,
    'git-merge': `
      <circle cx="18" cy="18" r="3" fill="currentColor" fill-opacity="0.2" stroke="currentColor" stroke-width="1.5"/>
      <circle cx="6" cy="6" r="3" fill="currentColor" fill-opacity="0.2" stroke="currentColor" stroke-width="1.5"/>
      <path d="M6 21V9a9 9 0 0 0 9 9" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
    `,
    'save': `
      <path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
      <polyline points="17 21 17 13 7 13 7 21" stroke="currentColor" stroke-width="1.5"/>
      <polyline points="7 3 7 8 15 8" stroke="currentColor" stroke-width="1.5"/>
    `,
    'users': `
      <path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5"/>
      <circle cx="9" cy="7" r="4" fill="currentColor" fill-opacity="0.15" stroke="currentColor" stroke-width="1.5"/>
      <path d="M23 21v-2a4 4 0 0 0-3-3.87 M16 3.13a4 4 0 0 1 0 7.75" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
    `,
    'alert-triangle': `
      <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
      <line x1="12" y1="9" x2="12" y2="13" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
      <circle cx="12" cy="17" r="1" fill="currentColor"/>
    `,
    'download': `
      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" fill="none"/>
      <polyline points="7 10 12 15 17 10" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
      <line x1="12" y1="15" x2="12" y2="3" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
    `,
    'check': `
      <polyline points="20 6 9 17 4 12" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
    `,
    'loader': `
      <line x1="12" y1="2" x2="12" y2="6" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
      <line x1="12" y1="18" x2="12" y2="22" stroke="currentColor" stroke-width="2" stroke-linecap="round" opacity="0.3"/>
      <line x1="4.93" y1="4.93" x2="7.76" y2="7.76" stroke="currentColor" stroke-width="2" stroke-linecap="round" opacity="0.8"/>
      <line x1="16.24" y1="16.24" x2="19.07" y2="19.07" stroke="currentColor" stroke-width="2" stroke-linecap="round" opacity="0.2"/>
      <line x1="2" y1="12" x2="6" y2="12" stroke="currentColor" stroke-width="2" stroke-linecap="round" opacity="0.6"/>
      <line x1="18" y1="12" x2="22" y2="12" stroke="currentColor" stroke-width="2" stroke-linecap="round" opacity="0.1"/>
      <line x1="4.93" y1="19.07" x2="7.76" y2="16.24" stroke="currentColor" stroke-width="2" stroke-linecap="round" opacity="0.4"/>
      <line x1="16.24" y1="7.76" x2="19.07" y2="4.93" stroke="currentColor" stroke-width="2" stroke-linecap="round" opacity="0.7"/>
    `,
    'x': `
      <line x1="18" y1="6" x2="6" y2="18" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
      <line x1="6" y1="6" x2="18" y2="18" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
    `,
    'file-text': `
      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
      <polyline points="14 2 14 8 20 8" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
      <line x1="16" y1="13" x2="8" y2="13" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
      <line x1="16" y1="17" x2="8" y2="17" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
      <polyline points="10 9 9 9 8 9" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
    `,
    'tool': `
      <path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
    `,
    'chevron-down': `
      <polyline points="6 9 12 15 18 9" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
    `,
    'cloud-off': `
      <path d="M22.61 16.95A5 5 0 0 0 18 10h-1.26a8 8 0 0 0-7.05-6M5 5a8 8 0 0 0 4 15h9a5 5 0 0 0 1.7-.3" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
      <line x1="1" y1="1" x2="23" y2="23" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
    `,
    'box': `
      <path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5"/>
      <polyline points="3.27 6.96 12 12.01 20.73 6.96" stroke="currentColor" stroke-width="1.5"/>
      <line x1="12" y1="22.08" x2="12" y2="12" stroke="currentColor" stroke-width="1.5"/>
    `,
    'help-circle': `
      <circle cx="12" cy="12" r="10" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5"/>
      <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
      <line x1="12" y1="17" x2="12.01" y2="17" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
    `,
    'layers': `
      <polygon points="12 2 2 7 12 12 22 7 12 2" fill="currentColor" fill-opacity="0.15" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
      <polyline points="2 17 12 22 22 17" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
      <polyline points="2 12 12 17 22 12" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
    `,
    'clock': `
      <circle cx="12" cy="12" r="10" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5"/>
      <polyline points="12 6 12 12 16 14" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
    `,
    'trash': `
      <polyline points="3 6 5 6 21 6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
      <line x1="10" y1="11" x2="10" y2="17" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
      <line x1="14" y1="11" x2="14" y2="17" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
    `,
    'target': `
      <circle cx="12" cy="12" r="10" fill="currentColor" fill-opacity="0.1" stroke="currentColor" stroke-width="1.5"/>
      <circle cx="12" cy="12" r="6" stroke="currentColor" stroke-width="1.5"/>
      <circle cx="12" cy="12" r="2" fill="currentColor"/>
    `
  };

  let filterStyle = $derived(
    color.startsWith('#') && (color.length === 7 || color.length === 4)
      ? `drop-shadow(0 0 6px ${color}88)`
      : ''
  );
</script>

<svg 
  xmlns="http://www.w3.org/2000/svg" 
  width={size} 
  height={size} 
  viewBox="0 0 24 24" 
  fill="none" 
  style="color: {color};{filterStyle ? ` filter: ${filterStyle};` : ''}"
  class={className}
  aria-hidden="true">
  {@html paths[name] || paths['help-circle'] || ''}
</svg>
