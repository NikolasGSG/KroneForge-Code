import { writable } from 'svelte/store';
import type { 
  ModeState, 
  StreamingDiffFrame, 
  NextEditPrediction, 
  CustomModeConfig,
  ToastNotification,
  ConfirmDialogState,
  GpuTelemetryData,
  TriModelTelemetry
} from './types/workflow';

export const activeTab = writable<string>('chat');
export const isImportModalOpen = writable<boolean>(false);

export interface LogicGraphNode {
  id: string;
  type: string;
  position: { x: number; y: number };
  data: Record<string, any>;
}

export interface LogicGraphEdge {
  id: string;
  source: string;
  target: string;
}

export interface LogicGraphState {
  nodes: LogicGraphNode[];
  edges: LogicGraphEdge[];
  presetName: string;
}

export const activeLogicGraph = writable<LogicGraphState>({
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
  ],
  presetName: 'preset_general'
});

// Chat Persistence Store
export interface ChatMessage {
  id: string;
  sender: 'user' | 'agent';
  agentName?: string;
  content: string;
  timestamp: string;
  isStreaming?: boolean;
}

export interface ChatSession {
  id: string;
  name: string;
  messages: ChatMessage[];
  timestamp: number;
}

const STORAGE_KEY = 'krone_chat_sessions';
const CURRENT_SESSION_KEY = 'krone_current_session';
const FIRST_RUN_KEY = 'krone_first_run';

function loadSessions(): ChatSession[] {
  if (typeof window === 'undefined') return [];
  try {
    const data = localStorage.getItem(STORAGE_KEY);
    if (!data) return [];
    const parsed = JSON.parse(data);
    return Array.isArray(parsed) ? parsed : [];
  } catch (err) {
    console.error("Corrupted chat sessions in localStorage, resetting to empty:", err);
    return [];
  }
}

export const chatSessions = writable<ChatSession[]>(loadSessions());

export const currentSessionId = writable<string>(
  (typeof window !== 'undefined' ? localStorage.getItem(CURRENT_SESSION_KEY) : null) || ''
);

export const globalWorkspace = writable<string | null>(null);

export const kroneFirstRunCompleted = writable<boolean>(
  (typeof window !== 'undefined' ? localStorage.getItem(FIRST_RUN_KEY) === 'true' : false)
);

// Subscribe to changes to auto-save with safe quota handling
if (typeof window !== 'undefined') {
  chatSessions.subscribe(sessions => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions));
    } catch (err) {
      console.error("Failed to persist chat sessions to localStorage:", err);
    }
  });

  currentSessionId.subscribe(id => {
    try {
      localStorage.setItem(CURRENT_SESSION_KEY, id);
    } catch (err) {
      console.error("Failed to persist current session id:", err);
    }
  });

  kroneFirstRunCompleted.subscribe(val => {
    try {
      localStorage.setItem(FIRST_RUN_KEY, val ? 'true' : 'false');
    } catch (err) {
      console.error("Failed to persist first run status:", err);
    }
  });
}

// --- Workflow, Diff Streaming, and Next-Edit Stores ---
export const workflowMode = writable<ModeState>({
  current_mode: 'agent',
  is_read_only: false,
  requires_approval_for_writes: false,
  autonomous_tool_execution: true,
  active_slot: 'slot3_heavy',
  custom_mode_id: null,
});

export const customModeModalOpen = writable<boolean>(false);
export const customModesList = writable<CustomModeConfig[]>([]);

export const activeStreamingDiff = writable<StreamingDiffFrame | null>(null);
export const activeNextEdit = writable<NextEditPrediction | null>(null);
export const isVirtualStagingDrawerOpen = writable<boolean>(false);

// --- Reactive Toast Notification System (Replaces native browser alert) ---
export const toasts = writable<ToastNotification[]>([]);

export function showToast(
  message: string, 
  type: 'info' | 'success' | 'warning' | 'error' = 'info', 
  title?: string, 
  durationMs: number = 4000
): string {
  const id = `toast-${Date.now()}-${Math.random().toString(36).substring(2, 7)}`;
  toasts.update(list => [...list, { id, type, title, message, durationMs }]);
  
  if (durationMs > 0) {
    setTimeout(() => {
      dismissToast(id);
    }, durationMs);
  }
  return id;
}

export function dismissToast(id: string) {
  toasts.update(list => list.filter(t => t.id !== id));
}

// --- Reactive Non-blocking Confirmation Modal (Replaces native browser confirm) ---
export const confirmDialog = writable<ConfirmDialogState>({
  isOpen: false,
  title: '',
  message: '',
  confirmLabel: 'Confirm',
  cancelLabel: 'Cancel',
  isDestructive: false
});

export function requestConfirm(options: {
  title: string;
  message: string;
  confirmLabel?: string;
  cancelLabel?: string;
  isDestructive?: boolean;
}): Promise<boolean> {
  return new Promise((resolve) => {
    confirmDialog.set({
      isOpen: true,
      title: options.title,
      message: options.message,
      confirmLabel: options.confirmLabel || 'Confirm',
      cancelLabel: options.cancelLabel || 'Cancel',
      isDestructive: options.isDestructive || false,
      onConfirm: () => {
        confirmDialog.update(s => ({ ...s, isOpen: false }));
        resolve(true);
      },
      onCancel: () => {
        confirmDialog.update(s => ({ ...s, isOpen: false }));
        resolve(false);
      }
    });
  });
}

// --- Real-time GPU & Tri-Model Telemetry Store ---
export const gpuTelemetry = writable<GpuTelemetryData>({
  gpuUsagePercent: 0,
  gpuVramUsedGb: 0,
  gpuVramTotalGb: 16,
  gpuTemperatureC: 45,
  gpuHistory: Array(30).fill(0),
  vramHistory: Array(30).fill(0),
  driverVersion: 'NVML/ROCm Native',
  gpuName: 'Local Hardware Accelerator'
});

export const triModelTelemetry = writable<TriModelTelemetry>({
  slot1FimLatencyMs: 38.5,
  slot2TokensPerSec: 48.7,
  slot3TokensPerSec: 82.0,
  activeCommercialPolicy: 'Commercial Strict',
  quantizationCoherent: true,
  deepSeekOffPeakActive: true
});
