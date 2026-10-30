/**
 * Workflow, Diff Streaming, Next-Edit Navigation, Toast & Telemetry Type Definitions.
 */

export type WorkflowModeType = 'ask' | 'manual' | 'agent' | 'custom';

export type ToolPermission = 'allowed' | 'requires_approval' | 'blocked';

export interface CustomModeConfig {
  mode_id: string;
  name: string;
  description: string;
  system_prompt: string;
  model_slot: string;
  allowed_tools: string[];
  requires_approval_tools: string[];
}

export interface ModeState {
  current_mode: WorkflowModeType;
  is_read_only: boolean;
  requires_approval_for_writes: boolean;
  autonomous_tool_execution: boolean;
  active_slot: string;
  custom_mode_id?: string | null;
}

export interface DiffLine {
  type: 'addition' | 'deletion' | 'context';
  text: string;
  old_line_number?: number;
  new_line_number?: number;
}

export interface DiffHunk {
  hunk_index: number;
  header: string;
  old_start: number;
  old_lines: number;
  new_start: number;
  new_lines: number;
  lines: DiffLine[];
  accepted: boolean;
}

export interface StreamingDiffFrame {
  session_id: string;
  file_path: string;
  hunks: DiffHunk[];
  is_streaming: boolean;
  timestamp: number;
}

export interface TabToJumpResult {
  should_jump: boolean;
  target_file: string;
  target_line: number;
  line_distance: number;
  indicator_label: string;
}

export interface NextEditPrediction {
  suggested_text: string;
  format_used: string;
  location: string;
  rewrite_start_line: number;
  rewrite_end_line: number;
  tab_to_jump: TabToJumpResult;
  confidence: number;
  suppressed: boolean;
}

export interface ToastNotification {
  id: string;
  type: 'info' | 'success' | 'warning' | 'error';
  title?: string;
  message: string;
  durationMs?: number;
}

export interface ConfirmDialogState {
  isOpen: boolean;
  title: string;
  message: string;
  confirmLabel: string;
  cancelLabel: string;
  isDestructive?: boolean;
  onConfirm?: () => void;
  onCancel?: () => void;
}

export interface GpuTelemetryData {
  gpuUsagePercent: number;
  gpuVramUsedGb: number;
  gpuVramTotalGb: number;
  gpuTemperatureC?: number;
  gpuHistory: number[];
  vramHistory: number[];
  driverVersion?: string;
  gpuName?: string;
}

export interface TriModelTelemetry {
  slot1FimLatencyMs: number;
  slot2TokensPerSec: number;
  slot3TokensPerSec: number;
  activeCommercialPolicy: string;
  quantizationCoherent: boolean;
  deepSeekOffPeakActive: boolean;
}
