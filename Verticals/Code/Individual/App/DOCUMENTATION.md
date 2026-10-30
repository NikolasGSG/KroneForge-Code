# KroneForge Enterprise Suite - Technical Documentation & Distribution Guide

Welcome to the comprehensive technical manual for **KroneForge Enterprise**, the cutting-edge offline AI development and logic suite. This document details the entire architectural stack, the core subsystems, the cryptographic licensing model, and step-by-step instructions for dual-platform distribution.

---

## 1. Architectural Overview

KroneForge is built on a high-performance, strictly local architecture designed for enterprise security and extreme speed. 

### Technology Stack
*   **Frontend**: Svelte (TypeScript, TailwindCSS)
*   **Backend Interface**: Tauri (Rust)
*   **AI Engine**: Python (gRPC, FastAPI)
*   **LSP Integration**: `tower-lsp` (Rust)

### The Three Pillars
1.  **The UI Layer (Svelte)**: Provides a hyper-responsive, GPU-accelerated interface. It handles state management (via Svelte Stores), local storage persistence for chat sessions, and dynamic rendering of node graphs.
2.  **The System Bridge (Tauri/Rust)**: Acts as the intermediary between the frontend and the host OS. It executes secure terminal commands, handles deep hardware introspection, and manages the cryptographic licensing logic.
3.  **The Core AI Engine (Python)**: An isolated local server (communicating via gRPC on port 50051) that loads and runs the heavy AI models, streams tokens back to the UI, and interfaces with the IDE's Language Server Protocol (LSP).

---

## 2. Core Subsystems & Views

### First Run & Dynamic Scaler (`FirstRunOverlay.svelte`)
Upon first launch, the suite intercepts the UI and runs a deep hardware scan via Rust (`scan_hardware`). It analyzes CPU, System RAM, and GPU VRAM to assign the optimal Krone models to the user's system without crashing their machine.
*   **Models**: Krone Rask (Fast), Krone Scudo (Security), Krone Processus (Logic), Krone Tanke (Deep Reasoning).

### The Logic Builder (`LogicBuilder.svelte`)
A fully interactive node-based graph editor. Users can drag and drop Input nodes, Agent nodes, and Output nodes to create autonomous workflows. The graph state is managed dynamically and can be saved to disk via Tauri IPC.

### Hardware Overdrive (`HardwareOverdrive.svelte`)
A real-time telemetry dashboard. It reads live metrics from the host OS (CPU load, memory pressure) using Rust's `sysinfo` crate and allows users to push hardware limits for faster inference.

### Krone Sandbox (`KroneSandbox.svelte`)
A strictly controlled terminal execution environment. It allows the AI to run build commands (like `cargo check` or `npm run build`) in a sandboxed, restricted local directory, preventing malicious execution on the host machine.

### Language Server Protocol (LSP)
KroneForge includes a custom LSP backend that hooks into the user's IDE. The Rust backend streams the live, *unsaved* document buffer directly to the Python engine in real-time, allowing the AI to provide contextual autocomplete before the user even presses save.


