# KroneForge Code

KroneForge Code is a local-first, offline AI development suite. It combines a desktop IDE shell (Tauri + Svelte), a custom language server (Rust), a large local Python AI engine (FastAPI), and a set of Rust systems libraries for code intelligence, git workflows, security, and hardware-aware inference.

The project is an "individual" code vertical inside a larger suite design: `SharedCore` holds the reusable engine, LSP, UI kit, and Rust core, while `Verticals/Code/Individual/App` holds the desktop application that wires them together.

**Repository:** `https://github.com/kroneforge/kroneforge` · **License:** Proprietary (see root `Cargo.toml`) · **Branch snapshot:** single commit (`First commit, isolated KroneForge - Code Vertical`).

---

## 1. At a Glance

| Area | Path | Language | Size |
|---|---|---|---|
| AI Engine (API + 25 `krone` packages) | `SharedCore/AIEngine` | Python | ~61,000 lines, 335 files |
| Rust Core library (`krone_core`) | `SharedCore/RustCore` | Rust | ~22,600 lines, 98 files |
| Custom Language Server (`krone-lsp`) | `SharedCore/LSP` | Rust | ~3,400 lines, 16 files |
| Desktop shell (Tauri) | `Verticals/Code/Individual/App/frontend/src-tauri` | Rust | ~1,360 lines |
| Desktop UI (Svelte 5) | `Verticals/Code/Individual/App/frontend/src` | Svelte / TypeScript | ~6,800 lines, 25 locales |
| Shared UI kit | `SharedCore/UI` | Svelte | ~1,240 lines (partial) |
| MicroVM + gRPC scaffolding | `Verticals/Code/Individual/App/core` | Python / shell / proto | ~685 lines |

- **Test coverage in tree:** 17 Python test files (78 test functions: 44 in `tests/`, 34 in `krone/models/test_batch_*_models.py`) and 95 Rust `#[test]` functions.
- **MCP tool surface:** 63 tools across 10 domain packs.
- **Configuration:** environment variables with `KRONEFORGE_*` names (see section 9).
- **Runtime state:** stored locally under `.krone/` (SQLite, encrypted vault, models, staging, trash).

---

## 2. Repository Map

```
KroneForge-Code/
├── Cargo.toml                     # Rust workspace: RustCore, LSP, src-tauri
├── package.json                   # npm workspaces: SharedCore/UI + app frontend
├── tsconfig.base.json
├── README.md                      # this file
├── SharedCore/
│   ├── AIEngine/                  # Python FastAPI engine (port 8000 by default)
│   │   ├── main.py                # FastAPI app, router mounting, daemon lifecycle
│   │   ├── server.py              # Dynamic-port bootstrap + IPC lockfile
│   │   ├── config.py              # Pydantic settings, paths, auth, master key
│   │   ├── routers/               # 14 HTTP routers
│   │   ├── llm/                   # Tri-model router, license guard, grammar decoder
│   │   ├── krone/                 # 25 domain packages (the engine core)
│   │   ├── middleware/            # RFC 7807 error handling
│   │   ├── prompts/               # personas.json (UTF-16 encoded)
│   │   ├── models.json            # model catalog (UTF-16 encoded)
│   │   ├── tests/                 # pytest suite
│   │   ├── data/, chroma_db/      # local DB/CAG artifacts
│   │   └── requirements.txt
│   ├── RustCore/                  # `krone_core` library (21 modules)
│   ├── LSP/                       # `krone-lsp` language server (tower-lsp)
│   └── UI/                        # shared Svelte components (partial extraction)
├── Verticals/Code/Individual/App/
│   ├── DOCUMENTATION.md           # product-level architecture notes
│   ├── core/
│   │   ├── microvms/              # Firecracker hypervisor, rootfs scripts, runner bridge
│   │   └── proto/krone.proto       # gRPC contract (AI inference, logic graph, telemetry)
│   └── frontend/
│       ├── src/                   # Svelte 5 app (views, stores, Monaco, locales)
│       └── src-tauri/             # Tauri v2 host: commands, telemetry, engine bootstrap
├── .krone/                        # local runtime data
├── scratch/                       # developer patch scripts (not runtime code)
├── master_inventory_batches.json  # planning artifact (file batches)
└── scratch_all_files.txt          # planning artifact (file list)
```

---

## 3. How the System Fits Together

```
┌─────────────────────────────────────────────────────────────────────┐
│  Svelte 5 UI (Tauri WebView)                                        │
│  Chat · Logic Builder · Virtual Staging · MCP Explorer · Settings   │
└───────────────┬───────────────────────────────┬─────────────────────┘
                │ Tauri IPC (invoke/emit)        │ HTTP fetch (local)
                ▼                               ▼
┌──────────────────────────────┐   ┌─────────────────────────────────┐
│ Tauri / Rust host            │   │ Python AI Engine (FastAPI)      │
│  · 47 commands              │──▶│  · 14 routers                   │
│  · engine::ensure_running()  │   │  · Council, RAG, MCP, Security  │
│  · merkle watcher            │   │  · SQLite / Chroma / local LLM  │
│  · virtual staging           │   └───────────────┬─────────────────┘
│  · telemetry thread          │                   │ HTTP
└───────────────┬──────────────┘                   ▼
                │ uses                  ┌─────────────────────────────┐
                ▼                       │ Local runtimes              │
┌──────────────────────────────┐        │  llama.cpp · Ollama · vLLM  │
│ krone_core + krone-lsp       │        │  optional cloud endpoint    │
│  AST · eCPG · Merkle · Git   │        └─────────────────────────────┘
│  Security · IPC · Compute    │
└──────────────────────────────┘
```

**Startup and discovery**
1. Tauri starts and calls `krone_core::engine::ensure_running()`.
2. The function checks the IPC lockfile, probes `/api/health`, and if needed spawns `SharedCore/AIEngine/main.py` or `server.py`.
3. The engine writes a JSON lockfile (`.krone_ipc.lock`) with port, PID, token, host, and version. `server.py` can also bind a dynamic port and write the port to a temp lockfile under `krone_ipc/`.
4. The Tauri host resolves the engine URL from the lockfile, falling back to `http://127.0.0.1:8000`.
5. The FastAPI lifespan starts `CodeSohAegisDaemon` (workspace watcher, ShadowGraph updates) and removes the lockfile and `.krone/trash` on shutdown.
6. The Rust LSP (standalone stdio server) resolves the same lockfile to call `/api/ide/autocomplete`.

**Auth and secrets**
- `config.py` generates a random local API token at `.krone/.api_token` and a master key at `.krone/master.key` (mode `0600`) when env values are absent.
- `verify_auth` / `get_current_user` accept `Authorization: Bearer …`, `X-API-Key`, or a local IPC token and use constant-time comparison. `REQUIRE_AUTH` is `true` by default.
- The vault encrypts secrets with Fernet, keyed from the OS keyring when available or PBKDF2-HMAC-SHA256 (600,000 rounds) with a per-machine salt.

---

## 4. Components in Detail

### 4.1 Desktop UI — `Verticals/Code/Individual/App/frontend`

Svelte 5 (runes) + TypeScript + Tailwind + Vite + Tauri v2.

- **Shell:** resizable three-pane layout (`LeftSidebar`, main view, `RightSidebar`), top bar with workflow mode switcher and universal search (`⌘/Ctrl+P`), first-run overlay, toast manager, and custom confirmation dialog.
- **Views and screens (16 files in `components/views/` plus `ChatView`):**
  - `ChatView` — streaming council chat with markdown + syntax highlighting (`marked`, `DOMPurify`, `highlight.js`), session persistence in `localStorage`, preset logic-graph selection, council debate log, progress bar, cancel button.
  - `LogicBuilder` — node graph editor (`@xyflow/svelte`) with Input / Agent / Output nodes and save-to-disk workflow.
  - `FileGraph` — workspace file tree with launch hook.
  - `HardwareOverdrive` — telemetry dashboard and overdrive activation.
  - `TriModelDashboard` — hardware tiers, slot bindings, off-peak policy, license state.
  - `McpRegistryExplorer` — browse and execute MCP tools.
  - `VirtualStagingDrawer` — review hunks, run Bugbot, commit/rollback shadow work.
  - `GitTimeTravel`, `SelfHealingCI`, `ZeroDaySandbox`, `ArchitectureCanvas`, `KroneSandbox`, `GlobalSettings`, `Marketplace`, `ImportModelModal`, `FirstRunOverlay`, `HelpView`.
- **Editors:** `MonacoEditor`, `NextEditGhostText`, `StreamingDiffOverlay`, terminal pane (`xterm`).
- **Workflow:** `ModeSwitcherBar` + `CustomModeStudioModal` for Ask / Manual / Agent / Custom modes.
- **State:** Svelte stores in `src/lib/store.ts` for tabs, chat sessions, logic graph, workflow mode, diff frames, next-edit state, toasts, telemetry, and tri-model telemetry.
- **i18n:** 25 locale files (`src/locales/*.json`) with English fallback and variable interpolation.
- **Presets:** 12 reusable agent-graph presets (general, fast, deep, security, UI/UX, data science, DevOps, performance, legacy, documentation, mobile, game).

### 4.2 Tauri Host — `frontend/src-tauri`

The Rust host exposes 47 commands across five source files:

- **`lib.rs` (22 commands):** chat/council dispatch (`execute_swarm_task`, `execute_logic_graph`), completion proxy, terminal execution with chaining and destructive-command guards, workspace auth check, marketplace manifest, model listing/download with SHA-256 verification, import, settings read/write, workflow save, directory listing, hardware scan/overdrive, CI test scan (`cargo test` → AI diagnosis), semantic git bisect.
- **`merkle_commands.rs`:** workspace Merkle indexing, diffs, incremental updates, background watcher emitting `merkle-tree-changed`.
- **`git_commands.rs`:** native git status/diff/branches, virtual staging (stage file content, toggle hunks, apply, rollback), shadow branch commit and diff.
- **`ast_commands.rs`:** AST chunking, speculative edit planning, eCPG build/query, streaming diff sessions.
- **`prediction_commands.rs`:** Tab-to-Jump calculation and kept-rate computation.
- **Model catalog (`src-tauri/models.json`):** the bundled catalog lists four Krone models — Rask (fast coder), Scudo (security critic), Processus (logic/router), and Tanke (architect) — with Hugging Face GGUF URLs; downloads stream progress events and verify a SHA-256 hash when present.
- **Background telemetry thread:** samples CPU, memory, and network each second with `sysinfo` and emits `telemetry-update` to the UI.
- **CSP:** restrictively configured in `tauri.conf.json` (local scripts, inline styles, local HTTP/WS connections).

### 4.3 Rust Core — `SharedCore/RustCore` (`krone_core`)

21 modules with algorithmic implementations and unit tests:

| Module | Purpose |
|---|---|
| `ast` | AST indexer, syntax-aware patch applicator with rollback journal, streaming diff frames (16 ms / 60 FPS target), speculative chunk planning, Tab-to-Jump calculator |
| `git` | Native git plumbing, unified hunk parser and Myers diff, hunk-level virtual staging area, shadow branch manager |
| `merkle` | Workspace Merkle tree, indexer with file-size limits, watcher |
| `dap` | Debug Adapter Protocol async reactor and state inspector |
| `ipc` | Shared-memory ring buffer, UDS / named-pipe multiplexer, Arrow vision streamer, zero-copy screen capture |
| `storage` | Write-ahead log, LRU page cache, direct storage buffers, tensor mmap, Merkle-chained audit ledger |
| `sandbox` | Hyper-V / Windows sandbox, seccomp-BPF syscall rules, WASM runtime with fuel metering |
| `security` | Asymmetric-only OIDC guard, hash-chained audit DB, OpenMLS + BeeKEM CRDT, PCIe DMA bounce encryption, TEE attestation verifier |
| `compute` | SIMD kernels and reference engines: quantized GEMM (INT8/INT4), BF16 conversion, LayerNorm/RMSNorm, RoPE/YaRN, SwiGLU/GeGLU, FlashAttention-2/3, FP8 incoherent FWHT rotation, NVFP4 tensor core format, Mamba-2 SSD, associative scan, CUDA stream pool, TMA scheduler, S-LoRA pool, Punica BGMV |
| `bitnet` | BitNet b1.58 ternary kernels (I2_S SIMD, TL1/TL2 LUT, GPU PTX generator) and ReTern fault tolerance |
| `blt` | Byte Latent Transformer entropy patcher, n-gram hash embedder, cross-attention bridge |
| `eagle` | EAGLE-2 dynamic draft tree and tree attention mask |
| `mcts` | Process-reward MCTS (RPM-MCTS) search engine |
| `mooncake` | Disaggregated KV-cache transfer engine, HBM/DRAM/NVMe tiered store, heterogeneous layout bridge, expert-parallel router |
| `p2p` | Peer discovery, authenticated encrypted channel with anti-replay window, stream multiplexer, pipeline-parallel runtime, topology roles |
| `lakehouse` | In-process LanceDB multimodal columnar/vector store, DuckDB-style Arrow SQL bridge, copy-on-write workspace time travel |
| `mcp` | MCP protocol schema (JSON-RPC) and multi-transport host controller with consent policies |
| `profiling` | Aya eBPF 99 Hz sampler model and Parca pprof columnar store |
| `sheets` | Dimensional unit type inference for spreadsheets and Monte Carlo cell engine |
| `voice` | Full-duplex acoustic echo/barge-in DSP, Mimi codec, Moshi duplex transformer |
| `hardware` | CPU feature probe (AVX2/AVX-512/NEON/AMX), GPU detection (NVIDIA/AMD/Apple/Intel), NUMA topology, Hopper/Blackwell probe, system scan and overdrive |

### 4.4 Language Server — `SharedCore/LSP` (`krone-lsp`)

A `tower-lsp` stdio server with capabilities for completion, code actions, and semantic tokens.

- **Completion:** forwards the live, unsaved document buffer and cursor position to the Python engine (`/api/ide/autocomplete`), then maps results to LSP `CompletionItem`s.
- **AST chunker:** structural chunking with language detection.
- **Incremental eCPG:** builds a per-document Extended Code Property Graph (CST + CFG + PDG + call graph) and runs BFS taint analysis from taint sources (e.g. `stdin`, `request.body`) to sinks (e.g. `Command::new`, `eval`).
- **Call graph traversal:** incoming callers, outgoing callees, and type signatures up to a configurable radius.
- **Formal verification module:** provides generators for Pearlite/Creusot and Verus contracts, loop-invariant assertions, and SMT counterexample diagnostics with repro-test actions. These generators are unit-tested but are not yet wired into the live `code_action` handler; that handler currently emits command-based quick fixes (for example `krone.architect.self_heal`, `krone.reasoning.got_refactor`, and test synthesis).
- **Structural 3-way merge:** entity-level merge engine.
- **Diagnostics, semantic tokens, code actions:** self-contained engines.

### 4.5 AI Engine — `SharedCore/AIEngine`

FastAPI app (`main.py`) with RFC 7807 error handling, CORS allow-list, and 14 routers:

| Router | Endpoints (summary) |
|---|---|
| `/api/health`, `/api/capabilities` | health, capability discovery |
| `/api/hardware` | scan, telemetry, overdrive |
| `/api/vault` | has/get/set/delete secrets (vertical-scoped, audited) |
| `/api/plugins` | marketplace URL, installed list, verified zip install (SHA-256, Zip-Slip check, 50 MB cap), uninstall |
| `/api/memory` | conversation Time Machine fork/compare, document ingest, omni search |
| `/api/reasoning` | synergy, architect task, research task, task polling, execute_task |
| `/api/users` | preferences, persona (IDOR-protected) |
| `/api/ide` | autocomplete, inline edit, terminal fix, LSP lookup, git commit/review, sandbox prediction, shadow-graph heatmap, CI heal, voice intent, swarm debate, copilot |
| `/api/rag` | index chunks, tri-modal search, status |
| `/api/prompt` | token estimate, Priompt compile |
| `/api/llm` | hardware/slot status, generate, license catalog, off-peak schedule/jobs/stats |
| `/api/ide` (prediction router) | record edit, predict next edit, kept-rate |
| `/api/bugbot`, `/api/rules`, `/api/sandbox` | diff review, fix payload, rule listing/evaluation, staged-change verification |
| `/api/mcp` | tools, packs, execute, OpenAI schemas |
| `/api/modes`, `/api/swarm`, `/api/session_rl` | workflow modes, custom mode registration, DAG decomposition, session feedback/parameters |

Domain plugin routers placed at `krone/plugins/<name>/router.py` are loaded automatically at startup (currently `office_vertical`).

#### The `krone` packages

The `krone/` directory has 25 packages plus the root `daemon.py` module.

| Package | Highlights |
|---|---|
| `orchestrator` | `DeliberationCouncil` (Tree of Thoughts → code generation → sandbox → critic → Reflexion → compliance → learning capture); `SwarmDispatcher` (LSP dependency DAG, Kahn topological batches, up to 100 parallel sub-agents); `ModeManager` (Ask/Manual/Agent/Custom with tool permissions); `ContextOrchestrator` (token-budgeted context layers); `ProjectArchitect`; `OffPeakScheduler`; `AstDiffPatcher`; `Scribe`; `CI/CD` self-healing; `pipeline.py` |
| `council` | Byzantine consensus engine (role weights, security veto), `ConsensusArbiter`, deliberation engine, ranked-choice IRV, liquid democracy with delegated proxies, Delphi method moderator, agent reputation, Shapley-value coalitions, Sybil resistance (PoW + stake + attestations), adversarial verifier, Firecracker sandbox, `SwarmFactory` |
| `reasoning` | Tree of Thoughts, Graph of Thought, MCTS planner, Reflexion, self-consistency, researcher, bugbot diff reviewer, rules engine, agentic verifier loop, speculative reasoning, rules-based engine, synergy |
| `rag` | Tri-modal retrieval (optional ONNX embedder with deterministic hash-projection fallback, local LanceDB-style vector store, BM25 lexical index, LSP call-graph augmentation, RRF fusion, KV-cached token-overlap reranker, token-budget packing), HyDE, query expansion, ColBERT late interaction, hierarchical router, omnimodal search, context compressor, reranker cache/calibration, episodic store, hash-prefix deduplicator |
| `memory` | Semantic graph memory (BFS subgraphs, shortest path, cycle detection), hierarchical memory tiers, conversation Time Machine (SQLite + LRU), session RL (adapts retrieval weights and temperature from feedback), radix KV cache, quantized KV, KV disk pager, SQLite-vec indexer, vector daemon, prompt-memory bridge, snapshots, history |
| `prompt_compiler` | Declarative Priompt-style prompt compiler with priority nodes, recency ramp, and binary-search token pruning; token estimator |
| `security` | Prompt injection guard (jailbreak, role spoofing, exfiltration, leakage), adversarial sanitizer, taint tracker (sources → sanitizers → sinks), vault, RBAC policy, license checker, canary tokens, key rotator, secret sanitizer, memory zeroization, egress firewall, sandbox monitor + escape detector, WASM sandbox, eBPF/Tetragon guard, confidential VM orchestrator, code signing, compliance, zero-knowledge verifier, crypto ledger, MCP sampling/elicitation |
| `specialists` | Autonomous debugger (hypothesis → DAP trace plan → repair), test synthesizer (AST signatures + edge values + pytest/Hypothesis generation), regression shield, merge architect, refactoring agent, root-cause agent, doc synthesizer, formal spec synthesizer, provenance verifier, visual rhetoric critic, GUI operator, data pipeline, sheets analyst, NL→IronCalc synthesizer, macro recorder, proactive workflow observer, etc. |
| `tools` | MCP registry + 10 domain packs (63 tools), AST-grep engine, filesystem, terminal sessions, sandbox, web sandbox, git time machine, git worktree, IDE watcher, semantic diff, patch validator, codebase summarizer, auto-doc, project visualizer, OpenAPI client generator, MCP client/orchestrator/subscriptions |
| `architect` | API contract verifier, circular dependency breaker, dead code eliminator, dependency/CVE auditor, dry-run compiler, migration plan generator, module decoupler, polyglot linter, project scaffolder, self-healer, vertical assembler |
| `models` | Local LLM wrapper (`llama-cpp-python`, hardware-tuned GPU layers/context, fallback mode), EAGLE-2 verifier, speculative drafting/verification/early exit, KV compression/sparse retrieval/context caching, chunked prefill, scheduler, EPD multimodal connector, LoRA manager + continuous LoRA, multi-tenant LoRA router, Mamba-2 hybrid block, BLT global model, quantized activation/hot-swap, PD disaggregation scheduler, Moshi dialogue coordinator, prosody synthesizer, rest-MCTS self-trainer, vision LLM, BitDistill trainer, DQT optimizer, SSD associative prefill, model registry/sharding |
| `architect`/`hardware` | Inspector (compute index), dashboard, gputil, model router, overdrive, NUMA allocator, ROCm allocator, Apple MPS allocator, PCIe bandwidth profiler, power governor + capping actuator, thermal monitor, VRAM defragmenter |
| `ide` | Autocomplete, inline edit, terminal error analysis, LSP bridge, git orchestrator, sandbox prediction, voice intent, next-edit prediction (Sweep, Zeta2, Codestral, Qwen FIM, GLM formats), Tab-to-Jump, kept-rate CLI |
| `core` | Cascade flow engine (sequential/parallel/fallback/speculative stages), backpressure controller, AIMD concurrency limiter, health monitor, pipeline watchdog, process supervisor, graceful shutdown, subsystem coordinator, tenant manager, token budget negotiator |
| `collab` | Session broker + WebSocket hub, dialectical debate protocol, debate bridge, CRDT/OT conflict resolver, session sync, gossip peer signaling |
| `swarm` | P2P network (aiohttp + circuit breaker), orchestrator, load balancer, failover supervisor, pipeline executor, async tensor transport, WebRTC telemetry |
| `telemetry` | Cost tracker, distributed tracing sampler, event stream, Jaeger/OpenTelemetry/Prometheus exporters, live anomaly detector, SLA tracker |
| `vision` | OmniParser v2 detector, OCR semantic merger, Florence-2 icon captioner, Set-of-Mark prompt generator, screen delta tracker, multimodal intent grounder, grounding action engine |
| `learning` | Preference feedback loop (DPO-style pairs), cognitive profile, persona manager |
| `middleware` | Engine interceptor with circuit breaker; RBAC manager |
| `plugins` | Marketplace installer, sandbox plugin, office vertical router |
| `users` | Preferences + AI twin persona engine |
| `daemon` (root module) | `CodeSohAegisDaemon` — event loop processing `did_change` / `cursor_move` / `intent_update`, maintaining ShadowGraph, predicting latent errors with "Ghost Debugger" |
| `shadow_graph` | SQLite dependency graph (WAL, unique edges, BFS impact zone, developer intents), indexer, semantic heatmap, visualizer |
| `scripts` | `lora_finetune.py` LoRA fine-tuning helper script |

#### Engine helpers (`llm/`)

- **Tri-Model Router:** three concurrent model slots — Slot 1 edge/FIM, Slot 2 daily driver, Slot 3 heavy/cloud fallback — bound according to the detected hardware tier, with runtime dispatch to Ollama, llama.cpp, vLLM, SGLang, or an OpenAI-compatible endpoint, plus a deterministic fallback when no runtime is reachable.
- **Hardware Profiler:** detects GPU VRAM via `nvidia-smi`/PowerShell, system RAM, CPU cores, Apple unified memory, and computes tier + per-slot VRAM slices.
- **License Guard:** catalog of model licenses (Apache-2.0, MIT, MNPL non-commercial, Llama, etc.); blocks non-commercial models in `commercial` workspaces and allows them in `research`/`open_source`.
- **Grammar Decoder:** JSON-schema → GBNF conversion, JSON output validation, loop-detection coherence guard.
- **Off-Peak Scheduler:** time-window based job scheduling (UTC peak windows + weekends) with priority and estimated-token fields.

### 4.6 Vertical App Core — `Verticals/Code/Individual/App/core`

- **MicroVM tooling:** Firecracker hypervisor controller (`controller/hypervisor.py`), API-socket orchestrator (`orchestrator.py`), VM config template, rootfs build/setup scripts, guest init script.
- **Isolated Runner Bridge (`microvms/runner_bridge.py`):** runs `cargo check`, `cargo test`, `tsc`, `ruff`, `pyright`, `go vet`, and `pytest --collect-only` as subprocesses and parses Rust (human + JSON), TypeScript, Python, and Go diagnostics into one `CompilerDiagnostic` schema.
- **gRPC contract (`proto/krone.proto`):** `AiInferenceService` (completion, agent task streaming, logic-graph execution) and `IdeTelemetryService`.

---

## 5. Innovative and Strong Ideas

These are the design choices that stand out:

1. **Sovereign, local-first architecture with hardware-aware model slots.**
   The engine profiles CPU, RAM, VRAM, and unified memory, then assigns three model slots (fast edge/FIM, interactive driver, heavy planner). It works with local runtimes and degrades to deterministic fallbacks instead of failing. Cloud fallback is explicit and slot-3 only.

2. **Commercial license compliance as a runtime guard.**
   Model selection is filtered by a license catalog before inference. Non-commercial licenses (e.g. MNPL) are blocked in commercial workspaces and allowed in research profiles. This is a rare, practical feature for enterprise codebases.

3. **Off-peak cost arbitrage scheduler.**
   The scheduler classifies UTC peak/off-peak windows and weekends, letting expensive batch work be deferred to cheaper periods while tracking estimated tokens and priority.

4. **A multi-agent council with real governance protocols.**
   Beyond a simple debate loop, the codebase includes Byzantine-style weighted consensus with a security veto, liquid democracy with transitive delegation and cycle handling, instant-runoff ranked-choice voting, Delphi blinded rounds, reputation scoring, Shapley-value coalition formation, and PoW/stake-based Sybil resistance for P2P swarms.

5. **Self-healing reasoning loop.**
   The `DeliberationCouncil` chains Tree of Thoughts planning → implementation → sandbox execution → critic review → Reflexion repair → compliance audit → training-data capture, with strict word-boundary approval parsing to avoid false positives.

6. **Dependency-aware swarm decomposition.**
   `SwarmDispatcher` turns an LSP symbol graph into a task DAG, uses Kahn's algorithm to form parallel batches (callees first), and skips dependents when an upstream unit fails — designed to scale up to 100 sub-agents without race conditions.

7. **Virtual staging branch with hunk-level control.**
   AI edits are staged in memory / a shadow git branch before touching disk. Users can toggle individual hunks, diff, commit to a shadow branch, or roll back. This gives a safe review layer for autonomous edits.

8. **Bugbot that links rules, diffs, and the call graph.**
   `BugbotReviewer` parses unified diffs, runs workspace rules, detects changed function signatures, and annotates downstream callers from the call graph as breaking changes. Findings map to one-click virtual-staging fix payloads.

9. **Incremental eCPG + taint analysis inside the language server.**
   The LSP builds a per-document code property graph with control-flow, data-dependence, and call edges, then computes taint paths from untrusted inputs to dangerous sinks. A companion verification module provides generators for formal contracts (Pearlite/Verus), loop invariants, and SMT counterexample diagnostics (not yet wired into the live code-action handler) — a clear foundation for proof-carrying editor actions.

10. **Next-edit prediction with Tab-to-Jump and kept-rate learning.**
    The prediction engine supports five prompt formats (Sweep, Zeta2, Codestral, Qwen FIM, GLM), suppresses output when native LSP completions are visible, emits "Tab to Jump" indicators for distant edits, and feeds acceptance/revert signals into a session RL loop that adjusts dense/BM25/LSP retrieval weights and temperature in-session.

11. **Tri-modal retrieval with call-graph augmentation and token-budget packing.**
    Dense vectors, BM25, and LSP neighbors are fused with Reciprocal Rank Fusion, reranked by a KV-cached token-overlap scorer, and packed into a strict token budget without cutting functions in half. A Priompt-style compiler with binary-search pruning controls all prompt layers.

12. **A broad, typed MCP tool surface.**
    Ten domain packs (63 tools) cover AST refactoring, git/VCS, LSP/compilers, databases/vectors, microVMs, testing/fuzzing, web/docs, frontend/UI, observability/security, and project architecture. Tools are schema-validated, read-only flagged, and exportable as OpenAI function definitions.

13. **Security in depth.**
    The repository includes prompt-injection detection with sanitization, taint tracking with mandatory per-sink sanitizers, process quota supervision (memory, timeout, output size), Zip-Slip/checksum checks on plugin install, an encrypted vault with OS keyring or PBKDF2, path-confinement checks in scaffolding, plugin installs, the vault, and agent file tools, a hash-chained audit ledger, Merkle workspace integrity checks, zero-knowledge membership/challenge verifiers, and a cryptographic sybil-resistance module.

14. **Conversation and repository time travel.**
    The conversation Time Machine stores branching chat states in SQLite with an LRU cache and can compare divergent branches. The Git Time Machine creates micro-snapshots via git plumbing (with a filesystem fallback) before AI edits, supports instant rollback, diffs, and branch bifurcation.

15. **Rust libraries for low-level and research-grade ideas.**
    The codebase models BitNet b1.58 ternary kernels, Byte Latent Transformer entropy patching, EAGLE-2 draft trees, Mooncake KV-cache disaggregation, NVFP4/FP8 FlashAttention-3, Mamba-2 SSD, zero-copy IPC, lakehouse time travel, dimensional spreadsheet types, and full-duplex voice DSP — each as a self-contained module with tests.

16. **Operational maturity features.**
    Circuit breakers, adaptive AIMD concurrency limiting, backpressure admission control, pipeline watchdogs, health probes, graceful shutdown orchestration, process supervision, multi-tenant quotas, and consistent telemetry exporters are all present in the core package.

17. **Clear product ergonomics.**
    Four workflow modes (Ask read-only, Manual approval, Agent autonomous, Custom Mode Studio with tool permissions) give users explicit control over AI autonomy. The UI adds first-run hardware scaling, model download with integrity checks, 25 languages, resizable panels, and non-blocking confirmation/toast patterns.

**Wired vs. library-only:** Not every module is called by a live route or UI flow yet. For example, `OffPeakScheduler.run_next_ready_job()` has no caller outside its module, the formal-verification LSP generators are not called by `main.rs`, and many `RustCore` modules and specialists are validated by unit tests but have no live endpoint. The live API surface is the 14 routers in section 4.5; the remaining code is a library layer covered by unit tests and designed to be wired in.

---

## 6. Testing

- **Python (17 files, 78 test functions):**
  - `SharedCore/AIEngine/tests/` (9 files, 44 tests) covers health/capabilities and mocked council flow, modes/swarm/session RL, hybrid RAG, tri-model router/license/grammar/off-peak, Priompt prompt compiler, bugbot/rules/runner bridge/agentic verifier, edit prediction, and MCP packs 1–10.
  - `SharedCore/AIEngine/krone/models/test_batch_25_models.py` … `test_batch_32_models.py` (8 files, 34 tests) cover the model-layer helpers.
  - `krone/specialists/test_synthesizer.py` is a production module, not a test file.
- **Rust:** 95 `#[test]` functions distributed across `RustCore`, `LSP`, and Tauri command modules.
- **How to run:**
  ```bash
  # Python (from SharedCore/AIEngine)
  python3 -m pip install -r requirements.txt
  python3 -m pytest -q

  # Rust (from repository root)
  cargo test --workspace
  ```

> **Status note:** in the inspected environment the Python dependencies and `node_modules` are not installed, and the default `python3` is 3.9 without `pytest`, so the test suites and builds were not executed as part of this documentation pass. Treat the test counts and commands as descriptions of the checked-in project, not as a record of a passing run.

---

## 7. Getting Started

### Prerequisites

- **Node.js** 20+ and npm 10+ (root `packageManager` pins `npm@10.8.2`)
- **Rust** 1.77.2+ (workspace `rust-version` for the app crate; Rust 1.101 was present in the inspected environment)
- **Python** 3.10+ recommended (FastAPI, Pydantic v2, cryptography, tree-sitter, chromadb, llama-cpp-python, etc. from `requirements.txt`)
- Optional local runtimes: `llama.cpp`/GGUF model file, Ollama, vLLM, or an OpenAI-compatible endpoint
- Optional: Firecracker (Linux/WSL2) and network-access credentials for model downloads

### Install and run

```bash
# 1. Frontend + shared UI workspaces
npm install
npm run check            # svelte-check + tsc for the app frontend
npm run dev              # Vite dev server on http://localhost:5173
npm run build            # builds workspaces that define a build script

# 2. Desktop shell (from the frontend workspace)
cd Verticals/Code/Individual/App/frontend
npx tauri dev            # launches Tauri and auto-starts the Python engine
npx tauri build          # bundles the desktop app (NSIS target configured)

# 3. AI engine (manual start; the Tauri host can also spawn it)
cd SharedCore/AIEngine
python3 -m pip install -r requirements.txt
python3 main.py          # http://127.0.0.1:8000  (docs at /api/docs)
# or: python3 server.py  # binds a dynamic port + writes IPC lockfile

# 4. Rust workspace checks
cargo build --workspace
cargo test --workspace
```

### Useful runtime locations

- `.krone/.api_token` — local API auth token (generated on demand)
- `.krone/master.key` — local master secret when no env key is set
- `.krone/vault/secrets.vault` — encrypted vertical secrets
- `.krone/data/shadow_graph.db`, `time_machine.sqlite` — SQLite state
- `.krone/models/` and `models/` — local model files
- `.krone_ipc.lock` (workspace root) and `<tmp>/krone_ipc/.krone_ipc.lock` — engine discovery
- `.kroneforge/rules/` — user-defined rules loaded by `KroneRulesEngine`
- `krone_settings.json`, `krone_workflows.json`, `marketplace_manifest.json` — Tauri-side settings files

---

## 8. Extending the System

- **Domain plugin router:** create `SharedCore/AIEngine/krone/plugins/<name>/router.py` exporting `router = APIRouter(...)`. It is mounted automatically at engine startup.
- **MCP tool:** add an `McpTool(...)` registration in a pack under `krone/tools/mcp/` and call `registry.register_tool(...)` from its `register_packN` function.
- **Workspace rule:** add a JSON rule file under `.kroneforge/rules/` with `id`, `name`, `description`, `severity`, `include_globs`, `exclude_globs`, `pattern_regex`, and `recommended_fix`.
- **Custom workflow mode:** `POST /api/modes/custom` or use the Custom Mode Studio modal to define a system prompt, model slot, allowed tools, and approval-required tools.
- **New model slot binding:** set `SLOT1_ENDPOINT`, `SLOT2_ENDPOINT`, or `DEEPSEEK_API_URL`, or call `TriModelRouter.update_slot()` in code. The `/api/llm` router exposes read, generate, license, and off-peak endpoints. License policy is enforced at bind and generation time.

---

## 9. Configuration Reference

| Variable | Default | Purpose |
|---|---|---|
| `KRONEFORGE_API_HOST` | `127.0.0.1` | Engine bind host |
| `KRONEFORGE_API_PORT` | `8000` | Engine port |
| `KRONEFORGE_ALLOWED_ORIGINS` | localhost/tauri origins | CORS allow-list |
| `KRONEFORGE_WORKSPACE_ROOT` | current directory | Workspace root and `.krone` state location |
| `KRONEFORGE_DEFAULT_VERTICAL` | `Verticals/Code/Individual/App` | Default vertical |
| `KRONEFORGE_VERTICALS_LIST` | comma-separated list | Verticals visible to the engine |
| `KRONEFORGE_MARKETPLACE_URL` | `https://marketplace.kroneforge.ai/plugins` | Plugin marketplace URL |
| `KRONEFORGE_DEV_FALLBACK_KEY` | unset | Master key override (otherwise `.krone/master.key`) |
| `KRONEFORGE_REQUIRE_AUTH` | `true` | Enable token authentication |
| `KRONEFORGE_API_AUTH_TOKEN` | unset | API token override (otherwise `.krone/.api_token`) |
| `KRONEFORGE_OVERDRIVE_PATH` | `~/.krone/overdrive` | Overdrive state directory |
| `KRONEFORGE_IDE_SIMULATION_DELAY` | `0.5` | IDE simulation delay |
| `KRONEFORGE_SANDBOX_TIMEOUT_SEC` | `5` | Sandbox execution timeout |
| `KRONEFORGE_CI_CD_REPO_URL` | `https://github.com/kroneforge/core` | CI/CD repository |
| `KRONEFORGE_AUTOCOMPLETE_CONFIDENCE` | `0.85` | Autocomplete threshold |
| `SLOT1_ENDPOINT`, `SLOT2_ENDPOINT`, `DEEPSEEK_API_URL`, `DEEPSEEK_API_KEY` | runtime defaults | Tri-model slot endpoints |
| `KRONE_MODEL_PATH`, `KRONE_IPC_LOCKFILE` | `.krone/models/qwen2.5-coder-1.5b.gguf`, `.krone_ipc.lock` | Local model path, lockfile name |

---

## 10. Current State and Known Gaps

This README describes the code as checked in. A few gaps are worth knowing before running or extending the project:

- **Dependency state:** `node_modules` and Python packages are not present in the inspected checkout. Build and test commands above are untested here.
- **Frontend/backend contract drift:**
  - Several Svelte views call `http://127.0.0.1:8765/...` (MCP explorer, tri-model dashboard, virtual staging, zero-day sandbox), while the engine defaults to port `8000`.
  - `TriModelDashboard` requests `/api/llm/hardware_profile` and `/api/llm/offpeak_status`, while the router exposes `/api/llm/hardware`, `/api/llm/offpeak/jobs`, and `/api/llm/offpeak/stats`.
  - Some UI components invoke Tauri commands that are not registered in `lib.rs`: `lsp_completion`, `lsp_did_change`, `git_commit_staged_ipc`, `git_rollback_shadow_branch_ipc`, and `purge_training_context`.
  - Routing assumes `8000` while `server.py` binds a dynamic port; the lockfile paths differ between `main.py` (workspace root) and `server.py`/LSP/Tauri (temp `krone_ipc/`).
- **Shared UI package is partial:** `SharedCore/UI/package.json` points its root export to `./src/index.js` (not present), and its `App.svelte` references sibling folders (`../lib/store`, `./views/...`) that are not in this repository. The app frontend imports only `krone-ui/components/Icon.svelte`.
- **Auth coverage:** several routers (`llm`, `workflow`, `rag`, `prompt`, `prediction`, `bugbot`, `mcp`, and parts of `hardware`/`plugins`) do not declare the auth dependency, even though `REQUIRE_AUTH` is enabled globally.
- **Unconfined Tauri file commands:** `save_log_file`, `import_manual_model`, and `list_directory_entries` in `src-tauri/src/lib.rs` accept arbitrary filesystem paths without workspace confinement.
- **Encoding:** `SharedCore/AIEngine/models.json` and `prompts/personas.json` are UTF-16 encoded; readers that open them as UTF-8 will see null bytes and fail standard `json.load`.
- **Reference vs. hardware implementations:** the advanced GPU/CPU kernels, Firecracker, eBPF, TEE, zero-knowledge, and lakehouse modules are deterministic in-process implementations or carefully guarded reference paths with fallbacks; they are not compiled CUDA/real-hardware drivers. Similarly, many agent specialists fall back to rule-based heuristics when a local LLM or sandbox is unavailable.
- **Working artifacts:** `master_inventory_batches.json`, `scratch_all_files.txt`, `scratch/`, and `.krone/` are planning or local-state files, not part of the runtime application.
- **Two architectures meet in the UI:** some views use the Tauri event model (`council-task-update`, `telemetry-update`) while others call REST directly. This is functional in stages but should be unified for a consistent production build.

---

## 11. Design Principles (from the Code)

- **Local first, network optional:** every subsystem has a local path; external calls are explicit or optional.
- **Fail safe, not fail closed on analysis:** missing LLM, sandbox, or dependency triggers bounded fallbacks with clear logs instead of crashes.
- **Confine paths and verify inputs:** project scaffolding, plugin archives, vault keys, and user IDs all use validation, confinement, or allow-lists.
- **Explainable decisions:** structured dataclasses/reports (audit reports, bugbot comments, consensus verdicts, telemetry frames) are used instead of opaque strings.
- **Separate analysis from mutation:** shadow graph, virtual staging, speculative chunks, and dry-run compilers let the system reason about changes before applying them.

---

*This README was produced by a full read of the repository structure, manifests, entry points, routers, core libraries, UI views, Tauri commands, LSP, and representative module implementations.*
