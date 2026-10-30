use crate::merkle::indexer::WorkspaceMerkleIndexer;
use crate::merkle::tree::TreeDiff;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::broadcast;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WatcherEvent {
    TreeUpdated {
        root_hash: String,
        diff: TreeDiff,
    },
    Error {
        message: String,
    },
}

pub struct WatchHandle {
    is_running: Arc<AtomicBool>,
    event_tx: broadcast::Sender<WatcherEvent>,
}

impl WatchHandle {
    pub fn stop(&self) {
        self.is_running.store(false, Ordering::SeqCst);
    }

    pub fn subscribe(&self) -> broadcast::Receiver<WatcherEvent> {
        self.event_tx.subscribe()
    }

    pub fn is_active(&self) -> bool {
        self.is_running.load(Ordering::SeqCst)
    }
}

pub struct WorkspaceWatcher {
    indexer: WorkspaceMerkleIndexer,
    poll_interval: Duration,
    debounce_interval: Duration,
}

impl WorkspaceWatcher {
    pub fn new(indexer: WorkspaceMerkleIndexer, poll_interval_ms: u64, debounce_interval_ms: u64) -> Self {
        Self {
            indexer,
            poll_interval: Duration::from_millis(poll_interval_ms),
            debounce_interval: Duration::from_millis(debounce_interval_ms),
        }
    }

    pub fn start_polling(self: Arc<Self>, root_path: PathBuf) -> WatchHandle {
        let is_running = Arc::new(AtomicBool::new(true));
        let (event_tx, _) = broadcast::channel(128);

        let running_clone = is_running.clone();
        let tx_clone = event_tx.clone();

        tokio::spawn(async move {
            let mut pending_mutations: HashSet<String> = HashSet::new();

            while running_clone.load(Ordering::SeqCst) {
                tokio::time::sleep(self.poll_interval).await;

                if !running_clone.load(Ordering::SeqCst) {
                    break;
                }

                match self.indexer.full_index() {
                    Ok((new_tree, _stats)) => {
                        let previous_tree_opt = self.indexer.current_tree();
                        if let Some(prev) = previous_tree_opt {
                            if prev.root.hash != new_tree.root.hash {
                                let diff = prev.diff(&new_tree);
                                let _ = tx_clone.send(WatcherEvent::TreeUpdated {
                                    root_hash: new_tree.root.hash.clone(),
                                    diff,
                                });
                            }
                        }
                    }
                    Err(e) => {
                        let _ = tx_clone.send(WatcherEvent::Error { message: e });
                    }
                }
            }
        });

        WatchHandle {
            is_running,
            event_tx,
        }
    }
}
