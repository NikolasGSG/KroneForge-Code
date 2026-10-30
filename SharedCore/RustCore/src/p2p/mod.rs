pub mod discovery;
pub mod multiplexer;
pub mod pipeline_parallel;
pub mod encryption;

use serde::{Deserialize, Serialize};

pub use discovery::{P2PDiscoveryService, NodeAdvertisement};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NodeRole {
    Coordinator,
    Worker,
    Standby,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeCapabilities {
    pub node_id: String,
    pub hostname: String,
    pub ip_address: String,
    pub port: u16,
    pub role: NodeRole,
    pub vram_available_bytes: u64,
    pub ram_available_bytes: u64,
    pub compute_power_score: f64,
    pub supported_quantizations: Vec<String>,
    pub last_heartbeat_timestamp: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerShardingAssignment {
    pub node_id: String,
    pub start_layer: usize,
    pub end_layer: usize,
    pub vram_allocated_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterTopology {
    pub cluster_id: String,
    pub coordinator_node_id: String,
    pub nodes: Vec<NodeCapabilities>,
    pub layer_assignments: Vec<LayerShardingAssignment>,
    pub total_cluster_vram_bytes: u64,
    pub total_cluster_ram_bytes: u64,
}

impl ClusterTopology {
    pub fn new(cluster_id: &str, coordinator_id: &str) -> Self {
        Self {
            cluster_id: cluster_id.to_string(),
            coordinator_node_id: coordinator_id.to_string(),
            nodes: Vec::new(),
            layer_assignments: Vec::new(),
            total_cluster_vram_bytes: 0,
            total_cluster_ram_bytes: 0,
        }
    }

    pub fn recalculate_totals(&mut self) {
        self.total_cluster_vram_bytes = self.nodes.iter().map(|n| n.vram_available_bytes).sum();
        self.total_cluster_ram_bytes = self.nodes.iter().map(|n| n.ram_available_bytes).sum();
    }
}
