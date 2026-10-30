use serde::{Deserialize, Serialize};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::net::UdpSocket;

const MULTICAST_ADDR: Ipv4Addr = Ipv4Addr::new(239, 255, 42, 99);
const DISCOVERY_PORT: u16 = 42424;
const PACKET_MAGIC: u32 = 0x4B524E50; // "KRNP"

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeAdvertisement {
    pub magic: u32,
    pub node_id: String,
    pub hostname: String,
    pub port: u16,
    pub vram_available_mb: u64,
    pub ram_available_mb: u64,
    pub cpi_score: f64,
    pub timestamp_ns: u64,
}

impl NodeAdvertisement {
    pub fn new(
        node_id: &str,
        hostname: &str,
        port: u16,
        vram_available_mb: u64,
        ram_available_mb: u64,
        cpi_score: f64,
    ) -> Self {
        let timestamp_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);

        Self {
            magic: PACKET_MAGIC,
            node_id: node_id.to_string(),
            hostname: hostname.to_string(),
            port,
            vram_available_mb,
            ram_available_mb,
            cpi_score,
            timestamp_ns,
        }
    }
}

/// Zero-configuration P2P Discovery Service over UDP multicast for KroneForge cluster peering (Feature 24 & 25).
pub struct P2PDiscoveryService {
    is_running: Arc<AtomicBool>,
}

impl P2PDiscoveryService {
    pub fn new() -> Self {
        Self {
            is_running: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Broadcasts node telemetry advertisement to local subnet.
    pub async fn broadcast(ad: &NodeAdvertisement) -> Result<(), String> {
        let socket = UdpSocket::bind("0.0.0.0:0")
            .await
            .map_err(|e| format!("Failed to bind broadcast UDP socket: {}", e))?;

        socket
            .set_broadcast(true)
            .map_err(|e| format!("Failed to enable UDP broadcast: {}", e))?;

        let payload = serde_json::to_vec(ad)
            .map_err(|e| format!("Failed to serialize node advertisement: {}", e))?;

        let target_addr = SocketAddr::V4(SocketAddrV4::new(MULTICAST_ADDR, DISCOVERY_PORT));
        socket
            .send_to(&payload, target_addr)
            .await
            .map_err(|e| format!("Failed to broadcast advertisement packet: {}", e))?;

        Ok(())
    }

    /// Scans local network for peer compute advertisements for a fixed duration.
    pub async fn scan_network(timeout: Duration) -> Result<Vec<NodeAdvertisement>, String> {
        let bind_addr = SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, DISCOVERY_PORT);
        let socket = match UdpSocket::bind(bind_addr).await {
            Ok(s) => s,
            Err(_) => {
                // If standard discovery port is occupied, bind ephemeral port
                UdpSocket::bind("0.0.0.0:0")
                    .await
                    .map_err(|e| format!("Failed to bind discovery socket: {}", e))?
            }
        };

        let _ = socket.join_multicast_v4(MULTICAST_ADDR, Ipv4Addr::UNSPECIFIED);

        let mut discovered = Vec::new();
        let mut seen_nodes = std::collections::HashSet::new();
        let mut buf = [0u8; 4096];
        let deadline = tokio::time::Instant::now() + timeout;

        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }

            match tokio::time::timeout(remaining, socket.recv_from(&mut buf)).await {
                Ok(Ok((len, _peer))) => {
                    if let Ok(ad) = serde_json::from_slice::<NodeAdvertisement>(&buf[..len]) {
                        if ad.magic == PACKET_MAGIC && !seen_nodes.contains(&ad.node_id) {
                            seen_nodes.insert(ad.node_id.clone());
                            discovered.push(ad);
                        }
                    }
                }
                Ok(Err(_)) | Err(_) => break,
            }
        }

        Ok(discovered)
    }

    pub fn stop(&self) {
        self.is_running.store(false, Ordering::Release);
    }
}
