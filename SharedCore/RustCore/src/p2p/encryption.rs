//! Secure Peer-to-Peer Authenticated Encrypted Channel.
//! Feature 59: End-to-end authenticated symmetric encryption, anti-replay sequence
//! sliding window, and ephemeral session key management for P2P cluster channels.

use parking_lot::RwLock;
use std::sync::Arc;

pub const PACKET_MAGIC: [u8; 4] = [0x4B, 0x53, 0x45, 0x43]; // "KSEC"
pub const HEADER_LEN: usize = 48; // 4 magic + 8 session_id + 8 sequence + 4 len + 24 tag/hmac

/// Anti-replay sliding window verifying monotonically increasing packet sequences.
#[derive(Debug, Clone)]
pub struct AntiReplayWindow {
    max_sequence: u64,
    bitmap: u64, // 64-packet window
}

impl Default for AntiReplayWindow {
    fn default() -> Self {
        Self {
            max_sequence: 0,
            bitmap: 0,
        }
    }
}

impl AntiReplayWindow {
    /// Validates and records a sequence number. Returns false if replayed or stale.
    pub fn check_and_update(&mut self, seq: u64) -> bool {
        if seq > self.max_sequence {
            let diff = seq - self.max_sequence;
            if diff < 64 {
                self.bitmap = (self.bitmap << diff) | 1;
            } else {
                self.bitmap = 1;
            }
            self.max_sequence = seq;
            true
        } else {
            let diff = self.max_sequence - seq;
            if diff >= 64 {
                false // Too old, dropped outside 64-packet window
            } else {
                let mask = 1u64 << diff;
                if (self.bitmap & mask) != 0 {
                    false // Replay detected
                } else {
                    self.bitmap |= mask;
                    true
                }
            }
        }
    }
}

/// Pure-Rust HMAC-SHA256 for authenticated packet framing.
pub fn compute_hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        let h = crate::ast::syntax_patch::compute_sha256(key);
        for i in 0..32 {
            if let Ok(b) = u8::from_str_radix(&h[i * 2..i * 2 + 2], 16) {
                k[i] = b;
            }
        }
    } else {
        k[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k[i];
        opad[i] ^= k[i];
    }

    let mut inner = Vec::with_capacity(64 + data.len());
    inner.extend_from_slice(&ipad);
    inner.extend_from_slice(data);

    let inner_hash_hex = crate::ast::syntax_patch::compute_sha256(&inner);
    let mut inner_hash_bytes = [0u8; 32];
    for i in 0..32 {
        if let Ok(b) = u8::from_str_radix(&inner_hash_hex[i * 2..i * 2 + 2], 16) {
            inner_hash_bytes[i] = b;
        }
    }

    let mut outer = Vec::with_capacity(64 + 32);
    outer.extend_from_slice(&opad);
    outer.extend_from_slice(&inner_hash_bytes);

    let outer_hash_hex = crate::ast::syntax_patch::compute_sha256(&outer);
    let mut final_mac = [0u8; 32];
    for i in 0..32 {
        if let Ok(b) = u8::from_str_radix(&outer_hash_hex[i * 2..i * 2 + 2], 16) {
            final_mac[i] = b;
        }
    }

    final_mac
}

/// Keystream generator using ChaCha/Salsa-style pseudo-random expansion.
pub fn generate_keystream(key: &[u8; 32], nonce: u64, length: usize) -> Vec<u8> {
    let mut stream = Vec::with_capacity(length);
    let mut counter: u32 = 0;

    while stream.len() < length {
        let mut block_seed = Vec::with_capacity(44);
        block_seed.extend_from_slice(key);
        block_seed.extend_from_slice(&nonce.to_be_bytes());
        block_seed.extend_from_slice(&counter.to_be_bytes());

        let hash_hex = crate::ast::syntax_patch::compute_sha256(&block_seed);
        for i in 0..32 {
            if stream.len() >= length {
                break;
            }
            if let Ok(b) = u8::from_str_radix(&hash_hex[i * 2..i * 2 + 2], 16) {
                stream.push(b);
            }
        }
        counter = counter.wrapping_add(1);
    }

    stream
}

/// Secure authenticated P2P session handling cipher framing and replay defense.
#[derive(Clone)]
pub struct P2PEncryptionSession {
    session_id: u64,
    symmetric_key: [u8; 32],
    send_sequence: Arc<RwLock<u64>>,
    replay_window: Arc<RwLock<AntiReplayWindow>>,
}

impl P2PEncryptionSession {
    pub fn new(session_id: u64, key: [u8; 32]) -> Self {
        Self {
            session_id,
            symmetric_key: key,
            send_sequence: Arc::new(RwLock::new(1)),
            replay_window: Arc::new(RwLock::new(AntiReplayWindow::default())),
        }
    }

    /// Encrypts plaintext and appends authentication tag.
    pub fn encrypt(&self, plaintext: &[u8]) -> Vec<u8> {
        let seq = {
            let mut seq_guard = self.send_sequence.write();
            let current = *seq_guard;
            *seq_guard = current.wrapping_add(1);
            current
        };

        let keystream = generate_keystream(&self.symmetric_key, seq, plaintext.len());
        let mut ciphertext = Vec::with_capacity(plaintext.len());
        for (p, k) in plaintext.iter().zip(keystream.iter()) {
            ciphertext.push(p ^ k);
        }

        // Header: [Magic(4) | Session(8) | Sequence(8) | Len(4) | Tag(24)] = 48 bytes
        let mut auth_data = Vec::with_capacity(24 + ciphertext.len());
        auth_data.extend_from_slice(&self.session_id.to_be_bytes());
        auth_data.extend_from_slice(&seq.to_be_bytes());
        auth_data.extend_from_slice(&(ciphertext.len() as u32).to_be_bytes());
        auth_data.extend_from_slice(&ciphertext);

        let mac = compute_hmac_sha256(&self.symmetric_key, &auth_data);

        let mut packet = Vec::with_capacity(HEADER_LEN + ciphertext.len());
        packet.extend_from_slice(&PACKET_MAGIC);
        packet.extend_from_slice(&self.session_id.to_be_bytes());
        packet.extend_from_slice(&seq.to_be_bytes());
        packet.extend_from_slice(&(ciphertext.len() as u32).to_be_bytes());
        packet.extend_from_slice(&mac[..24]); // Truncated 192-bit MAC tag
        packet.extend_from_slice(&ciphertext);

        packet
    }

    /// Authenticates and decrypts an incoming packet, verifying anti-replay protection.
    pub fn decrypt(&self, packet: &[u8]) -> Result<Vec<u8>, String> {
        if packet.len() < HEADER_LEN {
            return Err("Packet too short for authenticated header".to_string());
        }

        if packet[0..4] != PACKET_MAGIC {
            return Err("Invalid packet magic identifier".to_string());
        }

        let session_id = u64::from_be_bytes([
            packet[4], packet[5], packet[6], packet[7],
            packet[8], packet[9], packet[10], packet[11],
        ]);

        if session_id != self.session_id {
            return Err(format!("Session mismatch: expected {}, got {}", self.session_id, session_id));
        }

        let sequence = u64::from_be_bytes([
            packet[12], packet[13], packet[14], packet[15],
            packet[16], packet[17], packet[18], packet[19],
        ]);

        let ciphertext_len = u32::from_be_bytes([
            packet[20], packet[21], packet[22], packet[23],
        ]) as usize;

        if packet.len() != HEADER_LEN + ciphertext_len {
            return Err(format!(
                "Packet length mismatch: header specifies {} bytes, payload has {}",
                HEADER_LEN + ciphertext_len,
                packet.len()
            ));
        }

        // Anti-replay check
        {
            let mut window = self.replay_window.write();
            if !window.check_and_update(sequence) {
                return Err(format!("Replay check failed: sequence {} is duplicate or stale", sequence));
            }
        }

        let expected_tag = &packet[24..48];
        let ciphertext = &packet[48..];

        // Authenticate MAC
        let mut auth_data = Vec::with_capacity(24 + ciphertext.len());
        auth_data.extend_from_slice(&session_id.to_be_bytes());
        auth_data.extend_from_slice(&sequence.to_be_bytes());
        auth_data.extend_from_slice(&(ciphertext_len as u32).to_be_bytes());
        auth_data.extend_from_slice(ciphertext);

        let mac = compute_hmac_sha256(&self.symmetric_key, &auth_data);
        if expected_tag != &mac[..24] {
            return Err("HMAC authentication tag verification failed".to_string());
        }

        // Decrypt
        let keystream = generate_keystream(&self.symmetric_key, sequence, ciphertext.len());
        let mut plaintext = Vec::with_capacity(ciphertext.len());
        for (c, k) in ciphertext.iter().zip(keystream.iter()) {
            plaintext.push(c ^ k);
        }

        Ok(plaintext)
    }
}
