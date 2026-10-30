//! Low-Latency P2P Stream Multiplexer.
//! Feature 51: Multiplexes control RPC, telemetry heartbeats, and high-bandwidth tensor
//! chunk streams over unified TCP connections with zero-copy fragmentation and reassembly.

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

pub const MUX_MAGIC: [u8; 4] = [0x4B, 0x52, 0x4F, 0x50]; // "KROP"
pub const HEADER_SIZE: usize = 16;
pub const MAX_FRAME_SIZE: usize = 65536; // 64 KB per frame

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum StreamType {
    #[default]
    Control = 0,
    Heartbeat = 1,
    TensorData = 2,
    CollabSync = 3,
}

impl StreamType {
    pub fn from_u8(val: u8) -> Self {
        match val {
            0 => StreamType::Control,
            1 => StreamType::Heartbeat,
            2 => StreamType::TensorData,
            3 => StreamType::CollabSync,
            _ => StreamType::Control,
        }
    }
}

pub mod flags {
    pub const NONE: u16 = 0x0000;
    pub const START_OF_MESSAGE: u16 = 0x0001;
    pub const END_OF_MESSAGE: u16 = 0x0002;
    pub const COMPRESSED: u16 = 0x0004;
    pub const ENCRYPTED: u16 = 0x0008;
    pub const ACK_REQUEST: u16 = 0x0010;
}

/// 16-byte fixed-size packet header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuxFrameHeader {
    pub channel_id: u8,
    pub stream_type: StreamType,
    pub flags: u16,
    pub sequence: u32,
    pub payload_len: u32,
}

impl MuxFrameHeader {
    pub fn serialize(&self) -> [u8; HEADER_SIZE] {
        let mut buf = [0u8; HEADER_SIZE];
        buf[0..4].copy_from_slice(&MUX_MAGIC);
        buf[4] = self.channel_id;
        buf[5] = self.stream_type as u8;
        buf[6..8].copy_from_slice(&self.flags.to_be_bytes());
        buf[8..12].copy_from_slice(&self.sequence.to_be_bytes());
        buf[12..16].copy_from_slice(&self.payload_len.to_be_bytes());
        buf
    }

    pub fn deserialize(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < HEADER_SIZE {
            return Err("Buffer too small for MuxFrameHeader".to_string());
        }
        if buf[0..4] != MUX_MAGIC {
            return Err("Invalid MuxFrame magic identifier".to_string());
        }

        let channel_id = buf[4];
        let stream_type = StreamType::from_u8(buf[5]);
        let flags = u16::from_be_bytes([buf[6], buf[7]]);
        let sequence = u32::from_be_bytes([buf[8], buf[9], buf[10], buf[11]]);
        let payload_len = u32::from_be_bytes([buf[12], buf[13], buf[14], buf[15]]);

        Ok(Self {
            channel_id,
            stream_type,
            flags,
            sequence,
            payload_len,
        })
    }
}

/// A parsed multiplexed frame with its payload.
#[derive(Debug, Clone)]
pub struct MuxFrame {
    pub header: MuxFrameHeader,
    pub payload: Vec<u8>,
}

/// In-flight message buffer being reassembled from multiple chunk frames.
#[derive(Debug, Default)]
struct InFlightMessage {
    expected_sequence_start: u32,
    stream_type: StreamType,
    chunks: Vec<(u32, Vec<u8>)>, // (sequence, payload)
    total_received_bytes: usize,
    completed: bool,
}

/// Thread-safe Stream Multiplexer and Reassembly Manager.
#[derive(Clone)]
pub struct P2PStreamMultiplexer {
    next_sequence: Arc<RwLock<u32>>,
    in_flight: Arc<RwLock<HashMap<u8, InFlightMessage>>>, // channel_id -> message
}

impl Default for P2PStreamMultiplexer {
    fn default() -> Self {
        Self::new()
    }
}

impl P2PStreamMultiplexer {
    pub fn new() -> Self {
        Self {
            next_sequence: Arc::new(RwLock::new(1)),
            in_flight: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Fragments a contiguous byte buffer into multiplexed frames of at most MAX_FRAME_SIZE.
    pub fn fragment_message(
        &self,
        channel_id: u8,
        stream_type: StreamType,
        data: &[u8],
    ) -> Vec<Vec<u8>> {
        let mut frames = Vec::new();
        if data.is_empty() {
            let mut seq_lock = self.next_sequence.write();
            let seq = *seq_lock;
            *seq_lock = seq.wrapping_add(1);

            let header = MuxFrameHeader {
                channel_id,
                stream_type,
                flags: flags::START_OF_MESSAGE | flags::END_OF_MESSAGE,
                sequence: seq,
                payload_len: 0,
            };
            let mut frame_buf = Vec::with_capacity(HEADER_SIZE);
            frame_buf.extend_from_slice(&header.serialize());
            frames.push(frame_buf);
            return frames;
        }

        let chunks: Vec<&[u8]> = data.chunks(MAX_FRAME_SIZE).collect();
        let chunk_count = chunks.len();

        let mut seq_lock = self.next_sequence.write();

        for (idx, chunk) in chunks.into_iter().enumerate() {
            let seq = *seq_lock;
            *seq_lock = seq.wrapping_add(1);

            let mut flag_val = flags::NONE;
            if idx == 0 {
                flag_val |= flags::START_OF_MESSAGE;
            }
            if idx == chunk_count - 1 {
                flag_val |= flags::END_OF_MESSAGE;
            }

            let header = MuxFrameHeader {
                channel_id,
                stream_type,
                flags: flag_val,
                sequence: seq,
                payload_len: chunk.len() as u32,
            };

            let mut frame_bytes = Vec::with_capacity(HEADER_SIZE + chunk.len());
            frame_bytes.extend_from_slice(&header.serialize());
            frame_bytes.extend_from_slice(chunk);
            frames.push(frame_bytes);
        }

        frames
    }

    /// Ingests a frame and, if completed, returns the reassembled full message payload.
    pub fn ingest_frame(&self, frame: MuxFrame) -> Option<(u8, StreamType, Vec<u8>)> {
        let ch = frame.header.channel_id;
        let is_start = (frame.header.flags & flags::START_OF_MESSAGE) != 0;
        let is_end = (frame.header.flags & flags::END_OF_MESSAGE) != 0;

        let mut in_flight_map = self.in_flight.write();

        if is_start && is_end {
            // Single-frame message: return immediately
            return Some((ch, frame.header.stream_type, frame.payload));
        }

        if is_start {
            let mut msg = InFlightMessage {
                expected_sequence_start: frame.header.sequence,
                stream_type: frame.header.stream_type,
                chunks: Vec::new(),
                total_received_bytes: frame.payload.len(),
                completed: false,
            };
            msg.chunks.push((frame.header.sequence, frame.payload));
            in_flight_map.insert(ch, msg);
            return None;
        }

        if let Some(msg) = in_flight_map.get_mut(&ch) {
            msg.total_received_bytes += frame.payload.len();
            msg.chunks.push((frame.header.sequence, frame.payload));

            if is_end {
                msg.completed = true;
                // Sort chunks by sequence number
                msg.chunks.sort_by_key(|&(seq, _)| seq);

                let mut complete_payload = Vec::with_capacity(msg.total_received_bytes);
                for (_, chunk_data) in &msg.chunks {
                    complete_payload.extend_from_slice(chunk_data);
                }

                let stream_type = msg.stream_type;
                in_flight_map.remove(&ch);
                return Some((ch, stream_type, complete_payload));
            }
        }

        None
    }
}
