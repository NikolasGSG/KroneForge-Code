//! KroneForge v2.0 - Native Low-Level WASM Sandbox Host & Fuel Counter
//! Feature Reference: Feature 93 (Native Low-Level WASM Sandbox Host & Fuel Counter)
//!
//! Provides bare-metal WebAssembly module header parsing, section validation,
//! fuel-metered instruction bounds, and memory isolation.

use std::fmt;

pub const WASM_MAGIC: [u8; 4] = [0x00, 0x61, 0x73, 0x6D]; // \0asm
pub const WASM_VERSION_1: [u8; 4] = [0x01, 0x00, 0x00, 0x00];
pub const WASM_PAGE_SIZE: usize = 65536; // 64 KiB

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WasmRuntimeError {
    InvalidMagicHeader,
    UnsupportedVersion([u8; 4]),
    UnexpectedEof,
    CorruptedSection(u8),
    FuelExhausted,
    MemoryOutOfBounds { offset: usize, len: usize, max: usize },
    ExportNotFound(String),
}

impl fmt::Display for WasmRuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagicHeader => write!(f, "Invalid WASM magic header: expected \\0asm"),
            Self::UnsupportedVersion(v) => write!(f, "Unsupported WASM version: {:?}", v),
            Self::UnexpectedEof => write!(f, "Unexpected end of file while parsing WASM binary"),
            Self::CorruptedSection(id) => write!(f, "Corrupted WASM section ID {}", id),
            Self::FuelExhausted => write!(f, "WASM execution trapped: instruction fuel exhausted"),
            Self::MemoryOutOfBounds { offset, len, max } => {
                write!(f, "WASM memory access out of bounds: [{}..{}] > {}", offset, offset + len, max)
            }
            Self::ExportNotFound(name) => write!(f, "WASM exported symbol '{}' not found", name),
        }
    }
}

impl std::error::Error for WasmRuntimeError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WasmSectionId {
    Custom = 0,
    Type = 1,
    Import = 2,
    Function = 3,
    Table = 4,
    Memory = 5,
    Global = 6,
    Export = 7,
    Start = 8,
    Element = 9,
    Code = 10,
    Data = 11,
}

#[derive(Debug, Clone)]
pub struct WasmSection {
    pub id: u8,
    pub payload_offset: usize,
    pub payload_len: usize,
}

#[derive(Debug, Clone)]
pub struct WasmModule {
    pub sections: Vec<WasmSection>,
    pub export_names: Vec<String>,
    pub initial_memory_pages: u32,
    pub max_memory_pages: u32,
}

impl WasmModule {
    /// Parses and validates a WebAssembly binary.
    pub fn parse(bytes: &[u8]) -> Result<Self, WasmRuntimeError> {
        if bytes.len() < 8 {
            return Err(WasmRuntimeError::UnexpectedEof);
        }

        if bytes[0..4] != WASM_MAGIC {
            return Err(WasmRuntimeError::InvalidMagicHeader);
        }

        if bytes[4..8] != WASM_VERSION_1 {
            let mut v = [0u8; 4];
            v.copy_from_slice(&bytes[4..8]);
            return Err(WasmRuntimeError::UnsupportedVersion(v));
        }

        let mut offset = 8;
        let mut sections = Vec::new();
        let mut export_names = Vec::new();

        while offset < bytes.len() {
            let section_id = bytes[offset];
            offset += 1;

            if offset >= bytes.len() {
                return Err(WasmRuntimeError::UnexpectedEof);
            }

            // Read LEB128 section length
            let (section_len, leb_bytes) = Self::read_leb128_u32(&bytes[offset..])?;
            offset += leb_bytes;

            if offset + (section_len as usize) > bytes.len() {
                return Err(WasmRuntimeError::UnexpectedEof);
            }

            sections.push(WasmSection {
                id: section_id,
                payload_offset: offset,
                payload_len: section_len as usize,
            });

            // Extract exported function names if Export section
            if section_id == WasmSectionId::Export as u8 {
                let payload = &bytes[offset..offset + (section_len as usize)];
                let _ = Self::extract_exports(payload, &mut export_names);
            }

            offset += section_len as usize;
        }

        Ok(Self {
            sections,
            export_names,
            initial_memory_pages: 1,
            max_memory_pages: 16,
        })
    }

    fn read_leb128_u32(bytes: &[u8]) -> Result<(u32, usize), WasmRuntimeError> {
        let mut result = 0u32;
        let mut shift = 0;
        let mut count = 0;

        for &byte in bytes {
            count += 1;
            let val = (byte & 0x7F) as u32;
            result |= val << shift;
            if (byte & 0x80) == 0 {
                return Ok((result, count));
            }
            shift += 7;
            if shift > 35 {
                return Err(WasmRuntimeError::CorruptedSection(0xFF));
            }
        }
        Err(WasmRuntimeError::UnexpectedEof)
    }

    fn extract_exports(payload: &[u8], names: &mut Vec<String>) -> Result<(), WasmRuntimeError> {
        if payload.is_empty() {
            return Ok(());
        }
        let (count, mut offset) = Self::read_leb128_u32(payload)?;

        for _ in 0..count {
            if offset >= payload.len() {
                break;
            }
            let (str_len, len_bytes) = Self::read_leb128_u32(&payload[offset..])?;
            offset += len_bytes;
            let str_end = offset + (str_len as usize);
            if str_end > payload.len() {
                break;
            }
            if let Ok(name) = std::str::from_utf8(&payload[offset..str_end]) {
                names.push(name.to_string());
            }
            offset = str_end + 1; // Skip export kind
            if offset < payload.len() {
                let (_, index_bytes) = Self::read_leb128_u32(&payload[offset..])?;
                offset += index_bytes;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct WasmSandboxInstance {
    pub fuel_remaining: u64,
    pub max_memory_pages: u32,
    pub linear_memory: Vec<u8>,
}

impl WasmSandboxInstance {
    pub fn new(fuel_limit: u64, memory_pages: u32) -> Self {
        let mem_size = (memory_pages as usize) * WASM_PAGE_SIZE;
        Self {
            fuel_remaining: fuel_limit,
            max_memory_pages: memory_pages,
            linear_memory: vec![0u8; mem_size],
        }
    }

    pub fn consume_fuel(&mut self, amount: u64) -> Result<(), WasmRuntimeError> {
        if self.fuel_remaining < amount {
            self.fuel_remaining = 0;
            return Err(WasmRuntimeError::FuelExhausted);
        }
        self.fuel_remaining -= amount;
        Ok(())
    }

    pub fn read_memory(&self, offset: usize, len: usize) -> Result<&[u8], WasmRuntimeError> {
        if offset + len > self.linear_memory.len() {
            return Err(WasmRuntimeError::MemoryOutOfBounds {
                offset,
                len,
                max: self.linear_memory.len(),
            });
        }
        Ok(&self.linear_memory[offset..offset + len])
    }

    pub fn write_memory(&mut self, offset: usize, data: &[u8]) -> Result<(), WasmRuntimeError> {
        if offset + data.len() > self.linear_memory.len() {
            return Err(WasmRuntimeError::MemoryOutOfBounds {
                offset,
                len: data.len(),
                max: self.linear_memory.len(),
            });
        }
        self.linear_memory[offset..offset + data.len()].copy_from_slice(data);
        Ok(())
    }
}
