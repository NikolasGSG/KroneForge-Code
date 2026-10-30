//! Zero-Copy Arrow IPC Vision Bounding Box Streamer for KroneForge v3.0.
//!
//! Streams parsed UI bounding boxes, captions, and normalized coordinates between
//! Python vision engines and Rust GPUI / Vello renderers via standard Apache Arrow IPC format.
//! Eliminates JSON serialization overhead across high-frame-rate screen analysis pipelines.

use arrow_array::builder::{Float32Builder, StringBuilder, UInt32Builder};
use arrow_array::{Array, Float32Array, RecordBatch, StringArray, UInt32Array};
use arrow_ipc::reader::StreamReader;
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType, Field, Schema};
use serde::{Deserialize, Serialize};
use std::io::Cursor;
use std::sync::Arc;
use thiserror::Error;

/// Errors arising during Arrow IPC vision streaming.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum ArrowStreamerError {
    #[error("Arrow schema error: {0}")]
    SchemaError(String),

    #[error("Arrow serialization error: {0}")]
    SerializationError(String),

    #[error("Arrow deserialization error: {0}")]
    DeserializationError(String),

    #[error("Buffer length underflow or mismatch")]
    BufferUnderflow,
}

/// Unified UI bounding box record for Arrow IPC interchange.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionBoxRecord {
    pub box_id: u32,
    pub element_type: String,
    pub confidence: f32,
    pub x_min: f32,
    pub y_min: f32,
    pub x_max: f32,
    pub y_max: f32,
    pub caption: String,
}

/// Constructs canonical Apache Arrow schema for OmniParser vision boxes.
pub fn get_vision_box_arrow_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("box_id", DataType::UInt32, false),
        Field::new("element_type", DataType::Utf8, false),
        Field::new("confidence", DataType::Float32, false),
        Field::new("x_min", DataType::Float32, false),
        Field::new("y_min", DataType::Float32, false),
        Field::new("x_max", DataType::Float32, false),
        Field::new("y_max", DataType::Float32, false),
        Field::new("caption", DataType::Utf8, false),
    ]))
}

/// Serializes a slice of `VisionBoxRecord`s into an Apache Arrow IPC stream buffer.
pub fn serialize_boxes_to_arrow_ipc(
    records: &[VisionBoxRecord],
) -> Result<Vec<u8>, ArrowStreamerError> {
    let schema = get_vision_box_arrow_schema();

    let mut box_id_builder = UInt32Builder::with_capacity(records.len());
    let mut type_builder = StringBuilder::with_capacity(records.len(), records.len() * 16);
    let mut conf_builder = Float32Builder::with_capacity(records.len());
    let mut xmin_builder = Float32Builder::with_capacity(records.len());
    let mut ymin_builder = Float32Builder::with_capacity(records.len());
    let mut xmax_builder = Float32Builder::with_capacity(records.len());
    let mut ymax_builder = Float32Builder::with_capacity(records.len());
    let mut caption_builder = StringBuilder::with_capacity(records.len(), records.len() * 32);

    for r in records {
        box_id_builder.append_value(r.box_id);
        type_builder.append_value(&r.element_type);
        conf_builder.append_value(r.confidence);
        xmin_builder.append_value(r.x_min);
        ymin_builder.append_value(r.y_min);
        xmax_builder.append_value(r.x_max);
        ymax_builder.append_value(r.y_max);
        caption_builder.append_value(&r.caption);
    }

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(box_id_builder.finish()),
            Arc::new(type_builder.finish()),
            Arc::new(conf_builder.finish()),
            Arc::new(xmin_builder.finish()),
            Arc::new(ymin_builder.finish()),
            Arc::new(xmax_builder.finish()),
            Arc::new(ymax_builder.finish()),
            Arc::new(caption_builder.finish()),
        ],
    )
    .map_err(|e| ArrowStreamerError::SchemaError(e.to_string()))?;

    let mut output_bytes = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut output_bytes, &schema)
            .map_err(|e| ArrowStreamerError::SerializationError(e.to_string()))?;
        writer
            .write(&batch)
            .map_err(|e| ArrowStreamerError::SerializationError(e.to_string()))?;
        writer
            .finish()
            .map_err(|e| ArrowStreamerError::SerializationError(e.to_string()))?;
    }

    Ok(output_bytes)
}

/// Deserializes Apache Arrow IPC stream buffer into `VisionBoxRecord`s.
pub fn deserialize_boxes_from_arrow_ipc(
    ipc_bytes: &[u8],
) -> Result<Vec<VisionBoxRecord>, ArrowStreamerError> {
    if ipc_bytes.is_empty() {
        return Ok(Vec::new());
    }

    let cursor = Cursor::new(ipc_bytes);
    let mut reader = StreamReader::try_new(cursor, None)
        .map_err(|e| ArrowStreamerError::DeserializationError(e.to_string()))?;

    let mut records = Vec::new();

    while let Some(batch_res) = reader.next() {
        let batch = batch_res.map_err(|e| ArrowStreamerError::DeserializationError(e.to_string()))?;

        let box_id_col = batch
            .column(0)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| ArrowStreamerError::DeserializationError("Column 0 not UInt32".to_string()))?;

        let type_col = batch
            .column(1)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| ArrowStreamerError::DeserializationError("Column 1 not String".to_string()))?;

        let conf_col = batch
            .column(2)
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| ArrowStreamerError::DeserializationError("Column 2 not Float32".to_string()))?;

        let xmin_col = batch
            .column(3)
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| ArrowStreamerError::DeserializationError("Column 3 not Float32".to_string()))?;

        let ymin_col = batch
            .column(4)
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| ArrowStreamerError::DeserializationError("Column 4 not Float32".to_string()))?;

        let xmax_col = batch
            .column(5)
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| ArrowStreamerError::DeserializationError("Column 5 not Float32".to_string()))?;

        let ymax_col = batch
            .column(6)
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| ArrowStreamerError::DeserializationError("Column 6 not Float32".to_string()))?;

        let caption_col = batch
            .column(7)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| ArrowStreamerError::DeserializationError("Column 7 not String".to_string()))?;

        for i in 0..batch.num_rows() {
            records.push(VisionBoxRecord {
                box_id: box_id_col.value(i),
                element_type: type_col.value(i).to_string(),
                confidence: conf_col.value(i),
                x_min: xmin_col.value(i),
                y_min: ymin_col.value(i),
                x_max: xmax_col.value(i),
                y_max: ymax_col.value(i),
                caption: caption_col.value(i).to_string(),
            });
        }
    }

    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arrow_ipc_roundtrip() -> Result<(), ArrowStreamerError> {
        let original = vec![
            VisionBoxRecord {
                box_id: 101,
                element_type: "button".to_string(),
                confidence: 0.98,
                x_min: 0.1,
                y_min: 0.2,
                x_max: 0.3,
                y_max: 0.25,
                caption: "Submit Query".to_string(),
            },
            VisionBoxRecord {
                box_id: 102,
                element_type: "icon".to_string(),
                confidence: 0.92,
                x_min: 0.9,
                y_min: 0.02,
                x_max: 0.95,
                y_max: 0.06,
                caption: "Settings Gear".to_string(),
            },
        ];

        let bytes = serialize_boxes_to_arrow_ipc(&original)?;
        assert!(!bytes.is_empty());

        let decoded = deserialize_boxes_from_arrow_ipc(&bytes)?;
        assert_eq!(decoded.len(), original.len());

        for (orig, dec) in original.iter().zip(decoded.iter()) {
            assert_eq!(orig.box_id, dec.box_id);
            assert_eq!(orig.element_type, dec.element_type);
            assert!((orig.confidence - dec.confidence).abs() < 1e-5);
            assert!((orig.x_min - dec.x_min).abs() < 1e-5);
            assert_eq!(orig.caption, dec.caption);
        }

        Ok(())
    }
}
