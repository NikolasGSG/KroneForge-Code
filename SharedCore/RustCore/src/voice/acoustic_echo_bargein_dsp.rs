//! Sub-Frame Acoustic Echo Cancellation (AEC) & Full-Duplex Barge-In Interruption DSP.
//!
//! Employs Normalized Least Mean Squares (NLMS) filtering and Double-Talk Detection (DTD)
//! to suppress far-end speaker feedback and trigger sub-20ms speech interruptions.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Operational errors for acoustic echo cancellation and barge-in processing.
#[derive(Debug, Clone, PartialEq, Error, Serialize, Deserialize)]
pub enum DspError {
    #[error("Buffer length mismatch: mic samples {mic_len} != ref samples {ref_len}")]
    BufferLengthMismatch { mic_len: usize, ref_len: usize },

    #[error("Invalid subframe length: expected at least {min}, got {actual}")]
    SubframeTooShort { min: usize, actual: usize },

    #[error("Filter length {filter_len} exceeds maximum supported capacity {max}")]
    FilterLengthExceeded { filter_len: usize, max: usize },
}

/// Dynamic conversational state for full-duplex speech interaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DuplexState {
    Idle,
    Listening,
    Speaking,
    DoubleTalk,
    BargeInTriggered,
}

/// Configuration parameters for adaptive AEC and barge-in detection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DspConfig {
    pub filter_length: usize,
    pub step_size_mu: f32,
    pub regularization_eps: f32,
    pub dtd_threshold: f32,
    pub min_bargein_frames: usize,
    pub sample_rate: u32,
}

impl Default for DspConfig {
    fn default() -> Self {
        Self {
            filter_length: 128,
            step_size_mu: 0.15,
            regularization_eps: 1e-6,
            dtd_threshold: 0.65,
            min_bargein_frames: 2,
            sample_rate: 24_000,
        }
    }
}

/// Instantaneous barge-in interruption event payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BargeInEvent {
    pub timestamp_samples: u64,
    pub mic_energy: f32,
    pub echo_energy: f32,
    pub interruption_latency_ms: f32,
}

/// Processed sub-frame output containing cleaned near-end audio and state telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DspSubframeOutput {
    pub cleaned_audio: Vec<f32>,
    pub current_state: DuplexState,
    pub barge_in_detected: bool,
    pub echo_return_loss_enhancement_db: f32,
    pub barge_in_event: Option<BargeInEvent>,
}

/// Sub-frame Acoustic Echo Cancellation & Barge-In Reactor.
pub struct AcousticEchoBargeinDsp {
    config: DspConfig,
    state: DuplexState,
    filter_weights: Vec<f32>,
    reference_history: Vec<f32>,
    reference_history_idx: usize,
    consecutive_doubletalk_frames: usize,
    processed_samples: u64,
}

impl AcousticEchoBargeinDsp {
    /// Initializes an adaptive AEC filter with zeroed weights.
    pub fn new(config: DspConfig) -> Self {
        let flen = config.filter_length;
        Self {
            config,
            state: DuplexState::Idle,
            filter_weights: vec![0.0f32; flen],
            reference_history: vec![0.0f32; flen * 2],
            reference_history_idx: 0,
            consecutive_doubletalk_frames: 0,
            processed_samples: 0,
        }
    }

    /// Processes a synchronous sub-frame of microphone input and speaker reference audio.
    pub fn process_subframe(
        &mut self,
        mic_input: &[f32],
        speaker_reference: &[f32],
    ) -> Result<DspSubframeOutput, DspError> {
        let len = mic_input.len();
        if len != speaker_reference.len() {
            return Err(DspError::BufferLengthMismatch {
                mic_len: len,
                ref_len: speaker_reference.len(),
            });
        }
        if len == 0 {
            return Err(DspError::SubframeTooShort { min: 1, actual: 0 });
        }

        let flen = self.config.filter_length;
        let mut cleaned = Vec::with_capacity(len);
        let mut mic_energy_sum = 0.0f32;
        let mut error_energy_sum = 0.0f32;
        let mut max_ref_amp = 0.0f32;

        for i in 0..len {
            let d = mic_input.get(i).copied().unwrap_or(0.0);
            let x = speaker_reference.get(i).copied().unwrap_or(0.0);

            mic_energy_sum += d * d;
            if x.abs() > max_ref_amp {
                max_ref_amp = x.abs();
            }

            // Push reference sample into circular buffer
            let hist_len = self.reference_history.len();
            if let Some(slot) = self.reference_history.get_mut(self.reference_history_idx) {
                *slot = x;
            }
            self.reference_history_idx = (self.reference_history_idx + 1) % hist_len;

            // 1. Calculate estimated echo: y_echo = sum(w_k * x(n - k))
            let mut y_echo = 0.0f32;
            let mut ref_norm_sq = 0.0f32;

            for k in 0..flen {
                let hist_pos = (self.reference_history_idx + hist_len - 1 - k) % hist_len;
                let x_delayed = self.reference_history.get(hist_pos).copied().unwrap_or(0.0);
                let w = self.filter_weights.get(k).copied().unwrap_or(0.0);

                y_echo += w * x_delayed;
                ref_norm_sq += x_delayed * x_delayed;
            }

            // 2. Compute error / near-end clean signal: e = d - y_echo
            let e = d - y_echo;
            error_energy_sum += e * e;
            cleaned.push(e);

            // 3. Geigel Double-Talk Check: if |d| > threshold * max(|x|), do not adapt weights
            let is_double_talk = max_ref_amp > 1e-4 && (d.abs() > self.config.dtd_threshold * max_ref_amp);

            if !is_double_talk {
                // Adapt weights using Normalized Least Mean Squares (NLMS)
                let denom = ref_norm_sq + self.config.regularization_eps;
                let step = (self.config.step_size_mu * e) / denom;

                for k in 0..flen {
                    let hist_pos = (self.reference_history_idx + hist_len - 1 - k) % hist_len;
                    let x_delayed = self.reference_history.get(hist_pos).copied().unwrap_or(0.0);
                    if let Some(w) = self.filter_weights.get_mut(k) {
                        *w += step * x_delayed;
                    }
                }
            }
        }

        // Compute Echo Return Loss Enhancement (ERLE) in dB: 10 * log10(P_mic / P_error)
        let mic_power = (mic_energy_sum / len as f32).max(1e-9);
        let error_power = (error_energy_sum / len as f32).max(1e-9);
        let erle_db = 10.0 * (mic_power / error_power).log10();

        // 4. Update Duplex & Barge-In State Machine
        let is_system_speaking = max_ref_amp > 0.01;
        let is_near_end_speech = error_power > 0.005;

        let mut barge_in_event: Option<BargeInEvent> = None;

        if is_system_speaking && is_near_end_speech {
            self.consecutive_doubletalk_frames += 1;
            if self.consecutive_doubletalk_frames >= self.config.min_bargein_frames {
                self.state = DuplexState::BargeInTriggered;
                barge_in_event = Some(BargeInEvent {
                    timestamp_samples: self.processed_samples,
                    mic_energy: mic_power,
                    echo_energy: error_power,
                    interruption_latency_ms: (len as f32 / self.config.sample_rate as f32) * 1000.0,
                });
            } else {
                self.state = DuplexState::DoubleTalk;
            }
        } else if is_system_speaking {
            self.consecutive_doubletalk_frames = 0;
            self.state = DuplexState::Speaking;
        } else if is_near_end_speech {
            self.consecutive_doubletalk_frames = 0;
            self.state = DuplexState::Listening;
        } else {
            self.consecutive_doubletalk_frames = 0;
            self.state = DuplexState::Idle;
        }

        self.processed_samples += len as u64;

        Ok(DspSubframeOutput {
            cleaned_audio: cleaned,
            current_state: self.state,
            barge_in_detected: self.state == DuplexState::BargeInTriggered,
            echo_return_loss_enhancement_db: erle_db.clamp(0.0, 60.0),
            barge_in_event,
        })
    }

    /// Resets the adaptive filter taps and conversation state.
    pub fn reset(&mut self) {
        for w in &mut self.filter_weights {
            *w = 0.0;
        }
        for r in &mut self.reference_history {
            *r = 0.0;
        }
        self.state = DuplexState::Idle;
        self.consecutive_doubletalk_frames = 0;
    }

    /// Current conversational duplex state.
    pub fn current_state(&self) -> DuplexState {
        self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_acoustic_echo_cancellation_and_barge_in() {
        let config = DspConfig {
            filter_length: 32,
            step_size_mu: 0.2,
            regularization_eps: 1e-5,
            dtd_threshold: 0.5,
            min_bargein_frames: 2,
            sample_rate: 24_000,
        };

        let mut aec = AcousticEchoBargeinDsp::new(config);

        // 1. Train filter with speaker output echo alone (no near-end talker)
        let subframe_len = 64;
        let mut speaker_ref = Vec::with_capacity(subframe_len);
        for i in 0..subframe_len {
            speaker_ref.push(((i as f32) * 0.1).sin() * 0.5);
        }

        // Echo path simulation: 0.6 * reference
        let mic_echo_only: Vec<f32> = speaker_ref.iter().map(|&x| x * 0.6).collect();

        // Process a few frames to let filter converge
        for _ in 0..10 {
            let res = aec.process_subframe(&mic_echo_only, &speaker_ref);
            assert!(res.is_ok());
        }

        // 2. Simulate User Barge-In: add strong near-end user speech
        let mut mic_barge_in = Vec::with_capacity(subframe_len);
        for i in 0..subframe_len {
            let echo = speaker_ref.get(i).copied().unwrap_or(0.0) * 0.6;
            let user_voice = 0.8; // Strong user speech
            mic_barge_in.push(echo + user_voice);
        }

        // Frame 1: DoubleTalk detected
        let res1 = aec.process_subframe(&mic_barge_in, &speaker_ref);
        assert!(res1.is_ok());

        // Frame 2: Reaches min_bargein_frames -> BargeInTriggered
        let res2 = aec.process_subframe(&mic_barge_in, &speaker_ref);
        assert!(res2.is_ok());

        let out2 = res2.unwrap_or_else(|_| DspSubframeOutput {
            cleaned_audio: vec![],
            current_state: DuplexState::Idle,
            barge_in_detected: false,
            echo_return_loss_enhancement_db: 0.0,
            barge_in_event: None,
        });

        assert_eq!(out2.current_state, DuplexState::BargeInTriggered);
        assert!(out2.barge_in_detected);
        assert!(out2.barge_in_event.is_some());
    }

    #[test]
    fn test_aec_mismatched_subframe_lengths() {
        let mut aec = AcousticEchoBargeinDsp::new(DspConfig::default());
        let mic = vec![0.0f32; 32];
        let spk = vec![0.0f32; 64];
        let res = aec.process_subframe(&mic, &spk);
        assert!(matches!(res, Err(DspError::BufferLengthMismatch { .. })));
    }
}
