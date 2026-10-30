//! Verification diagnostics, code actions, and SMT counterexample mapping for Krone LSP.

pub mod proof_assert_injector;
pub mod smt_counterexample_mapper;

pub use proof_assert_injector::{ProofAssertInjector, SpecFramework, SynthesizedContract};
pub use smt_counterexample_mapper::{ModelValuation, SmtCounterexampleMapper, SmtCounterexampleReport};
