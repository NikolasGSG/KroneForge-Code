//! Probabilistic & Dimensional Spreadsheet Engines for KroneCore.

pub mod ironcalc_dimensional_types;
pub mod monte_carlo_cell_engine;

pub use ironcalc_dimensional_types::{
    CurrencyUnit, DimensionVector, DimensionalType, DimensionalTypeChecker,
    DimensionalTypeError, FormulaExpr, IroncalcDimensionalChecker,
};
pub use monte_carlo_cell_engine::{
    CellDistribution, MonteCarloCellEngine, MonteCarloError, SimulationConfig, SimulationResult,
};
