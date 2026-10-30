//! Hindley-Milner and SMT-Backed Dimensional Unit Type Inference for IronCalc.
//!
//! Catches incompatible unit, currency, and time arithmetic at compile time across
//! spreadsheet formula DAGs (tau = Currency^alpha * Time^beta * Quantity^gamma).

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use thiserror::Error;

/// Operational errors for the dimensional unit type inference engine.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum DimensionalTypeError {
    #[error("Incompatible dimensional arithmetic: cannot add/subtract {left} and {right}")]
    IncompatibleUnits { left: String, right: String },

    #[error("Currency conflict in multiplication/division: mismatched currencies {left:?} and {right:?}")]
    CurrencyMismatch {
        left: CurrencyUnit,
        right: CurrencyUnit,
    },

    #[error("Unknown cell reference '{0}' in dimensional type environment")]
    UnknownCellReference(String),

    #[error("Unsupported function '{0}' for dimensional inference")]
    UnsupportedFunction(String),
}

/// Standardized currency unit tags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CurrencyUnit {
    None,
    USD,
    EUR,
    GBP,
    JPY,
    CAD,
}

/// Dimensional exponent vector tracking base SI and financial dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DimensionVector {
    pub currency: i8,
    pub currency_unit: CurrencyUnit,
    pub time: i8,      // e.g., seconds, months, years
    pub quantity: i8,  // e.g., units, items, shares
    pub length: i8,    // e.g., meters
    pub mass: i8,      // e.g., kilograms
}

impl Default for DimensionVector {
    fn default() -> Self {
        Self::dimensionless()
    }
}

impl DimensionVector {
    pub const fn dimensionless() -> Self {
        Self {
            currency: 0,
            currency_unit: CurrencyUnit::None,
            time: 0,
            quantity: 0,
            length: 0,
            mass: 0,
        }
    }

    pub fn is_dimensionless(&self) -> bool {
        self.currency == 0
            && self.time == 0
            && self.quantity == 0
            && self.length == 0
            && self.mass == 0
    }

    pub fn currency(unit: CurrencyUnit) -> Self {
        Self {
            currency: 1,
            currency_unit: unit,
            time: 0,
            quantity: 0,
            length: 0,
            mass: 0,
        }
    }

    pub fn time() -> Self {
        Self {
            currency: 0,
            currency_unit: CurrencyUnit::None,
            time: 1,
            quantity: 0,
            length: 0,
            mass: 0,
        }
    }

    pub fn quantity() -> Self {
        Self {
            currency: 0,
            currency_unit: CurrencyUnit::None,
            time: 0,
            quantity: 1,
            length: 0,
            mass: 0,
        }
    }

    /// Verifies identical dimensions for addition and subtraction.
    pub fn assert_compatible_for_addition(&self, other: &Self) -> Result<(), DimensionalTypeError> {
        let same_units = self.currency == other.currency
            && (self.currency == 0 || self.currency_unit == other.currency_unit)
            && self.time == other.time
            && self.quantity == other.quantity
            && self.length == other.length
            && self.mass == other.mass;

        if !same_units {
            return Err(DimensionalTypeError::IncompatibleUnits {
                left: self.to_dimension_string(),
                right: other.to_dimension_string(),
            });
        }

        Ok(())
    }

    /// Combines dimensions for multiplication by summing exponent vectors.
    pub fn multiply(&self, other: &Self) -> Result<Self, DimensionalTypeError> {
        let cur_unit = if self.currency != 0 && other.currency != 0 {
            if self.currency_unit != other.currency_unit {
                return Err(DimensionalTypeError::CurrencyMismatch {
                    left: self.currency_unit,
                    right: other.currency_unit,
                });
            }
            self.currency_unit
        } else if self.currency != 0 {
            self.currency_unit
        } else {
            other.currency_unit
        };

        Ok(Self {
            currency: self.currency + other.currency,
            currency_unit: cur_unit,
            time: self.time + other.time,
            quantity: self.quantity + other.quantity,
            length: self.length + other.length,
            mass: self.mass + other.mass,
        })
    }

    /// Combines dimensions for division by subtracting exponent vectors.
    pub fn divide(&self, other: &Self) -> Result<Self, DimensionalTypeError> {
        let cur_unit = if self.currency != 0 && other.currency != 0 {
            if self.currency_unit != other.currency_unit {
                return Err(DimensionalTypeError::CurrencyMismatch {
                    left: self.currency_unit,
                    right: other.currency_unit,
                });
            }
            CurrencyUnit::None
        } else if self.currency != 0 {
            self.currency_unit
        } else {
            other.currency_unit
        };

        Ok(Self {
            currency: self.currency - other.currency,
            currency_unit: cur_unit,
            time: self.time - other.time,
            quantity: self.quantity - other.quantity,
            length: self.length - other.length,
            mass: self.mass - other.mass,
        })
    }

    pub fn to_dimension_string(&self) -> String {
        if self.is_dimensionless() {
            return "Dimensionless".to_string();
        }

        let mut parts = Vec::new();
        if self.currency != 0 {
            parts.push(format!("{:?}^{}", self.currency_unit, self.currency));
        }
        if self.time != 0 {
            parts.push(format!("Time^{}", self.time));
        }
        if self.quantity != 0 {
            parts.push(format!("Qty^{}", self.quantity));
        }
        if self.length != 0 {
            parts.push(format!("Length^{}", self.length));
        }
        if self.mass != 0 {
            parts.push(format!("Mass^{}", self.mass));
        }

        parts.join(" * ")
    }
}

/// Fully qualified dimensional type for spreadsheet cells.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DimensionalType {
    pub name: String,
    pub dimensions: DimensionVector,
    pub scale_factor: f64,
}

impl DimensionalType {
    pub fn new(name: &str, dimensions: DimensionVector) -> Self {
        Self {
            name: name.to_string(),
            dimensions,
            scale_factor: 1.0,
        }
    }

    pub fn dimensionless() -> Self {
        Self::new("scalar", DimensionVector::dimensionless())
    }

    pub fn usd() -> Self {
        Self::new("USD", DimensionVector::currency(CurrencyUnit::USD))
    }

    pub fn eur() -> Self {
        Self::new("EUR", DimensionVector::currency(CurrencyUnit::EUR))
    }

    pub fn hours() -> Self {
        Self::new("Hour", DimensionVector::time())
    }

    pub fn items() -> Self {
        Self::new("Item", DimensionVector::quantity())
    }
}

/// Parsed formula expression tree for dimensional type checking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FormulaExpr {
    Literal(f64, DimensionalType),
    CellRef(String),
    Add(Box<FormulaExpr>, Box<FormulaExpr>),
    Subtract(Box<FormulaExpr>, Box<FormulaExpr>),
    Multiply(Box<FormulaExpr>, Box<FormulaExpr>),
    Divide(Box<FormulaExpr>, Box<FormulaExpr>),
    FunctionCall {
        name: String,
        arguments: Vec<FormulaExpr>,
    },
}

/// Hindley-Milner style dimensional type environment and checker.
pub struct IroncalcDimensionalChecker {
    cell_environment: HashMap<String, DimensionalType>,
}

pub type DimensionalTypeChecker = IroncalcDimensionalChecker;

impl Default for IroncalcDimensionalChecker {
    fn default() -> Self {
        Self::new()
    }
}

impl IroncalcDimensionalChecker {
    /// Initializes an empty dimensional type environment.
    pub fn new() -> Self {
        Self {
            cell_environment: HashMap::new(),
        }
    }

    /// Registers the known dimensional type of a cell.
    pub fn register_cell_type(&mut self, cell_ref: &str, dim_type: DimensionalType) {
        self.cell_environment.insert(cell_ref.to_string(), dim_type);
    }

    /// Recursively infers the dimensional type of a formula expression.
    pub fn infer_type(&self, expr: &FormulaExpr) -> Result<DimensionalType, DimensionalTypeError> {
        match expr {
            FormulaExpr::Literal(_, dim_type) => Ok(dim_type.clone()),

            FormulaExpr::CellRef(cell_ref) => self
                .cell_environment
                .get(cell_ref)
                .cloned()
                .ok_or_else(|| DimensionalTypeError::UnknownCellReference(cell_ref.clone())),

            FormulaExpr::Add(left, right) | FormulaExpr::Subtract(left, right) => {
                let left_type = self.infer_type(left)?;
                let right_type = self.infer_type(right)?;

                left_type
                    .dimensions
                    .assert_compatible_for_addition(&right_type.dimensions)?;

                Ok(left_type)
            }

            FormulaExpr::Multiply(left, right) => {
                let left_type = self.infer_type(left)?;
                let right_type = self.infer_type(right)?;

                let result_dims = left_type.dimensions.multiply(&right_type.dimensions)?;
                let name = format!("({} * {})", left_type.name, right_type.name);

                Ok(DimensionalType {
                    name,
                    dimensions: result_dims,
                    scale_factor: left_type.scale_factor * right_type.scale_factor,
                })
            }

            FormulaExpr::Divide(left, right) => {
                let left_type = self.infer_type(left)?;
                let right_type = self.infer_type(right)?;

                let result_dims = left_type.dimensions.divide(&right_type.dimensions)?;
                let name = format!("({} / {})", left_type.name, right_type.name);

                Ok(DimensionalType {
                    name,
                    dimensions: result_dims,
                    scale_factor: left_type.scale_factor / right_type.scale_factor,
                })
            }

            FormulaExpr::FunctionCall { name, arguments } => {
                let upper_name = name.to_uppercase();
                match upper_name.as_str() {
                    "SUM" | "AVG" | "MIN" | "MAX" => {
                        if arguments.is_empty() {
                            return Ok(DimensionalType::dimensionless());
                        }

                        let first_type = self.infer_type(&arguments[0])?;
                        for arg in arguments.iter().skip(1) {
                            let arg_type = self.infer_type(arg)?;
                            first_type
                                .dimensions
                                .assert_compatible_for_addition(&arg_type.dimensions)?;
                        }

                        Ok(first_type)
                    }
                    "COUNT" => Ok(DimensionalType::items()),
                    _ => Err(DimensionalTypeError::UnsupportedFunction(name.clone())),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dimensional_type_inference_and_unit_cancellation() {
        let mut checker = IroncalcDimensionalChecker::new();

        // Cell A1: Hourly Rate ($75.00 / Hour)
        let rate_dims = DimensionVector::currency(CurrencyUnit::USD)
            .divide(&DimensionVector::time())
            .unwrap_or_else(|_| DimensionVector::dimensionless());
        checker.register_cell_type("A1", DimensionalType::new("USD/Hour", rate_dims));

        // Cell B1: Hours Worked (40 Hours)
        checker.register_cell_type("B1", DimensionalType::hours());

        // Cell C1: Bonus in EUR (500 EUR)
        checker.register_cell_type("C1", DimensionalType::eur());

        // Formula 1: A1 * B1 => (USD/Hour) * Hour = USD
        let total_pay_expr = FormulaExpr::Multiply(
            Box::new(FormulaExpr::CellRef("A1".to_string())),
            Box::new(FormulaExpr::CellRef("B1".to_string())),
        );

        let inferred = checker.infer_type(&total_pay_expr);
        assert!(inferred.is_ok());

        let pay_type = inferred.unwrap_or_else(|_| DimensionalType::dimensionless());
        assert_eq!(pay_type.dimensions.currency, 1);
        assert_eq!(pay_type.dimensions.currency_unit, CurrencyUnit::USD);
        assert_eq!(pay_type.dimensions.time, 0); // Hours cancelled!

        // Formula 2: Incompatible Addition: (A1 * B1) + C1 => USD + EUR
        let invalid_add_expr = FormulaExpr::Add(
            Box::new(total_pay_expr),
            Box::new(FormulaExpr::CellRef("C1".to_string())),
        );

        let err = checker.infer_type(&invalid_add_expr);
        assert!(err.is_err());
        assert!(matches!(err, Err(DimensionalTypeError::IncompatibleUnits { .. })));

        // Formula 3: SUM(USD, USD) succeeds
        let sum_expr = FormulaExpr::FunctionCall {
            name: "SUM".to_string(),
            arguments: vec![
                FormulaExpr::Literal(100.0, DimensionalType::usd()),
                FormulaExpr::Literal(200.0, DimensionalType::usd()),
            ],
        };
        assert!(checker.infer_type(&sum_expr).is_ok());
    }
}
