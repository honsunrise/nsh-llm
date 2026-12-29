//! Tensor types, shape validation, and conversions between `nsh-onnx` and `ort`.

use core::fmt;

use nsh_llm_common::LlmError;
use ort::session::SessionInputValue;
use ort::value::{DynValue, Tensor, TensorElementType, ValueType};

/// Supported element data types for ONNX tensor inputs and outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "nsh", derive(nsh_core::prelude::PropEnum))]
pub enum TensorDType {
    /// 32-bit IEEE 754 floating-point (`f32`).
    F32,
    /// 64-bit IEEE 754 floating-point (`f64`).
    F64,
    /// Signed 8-bit integer (`i8`).
    I8,
    /// Signed 32-bit integer (`i32`).
    I32,
    /// Signed 64-bit integer (`i64`).
    I64,
    /// Unsigned 8-bit integer (`u8`).
    U8,
    /// Boolean (`bool`).
    Bool,
    /// 16-bit IEEE 754 half-precision floating-point stored as `u16` bit patterns.
    F16,
}

impl TensorDType {
    /// Returns the canonical lowercase name for this tensor dtype.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::I8 => "i8",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U8 => "u8",
            Self::Bool => "bool",
            Self::F16 => "f16",
        }
    }

    pub(crate) const fn from_ort(ty: TensorElementType) -> Option<Self> {
        match ty {
            TensorElementType::Float32 => Some(Self::F32),
            TensorElementType::Float64 => Some(Self::F64),
            TensorElementType::Int8 => Some(Self::I8),
            TensorElementType::Int32 => Some(Self::I32),
            TensorElementType::Int64 => Some(Self::I64),
            TensorElementType::Uint8 => Some(Self::U8),
            TensorElementType::Bool => Some(Self::Bool),
            TensorElementType::Float16 => Some(Self::F16),
            _ => None,
        }
    }
}

impl fmt::Display for TensorDType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Typed backing storage for a [`TensorValue`].
#[derive(Clone, Debug, PartialEq)]
pub enum TensorData {
    /// 32-bit floats.
    F32(Vec<f32>),
    /// 64-bit floats.
    F64(Vec<f64>),
    /// Signed 8-bit integers.
    I8(Vec<i8>),
    /// Signed 32-bit integers.
    I32(Vec<i32>),
    /// Signed 64-bit integers.
    I64(Vec<i64>),
    /// Unsigned 8-bit integers.
    U8(Vec<u8>),
    /// Booleans.
    Bool(Vec<bool>),
    /// IEEE 754 binary16 bit patterns (`half::f16::to_bits`).
    F16(Vec<u16>),
}

impl TensorData {
    /// Returns the element data type of this buffer.
    #[must_use]
    pub const fn dtype(&self) -> TensorDType {
        match self {
            Self::F32(_) => TensorDType::F32,
            Self::F64(_) => TensorDType::F64,
            Self::I8(_) => TensorDType::I8,
            Self::I32(_) => TensorDType::I32,
            Self::I64(_) => TensorDType::I64,
            Self::U8(_) => TensorDType::U8,
            Self::Bool(_) => TensorDType::Bool,
            Self::F16(_) => TensorDType::F16,
        }
    }

    /// Returns the number of elements in this buffer.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::U8(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::F16(v) => v.len(),
        }
    }

    /// Returns `true` if this buffer contains zero elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Owned, shape-validated dense tensor value.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorValue {
    shape: Vec<usize>,
    data: TensorData,
}

impl TensorValue {
    /// Constructs a [`TensorValue`], verifying checked element count matches `data.len()`.
    pub fn new(shape: Vec<usize>, data: TensorData) -> Result<Self, LlmError> {
        Self::new_named("", shape, data)
    }

    pub(crate) fn new_named(name: &str, shape: Vec<usize>, data: TensorData) -> Result<Self, LlmError> {
        let expected_len = checked_element_count(name, &shape)?;
        let actual_len = data.len();
        if expected_len != actual_len {
            return Err(LlmError::ShapeMismatch {
                name: name.to_owned(),
                expected: format!("{expected_len} elements for shape {shape:?}"),
                actual: format!("{actual_len} elements"),
            });
        }
        Ok(Self { shape, data })
    }

    /// Returns the tensor dimensions.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns a reference to the underlying typed element storage.
    #[must_use]
    pub fn data(&self) -> &TensorData {
        &self.data
    }

    /// Consumes this tensor value and returns `(shape, data)`.
    #[must_use]
    pub fn into_parts(self) -> (Vec<usize>, TensorData) {
        (self.shape, self.data)
    }

    /// Returns the element data type of this tensor.
    #[must_use]
    pub const fn dtype(&self) -> TensorDType {
        self.data.dtype()
    }

    /// Returns the total number of elements in this tensor.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the tensor has zero elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub(crate) fn to_ort_input(&self, name: &str) -> Result<SessionInputValue<'static>, LlmError> {
        let shape = self.shape.clone();
        let map_err = |err: ort::Error| LlmError::InferenceFailed {
            message: format!("failed to build ONNX input tensor '{name}': {err}"),
        };

        let dyn_val: DynValue = match &self.data {
            TensorData::F32(v) => Tensor::from_array((shape, v.clone()))
                .map_err(map_err)?
                .into_dyn(),
            TensorData::F64(v) => Tensor::from_array((shape, v.clone()))
                .map_err(map_err)?
                .into_dyn(),
            TensorData::I8(v) => Tensor::from_array((shape, v.clone()))
                .map_err(map_err)?
                .into_dyn(),
            TensorData::I32(v) => Tensor::from_array((shape, v.clone()))
                .map_err(map_err)?
                .into_dyn(),
            TensorData::I64(v) => Tensor::from_array((shape, v.clone()))
                .map_err(map_err)?
                .into_dyn(),
            TensorData::U8(v) => Tensor::from_array((shape, v.clone()))
                .map_err(map_err)?
                .into_dyn(),
            TensorData::Bool(v) => Tensor::from_array((shape, v.clone()))
                .map_err(map_err)?
                .into_dyn(),
            TensorData::F16(bits) => {
                let half_vec: Vec<half::f16> = bits.iter().copied().map(half::f16::from_bits).collect();
                Tensor::from_array((shape, half_vec)).map_err(map_err)?.into_dyn()
            },
        };

        Ok(SessionInputValue::from(dyn_val))
    }

    pub(crate) fn from_ort_value(name: &str, value: &DynValue) -> Result<Self, LlmError> {
        let ValueType::Tensor { ty, shape, .. } = value.dtype() else {
            return Err(LlmError::DTypeMismatch {
                name: name.to_owned(),
                expected: "tensor".to_owned(),
                actual: value.dtype().to_string(),
            });
        };

        let dims = shape
            .iter()
            .map(|&d| {
                usize::try_from(d).map_err(|_| LlmError::ShapeMismatch {
                    name: name.to_owned(),
                    expected: "non-negative output dimensions".to_owned(),
                    actual: shape.to_string(),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let map_err = |err: ort::Error| LlmError::InferenceFailed {
            message: format!("failed to extract ONNX output tensor '{name}': {err}"),
        };

        let data = match ty {
            TensorElementType::Float32 => {
                let (_, slice) = value.try_extract_tensor::<f32>().map_err(map_err)?;
                TensorData::F32(slice.to_vec())
            },
            TensorElementType::Float64 => {
                let (_, slice) = value.try_extract_tensor::<f64>().map_err(map_err)?;
                TensorData::F64(slice.to_vec())
            },
            TensorElementType::Int8 => {
                let (_, slice) = value.try_extract_tensor::<i8>().map_err(map_err)?;
                TensorData::I8(slice.to_vec())
            },
            TensorElementType::Int32 => {
                let (_, slice) = value.try_extract_tensor::<i32>().map_err(map_err)?;
                TensorData::I32(slice.to_vec())
            },
            TensorElementType::Int64 => {
                let (_, slice) = value.try_extract_tensor::<i64>().map_err(map_err)?;
                TensorData::I64(slice.to_vec())
            },
            TensorElementType::Uint8 => {
                let (_, slice) = value.try_extract_tensor::<u8>().map_err(map_err)?;
                TensorData::U8(slice.to_vec())
            },
            TensorElementType::Bool => {
                let (_, slice) = value.try_extract_tensor::<bool>().map_err(map_err)?;
                TensorData::Bool(slice.to_vec())
            },
            TensorElementType::Float16 => {
                let (_, slice) = value.try_extract_tensor::<half::f16>().map_err(map_err)?;
                TensorData::F16(slice.iter().map(|v| v.to_bits()).collect())
            },
            other => {
                return Err(LlmError::DTypeMismatch {
                    name: name.to_owned(),
                    expected: "f32, f64, i8, i32, i64, u8, bool, or f16".to_owned(),
                    actual: other.to_string(),
                });
            },
        };

        Self::new_named(name, dims, data)
    }
}

fn checked_element_count(name: &str, shape: &[usize]) -> Result<usize, LlmError> {
    shape.iter().try_fold(1usize, |acc, &dim| {
        if i64::try_from(dim).is_err() {
            return Err(LlmError::ShapeMismatch {
                name: name.to_owned(),
                expected: "shape dimensions fitting in non-negative i64".to_owned(),
                actual: format!("{shape:?}"),
            });
        }
        acc.checked_mul(dim).ok_or_else(|| LlmError::ShapeMismatch {
            name: name.to_owned(),
            expected: "shape element count fitting in usize".to_owned(),
            actual: format!("{shape:?}"),
        })
    })
}
