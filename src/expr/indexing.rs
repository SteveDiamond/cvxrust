/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Axis selectors and index specifications.

use super::shape::Shape;

/// Selector for one axis of an indexing operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisIndex {
    /// Select a single index and drop this axis.
    Index(usize),
    /// Select a half-open range and preserve this axis.
    Slice(usize, usize),
    /// Select the entire axis and preserve it.
    All,
}

/// Specification for indexing operations.
///
/// Provide one selector per axis. A single range can also select rows of a
/// column matrix. Use [`IndexSpec::all`] to preserve every axis.
#[derive(Debug, Clone)]
pub struct IndexSpec {
    /// Ranges for each dimension: (start, stop, step).
    /// None means take the whole dimension.
    pub ranges: Vec<Option<(usize, usize, usize)>>,
    /// Whether each indexed dimension was selected by an integer index.
    pub drop_axes: Vec<bool>,
}

fn range_len(start: usize, stop: usize, step: usize) -> crate::Result<usize> {
    if step == 0 || start > stop {
        return Err(crate::CvxError::InvalidProblem(
            "Index ranges require start <= stop and a positive step".into(),
        ));
    }
    Ok((stop - start).div_ceil(step))
}

impl IndexSpec {
    /// Create an index spec for a single element.
    #[cfg(test)]
    pub fn element(indices: Vec<usize>) -> Self {
        let len = indices.len();
        IndexSpec {
            ranges: indices
                .into_iter()
                .map(|i| Some((i, i.saturating_add(1), 1)))
                .collect(),
            drop_axes: vec![true; len],
        }
    }

    /// Create an index spec for a range.
    #[cfg(test)]
    pub fn range(start: usize, stop: usize) -> Self {
        IndexSpec {
            ranges: vec![Some((start, stop, 1))],
            drop_axes: vec![false],
        }
    }

    /// Create an index spec that takes everything.
    #[cfg(test)]
    pub fn all() -> Self {
        IndexSpec {
            ranges: vec![None],
            drop_axes: vec![false],
        }
    }

    pub(crate) fn validate_for(&self, base: &Shape) -> crate::Result<()> {
        let valid_axes = match self.ranges.as_slice() {
            [None] => true,
            [Some(_)] => base.is_vector() || (base.is_matrix() && base.cols() == 1),
            [_, _] => base.is_matrix(),
            _ => false,
        };
        if !valid_axes || self.ranges.len() != self.drop_axes.len() {
            return Err(crate::CvxError::InvalidProblem(format!(
                "Index selectors do not match shape {base}"
            )));
        }
        for (axis, (range, &drop)) in self.ranges.iter().zip(&self.drop_axes).enumerate() {
            let valid = match *range {
                None => !drop,
                Some((start, stop, step)) => {
                    let len = range_len(start, stop, step)?;
                    stop <= base.dims()[axis] && (!drop || len == 1)
                }
            };
            if !valid {
                return Err(crate::CvxError::InvalidProblem(format!(
                    "Invalid index on axis {axis} of shape {base}"
                )));
            }
        }
        Ok(())
    }

    /// Compute the output shape when this spec is applied to a base shape.
    pub fn output_shape(&self, base: &Shape) -> Shape {
        self.try_output_shape(base)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    pub(crate) fn try_output_shape(&self, base: &Shape) -> crate::Result<Shape> {
        let mut new_dims = Vec::new();
        for i in 0..base.ndim() {
            let range = self.ranges.get(i).copied().flatten();
            let drop_axis = self.drop_axes.get(i).copied().unwrap_or(false);
            match range {
                Some((start, stop, step)) => {
                    let size = range_len(start, stop, step)?;
                    if !drop_axis {
                        new_dims.push(size);
                    }
                }
                None => new_dims.push(base.dims()[i]),
            }
        }

        Ok(Shape::from_dims(new_dims))
    }
}
