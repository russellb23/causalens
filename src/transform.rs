//! Data preparation helpers for metric frames.
use crate::{ Frame, Result, stats::{ mean, variance, quantile } };
use serde::{ Serialize, Deserialize };

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
/// Select the feature scaling method.
pub enum Scale {
    None,
    Standard,
    MinMax,
    MaxAbs,
    Robust,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
/// Fitted per-column offsets and scale factors.
pub struct Scaler {
    pub columns: Vec<String>,
    pub offset: Vec<f64>,
    pub scale: Vec<f64>,
}
/// Fit and apply a reusable metric scaler.
impl Scaler {
    /// Estimate scaling parameters from a training frame.
    pub fn fit(frame: &Frame, method: Scale) -> Result<Self> {
        frame.validate()?;
        let mut offset = vec![];
        let mut scale = vec![];
        for i in 0..frame.columns.len() {
            let x = frame.column(i);
            let lo = x.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let (a, b) = match method {
                Scale::None => (0.0, 1.0),
                Scale::Standard => (mean(&x), variance(&x).sqrt()),
                Scale::MinMax => (lo, hi - lo),
                Scale::MaxAbs => (0.0, lo.abs().max(hi.abs())),
                Scale::Robust => (quantile(&x, 0.5), quantile(&x, 0.75) - quantile(&x, 0.25)),
            };
            offset.push(a);
            scale.push(if b.abs() < 1e-12 { 1.0 } else { b });
        }
        Ok(Self { columns: frame.columns.clone(), offset, scale })
    }
    /// Apply fitted scaling to a frame with matching columns.
    pub fn transform(&self, frame: &Frame) -> Result<Frame> {
        frame.validate()?;
        if
            frame.columns != self.columns ||
            self.offset.len() != self.columns.len() ||
            self.scale.len() != self.columns.len()
        {
            return Err("incompatible scaler".into());
        }
        Ok(Frame {
            columns: frame.columns.clone(),
            rows: frame.rows
                .iter()
                .map(|r|
                    r
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| (v - self.offset[i]) / self.scale[i])
                        .collect()
                )
                .collect(),
        })
    }
}
/// Equal-frequency ordinal discretization using boundaries fitted on the frame.
/// Convert numeric columns to equal-frequency ordinal bins.
pub fn discretize(frame: &Frame, bins: usize) -> Result<Vec<Vec<usize>>> {
    frame.validate()?;
    if bins < 2 || bins > 256 {
        return Err("bins must be in 2..=256".into());
    }
    let cuts: Vec<Vec<f64>> = (0..frame.columns.len())
        .map(|i| {
            let x = frame.column(i);
            (1..bins).map(|b| quantile(&x, (b as f64) / (bins as f64))).collect()
        })
        .collect();
    Ok(
        frame.rows
            .iter()
            .map(|r|
                r
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| cuts[i].partition_point(|&c| v > c))
                    .collect()
            )
            .collect()
    )
}
/// Remove rows that exceed the specified standard deviation in any column.
/// Remove rows containing values beyond the specified standard-deviation scale.
pub fn remove_outliers(frame: &Frame, scale: f64) -> Result<Frame> {
    frame.validate()?;
    if !scale.is_finite() || scale < 0.0 {
        return Err("invalid scale".into());
    }
    let s = Scaler::fit(frame, Scale::Standard)?;
    let normalized = s.transform(frame)?;
    Ok(Frame {
        columns: frame.columns.clone(),
        rows: frame.rows
            .iter()
            .zip(normalized.rows)
            .filter(|(_, z)| z.iter().all(|v| v.abs() <= scale))
            .map(|(r, _)| r.clone())
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame() -> Frame {
        Frame {
            columns: vec!["x".into()],
            rows: vec![vec![1.0], vec![2.0], vec![3.0], vec![100.0]],
        }
    }
    #[test]
    fn scaling_and_discretization() {
        for scale in [Scale::None, Scale::Standard, Scale::MinMax, Scale::MaxAbs, Scale::Robust] {
            let result = Scaler::fit(&frame(), scale).unwrap().transform(&frame()).unwrap();
            assert!(result.validate().is_ok());
        }
        let bins = discretize(&frame(), 2).unwrap();
        assert_eq!(bins[0][0], 0);
        assert_eq!(bins[3][0], 1);
        assert!(discretize(&frame(), 1).is_err());
    }
    #[test]
    fn removes_outliers_and_rejects_mismatched_columns() {
        assert_eq!(remove_outliers(&frame(), 1.0).unwrap().rows.len(), 3);
        assert!(remove_outliers(&frame(), -1.0).is_err());
        let scaler = Scaler::fit(&frame(), Scale::Standard).unwrap();
        let mut other = frame();
        other.columns[0] = "y".into();
        assert!(scaler.transform(&other).is_err());
    }
}
