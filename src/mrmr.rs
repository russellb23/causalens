//! Minimum redundancy maximum relevance (mRMR) feature selection.
//!
//! Uses empirical mutual information after quantile discretization. Scores are
//! in nats. Selection is greedy and measures association, not causation.
use crate::{ Frame, Result };
use serde::{ Deserialize, Serialize };
use std::collections::HashMap;

/// Criterion for trading relevance against redundancy.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Criterion {
    /// Relevance minus mean pairwise redundancy (MID).
    Difference,
    /// Relevance divided by mean pairwise redundancy plus epsilon (MIQ).
    Quotient,
}

/// Selection and discretization settings.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct MrmrConfig {
    /// Number of features to select.
    pub k: usize,
    /// Maximum quantile bins per continuous variable.
    pub bins: usize,
    pub criterion: Criterion,
    /// Positive stabilizer used by the quotient criterion.
    pub epsilon: f64,
}
impl Default for MrmrConfig {
    fn default() -> Self {
        Self { k: 3, bins: 5, criterion: Criterion::Difference, epsilon: 1e-9 }
    }
}

/// One feature in selection order.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SelectedFeature {
    pub name: String,
    pub column_index: usize,
    pub relevance: f64,
    /// Mean MI with previously selected features, zero for the first feature.
    pub redundancy: f64,
    pub score: f64,
}

/// Discretize with empirical quantile cuts; ties stay in the same bin.
fn discretize(values: &[f64], bins: usize) -> Vec<usize> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let cuts: Vec<_> = (1..bins)
        .map(|i| {
            let index = (((i as u128) * (sorted.len() as u128)).div_ceil(bins as u128) -
                1) as usize;
            sorted[index.min(sorted.len() - 1)]
        })
        .collect();
    values
        .iter()
        .map(|v| cuts.partition_point(|cut| v > cut))
        .collect()
}

/// Empirical mutual information of two aligned, nonempty discrete series.
fn mutual_information(a: &[usize], b: &[usize]) -> f64 {
    let mut ca = HashMap::<usize, usize>::new();
    let mut cb = HashMap::<usize, usize>::new();
    let mut joint = HashMap::<(usize, usize), usize>::new();
    for (&x, &y) in a.iter().zip(b) {
        *ca.entry(x).or_default() += 1;
        *cb.entry(y).or_default() += 1;
        *joint.entry((x, y)).or_default() += 1;
    }
    let n = a.len() as f64;
    let mut terms: Vec<_> = joint.into_iter().collect();
    terms.sort_unstable_by_key(|(key, _)| *key);
    terms
        .into_iter()
        .map(|((x, y), count)| {
            let p = (count as f64) / n;
            p * (((count as f64) * n) / ((ca[&x] as f64) * (cb[&y] as f64))).ln()
        })
        .sum::<f64>()
        .max(0.0)
}

/// Select features relevant to an aligned numeric target.
///
/// Both features and target must be finite. For categorical targets, use
/// select_categorical so class labels are preserved without quantile binning.
pub fn select(frame: &Frame, target: &[f64], config: &MrmrConfig) -> Result<Vec<SelectedFeature>> {
    validate(frame, target.len(), config)?;
    if target.iter().any(|v| !v.is_finite()) {
        return Err("target must be finite".into());
    }
    let target = discretize(target, config.bins);
    select_discrete(frame, &target, config)
}

/// Select features against categorical class IDs, such as incident severity.
pub fn select_categorical(
    frame: &Frame,
    target: &[usize],
    config: &MrmrConfig
) -> Result<Vec<SelectedFeature>> {
    validate(frame, target.len(), config)?;
    select_discrete(frame, target, config)
}

/// Validate aligned samples and configuration.
fn validate(frame: &Frame, target_len: usize, c: &MrmrConfig) -> Result<()> {
    frame.validate()?;
    if target_len != frame.rows.len() {
        return Err("target length must match frame rows".into());
    }
    if
        c.k == 0 ||
        c.k > frame.columns.len() ||
        c.bins < 2 ||
        c.bins > 256 ||
        !c.epsilon.is_finite() ||
        c.epsilon <= 0.0
    {
        return Err("invalid mRMR configuration".into());
    }
    Ok(())
}

/// Greedily update redundancy sums as each feature is selected.
fn select_discrete(
    frame: &Frame,
    target: &[usize],
    c: &MrmrConfig
) -> Result<Vec<SelectedFeature>> {
    let cols: Vec<_> = (0..frame.columns.len())
        .map(|i| discretize(&frame.column(i), c.bins))
        .collect();
    let relevance: Vec<_> = cols
        .iter()
        .map(|col| mutual_information(col, target))
        .collect();
    let mut redundancy_sum = vec![0.;cols.len()];
    let mut used = vec![false;cols.len()];
    let mut selected = Vec::with_capacity(c.k);
    for step in 0..c.k {
        let mut best: Option<(usize, f64, f64)> = None;
        for i in 0..cols.len() {
            if used[i] {
                continue;
            }
            let redundancy = if step == 0 { 0.0 } else { redundancy_sum[i] / (step as f64) };
            let score = if step == 0 {
                relevance[i]
            } else {
                match c.criterion {
                    Criterion::Difference => relevance[i] - redundancy,
                    Criterion::Quotient => relevance[i] / (redundancy + c.epsilon),
                }
            };
            // Ties retain the earlier input column for deterministic results.
            if best.is_none_or(|(_, s, _)| score > s) {
                best = Some((i, score, redundancy));
            }
        }
        let (i, score, redundancy) = best.ok_or("no remaining features")?;
        used[i] = true;
        selected.push(SelectedFeature {
            name: frame.columns[i].clone(),
            column_index: i,
            relevance: relevance[i],
            redundancy,
            score,
        });
        if step + 1 < c.k {
            for j in 0..cols.len() {
                if !used[j] {
                    redundancy_sum[j] += mutual_information(&cols[i], &cols[j]);
                }
            }
        }
    }
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mutual_information_known_values() {
        let a = [0, 0, 1, 1];
        assert!((mutual_information(&a, &a) - std::f64::consts::LN_2).abs() < 1e-12);
        assert!(mutual_information(&a, &[0, 1, 0, 1]) < 1e-12);
        assert!(mutual_information(&a, &[0, 0, 0, 0]) < 1e-12);
    }
    #[test]
    fn selects_relevant_then_nonredundant() {
        let mut rows = vec![];
        for _ in 0..20 {
            for x in 0..2 {
                for noise in 0..2 {
                    rows.push(vec![x as f64, x as f64, noise as f64]);
                }
            }
        }
        // Use a target with information about both independent inputs.
        let frame = Frame { columns: vec!["a".into(), "copy".into(), "b".into()], rows };
        let target: Vec<_> = frame.rows
            .iter()
            .map(|r| (r[0] as usize) + (r[2] as usize))
            .collect();
        let result = select_categorical(
            &frame,
            &target,
            &(MrmrConfig { k: 2, bins: 2, ..Default::default() })
        ).unwrap();
        assert_eq!(result[0].name, "a");
        assert_eq!(result[1].name, "b");
        assert!(result[1].redundancy < 1e-12);
    }
    #[test]
    fn numeric_and_quotient_work() {
        let frame = Frame {
            columns: vec!["x".into(), "y".into()],
            rows: (0..40).map(|i| vec![(i % 2) as f64, ((i / 2) % 2) as f64]).collect(),
        };
        let target: Vec<_> = frame.column(0);
        let c = MrmrConfig { k: 2, bins: 2, criterion: Criterion::Quotient, ..Default::default() };
        let result = select(&frame, &target, &c).unwrap();
        assert_eq!(result[0].name, "x");
        assert!(result.iter().all(|r| r.score.is_finite()));
    }
    #[test]
    fn rejects_invalid_inputs() {
        let frame = Frame { columns: vec!["x".into()], rows: vec![vec![1.0], vec![2.0]] };
        let c = MrmrConfig { k: 1, ..Default::default() };
        assert!(select(&frame, &[1.0], &c).is_err());
        assert!(select(&frame, &[1.0, f64::NAN], &c).is_err());
        assert!(select(&frame, &[1.0, 2.0], &(MrmrConfig { k: 2, ..c.clone() })).is_err());
        assert!(select(&frame, &[1.0, 2.0], &(MrmrConfig { epsilon: 0.0, ..c })).is_err());
    }
}
