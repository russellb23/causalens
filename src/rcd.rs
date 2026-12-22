//! Localized, discretized conditional-independence root cause discovery.
use crate::{ Frame, Result, stats::quantile };
use rand::{ seq::SliceRandom, SeedableRng };
use rand_chacha::ChaCha8Rng;
use serde::{ Deserialize, Serialize };
use std::collections::HashMap;
use statrs::distribution::{ ChiSquared, ContinuousCDF };

/// Strategy used to discretize each metric before conditional independence tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinStrategy {
    /// Split at empirical quantiles.
    #[default]
    Quantile,
    /// Assign values to the nearest one-dimensional k-means centroid.
    KMeans,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
/// Controls localized root-cause discovery, discretization, and significance thresholds.
pub struct RcdConfig {
    pub start_alpha: f64,
    pub alpha_step: f64,
    pub alpha_limit: f64,
    pub localized: bool,
    pub gamma: usize,
    pub bins: usize,
    pub k: usize,
    pub max_conditioning: usize,
    pub seed: u64,
    /// Discretization strategy. Defaults to quantiles for existing configurations.
    #[serde(default)]
    pub bin_strategy: BinStrategy,
}
/// Construct default root-cause discovery parameters.
impl Default for RcdConfig {
    /// Return the default RCD configuration.
    fn default() -> Self {
        Self {
            start_alpha: 0.01,
            alpha_step: 0.1,
            alpha_limit: 1.0,
            localized: true,
            gamma: 5,
            bins: 5,
            k: 3,
            max_conditioning: 2,
            seed: 0,
            bin_strategy: BinStrategy::Quantile,
        }
    }
}

/// Fit deterministic one-dimensional Lloyd k-means. Duplicate centers are
/// collapsed, so constant metrics use a single bin even when more are requested.
fn kmeans_centers(values: &[f64], bins: usize) -> Vec<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.dedup_by(|a, b| *a == *b);
    let k = bins.min(sorted.len());
    if k == 0 {
        return vec![];
    }
    if k == 1 {
        return vec![
            values
                .iter()
                .map(|v| v / (values.len() as f64))
                .sum()
        ];
    }
    // Seed from distinct order statistics, including both endpoints.
    let mut centers: Vec<_> = (0..k).map(|i| sorted[(i * (sorted.len() - 1)) / (k - 1)]).collect();
    for _ in 0..100 {
        let mut means = vec![0.;k];
        let mut counts = vec![0usize;k];
        for &v in values {
            let index = nearest_center(v, &centers);
            counts[index] += 1;
            // Incremental means avoid summing large values directly.
            let count = counts[index] as f64;
            means[index] = means[index] * ((count - 1.0) / count) + v / count;
        }
        let mut next: Vec<_> = (0..k)
            .filter(|&i| counts[i] > 0)
            .map(|i| means[i])
            .collect();
        next.sort_by(f64::total_cmp);
        next.dedup_by(|a, b| *a == *b);
        let converged =
            next.len() == centers.len() &&
            next
                .iter()
                .zip(&centers)
                .all(|(a, b)| (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs())));
        centers = next;
        if converged {
            break;
        }
    }
    centers
}

/// Find the closest sorted centroid, breaking ties toward the lower bin.
fn nearest_center(value: f64, centers: &[f64]) -> usize {
    let mut lo = 0;
    let mut hi = centers.len().saturating_sub(1);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let boundary = centers[mid] * 0.5 + centers[mid + 1] * 0.5;
        if value <= boundary {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}
/// Compute a conditional chi-square independence p-value for discretized data.
fn chi_p(rows: &[Vec<usize>], x: usize, y: usize, z: &[usize], bins: usize) -> f64 {
    let mut groups: HashMap<Vec<usize>, Vec<usize>> = HashMap::new();
    for r in rows {
        let key = z
            .iter()
            .map(|&i| r[i])
            .collect();
        groups.entry(key).or_insert_with(|| vec![0;bins*bins])[r[x] * bins + r[y]] += 1;
    }
    let (mut chi, mut df) = (0.0, 0usize);
    for cells in groups.values() {
        let mut a = vec![0usize;bins];
        let mut b = vec![0usize;bins];
        for i in 0..bins {
            for j in 0..bins {
                a[i] += cells[i * bins + j];
                b[j] += cells[i * bins + j];
            }
        }
        let total = a.iter().sum::<usize>();
        if total == 0 {
            continue;
        }
        df +=
            a
                .iter()
                .filter(|&&v| v > 0)
                .count()
                .saturating_sub(1) *
            b
                .iter()
                .filter(|&&v| v > 0)
                .count()
                .saturating_sub(1);
        for i in 0..bins {
            for j in 0..bins {
                let expected = ((a[i] as f64) * (b[j] as f64)) / (total as f64);
                if expected > 0.0 {
                    chi += ((cells[i * bins + j] as f64) - expected).powi(2) / expected;
                }
            }
        }
    }
    if df == 0 {
        return 1.0;
    }
    ChiSquared::new(df as f64)
        .map(|d| (1.0 - d.cdf(chi)).clamp(0.0, 1.0))
        .unwrap_or(1.0)
}
/// Enumerate conditioning sets until a test succeeds.
fn test_sets(
    n: usize,
    k: usize,
    start: usize,
    cur: &mut Vec<usize>,
    f: &mut impl FnMut(&[usize]) -> bool
) -> bool {
    if cur.len() == k {
        return f(cur);
    }
    for i in start..n {
        cur.push(i);
        if test_sets(n, k, i + 1, cur, f) {
            return true;
        }
        cur.pop();
    }
    false
}
/// Returns candidate metrics associated with the incident indicator.
/// Rank candidate metrics associated with the incident indicator.
pub fn find_root_causes(normal: &Frame, abnormal: &Frame, c: &RcdConfig) -> Result<Vec<String>> {
    normal.compatible(abnormal)?;
    if
        c.gamma < 2 ||
        c.gamma > 32 ||
        c.bins < 2 ||
        c.bins > 32 ||
        c.max_conditioning > 3 ||
        c.start_alpha <= 0.0 ||
        c.alpha_step <= 0.0 ||
        c.alpha_limit > 1.0 ||
        c.start_alpha >= c.alpha_limit ||
        !c.start_alpha.is_finite() ||
        !c.alpha_limit.is_finite() ||
        !c.alpha_step.is_finite() ||
        (c.alpha_limit - c.start_alpha) / c.alpha_step > 1000.0
    {
        return Err("invalid RCD configuration".into());
    }
    let n = normal.columns.len();
    let mut rng = ChaCha8Rng::seed_from_u64(c.seed);
    let mut rows = Vec::with_capacity(normal.rows.len() + abnormal.rows.len());
    let mut discretized = vec![vec![0usize;n];normal.rows.len()+abnormal.rows.len()];
    for i in 0..n {
        let v: Vec<_> = normal.rows
            .iter()
            .chain(&abnormal.rows)
            .map(|r| r[i])
            .collect();
        match c.bin_strategy {
            BinStrategy::Quantile => {
                let cuts: Vec<_> = (1..c.bins)
                    .map(|b| quantile(&v, (b as f64) / (c.bins as f64)))
                    .collect();
                for (row, &value) in discretized.iter_mut().zip(&v) {
                    row[i] = cuts.partition_point(|&cut| value > cut);
                }
            }
            BinStrategy::KMeans => {
                let centers = kmeans_centers(&v, c.bins);
                for (row, &value) in discretized.iter_mut().zip(&v) {
                    row[i] = nearest_center(value, &centers);
                }
            }
        }
    }
    for (i, mut row) in discretized.into_iter().enumerate() {
        row.push(usize::from(i >= normal.rows.len()));
        rows.push(row);
    }
    let bins = c.bins;
    let select = |ids: &[usize]| -> Vec<(usize, f64)> {
        let mut candidates = ids.to_vec();
        let mut last = vec![];
        let mut alpha = c.start_alpha;
        while alpha < c.alpha_limit && alpha.is_finite() {
            let mut current = vec![];
            for &i in &candidates {
                let p = chi_p(&rows, i, n, &[], bins);
                let others: Vec<_> = candidates
                    .iter()
                    .copied()
                    .filter(|&j| j != i)
                    .collect();
                let mut separated = p > alpha;
                for k in 1..=c.max_conditioning.min(others.len()) {
                    if separated {
                        break;
                    }
                    separated = test_sets(
                        others.len(),
                        k,
                        0,
                        &mut vec![],
                        &mut (|idx| {
                            let z: Vec<_> = idx
                                .iter()
                                .map(|&j| others[j])
                                .collect();
                            chi_p(&rows, i, n, &z, bins) > alpha
                        })
                    );
                }
                if !separated {
                    current.push((i, p));
                }
            }
            if !current.is_empty() {
                last = current.clone();
            }
            alpha += c.alpha_step;
        }
        last.sort_by(|a, b| a.1.total_cmp(&b.1));
        last
    };
    let mut ids: Vec<_> = (0..n).collect();
    ids.shuffle(&mut rng);
    loop {
        let old = ids.len();
        let mut next = vec![];
        for chunk in ids.chunks(c.gamma) {
            next.extend(
                select(chunk)
                    .into_iter()
                    .map(|x| x.0)
            );
        }
        ids = next;
        if ids.len() <= c.gamma || ids.len() >= old {
            break;
        }
    }
    if ids.is_empty() {
        return Ok(vec![]);
    }
    let mut result = select(&ids);
    if !c.localized {
        // Global skeleton also conditions on all metric variables.
        result.retain(|&(i, _)| {
            let others: Vec<_> = (0..n).filter(|&j| j != i).collect();
            !(1..=c.max_conditioning.min(others.len())).any(|k|
                test_sets(
                    others.len(),
                    k,
                    0,
                    &mut vec![],
                    &mut (|idx| {
                        let z: Vec<_> = idx
                            .iter()
                            .map(|&j| others[j])
                            .collect();
                        chi_p(&rows, i, n, &z, bins) > c.start_alpha
                    })
                )
            )
        });
    }
    Ok(
        result
            .into_iter()
            .take(c.k)
            .map(|(i, _)| normal.columns[i].clone())
            .collect()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kmeans_separates_clusters_and_handles_constants() {
        let centers = kmeans_centers(&[0.0, 0.1, 0.2, 10.0, 10.1, 10.2], 2);
        assert_eq!(centers.len(), 2);
        assert!((centers[0] - 0.1).abs() < 1e-9);
        assert!((centers[1] - 10.1).abs() < 1e-9);
        assert_eq!(nearest_center(0.2, &centers), 0);
        assert_eq!(nearest_center(10.0, &centers), 1);
        assert_eq!(nearest_center(5.0, &[0.0, 10.0]), 0);
        let constant = kmeans_centers(&[4.0, 4.0, 4.0], 5);
        assert_eq!(constant.len(), 1);
        assert_eq!(nearest_center(4.0, &constant), 0);
    }
    #[test]
    fn both_strategies_run_rcd() {
        let normal = Frame {
            columns: vec!["cpu".into()],
            rows: (0..50).map(|i| vec![(i % 5) as f64]).collect(),
        };
        let incident = Frame {
            columns: normal.columns.clone(),
            rows: (0..50).map(|i| vec![10.0 + ((i % 5) as f64)]).collect(),
        };
        for strategy in [BinStrategy::Quantile, BinStrategy::KMeans] {
            let config = RcdConfig { bins: 2, bin_strategy: strategy, ..Default::default() };
            assert_eq!(find_root_causes(&normal, &incident, &config).unwrap(), vec!["cpu"]);
        }
        assert_eq!(RcdConfig::default().bin_strategy, BinStrategy::Quantile);
    }
    #[test]
    fn json_strategy_is_optional_and_selectable() {
        let old: serde_json::Value = serde_json::to_value(RcdConfig::default()).unwrap();
        let mut config = old.as_object().unwrap().clone();
        config.remove("bin_strategy");
        let restored: RcdConfig = serde_json::from_value(config.clone().into()).unwrap();
        assert_eq!(restored.bin_strategy, BinStrategy::Quantile);
        config.insert("bin_strategy".into(), serde_json::json!("k_means"));
        let restored: RcdConfig = serde_json::from_value(config.into()).unwrap();
        assert_eq!(restored.bin_strategy, BinStrategy::KMeans);
    }
    #[test]
    fn chi_square_detects_dependence() {
        let rows: Vec<_> = (0..100).map(|i| vec![i % 2, i % 2]).collect();
        assert!(chi_p(&rows, 0, 1, &[], 2) < 0.001);
        let independent: Vec<_> = (0..100).map(|i| vec![i % 2, (i / 2) % 2]).collect();
        assert!(chi_p(&independent, 0, 1, &[], 2) > 0.99);
    }
    #[test]
    fn identifies_shift_and_rejects_invalid_config() {
        let normal = Frame {
            columns: vec!["cpu".into()],
            rows: (0..50).map(|i| vec![(i % 5) as f64]).collect(),
        };
        let incident = Frame {
            columns: normal.columns.clone(),
            rows: (0..50).map(|i| vec![10.0 + ((i % 5) as f64)]).collect(),
        };
        let config = RcdConfig { bins: 2, ..Default::default() };
        assert_eq!(find_root_causes(&normal, &incident, &config).unwrap(), vec!["cpu"]);
        let invalid = RcdConfig { alpha_step: 0.0, ..Default::default() };
        assert!(find_root_causes(&normal, &incident, &invalid).is_err());
    }
}
