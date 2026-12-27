//! Localized, discretized conditional-independence root cause discovery.
use crate::{ Frame, Result, stats::quantile };
use rand::{ seq::SliceRandom, SeedableRng };
use rand_chacha::ChaCha8Rng;
use serde::{ Deserialize, Serialize };
use std::collections::{ BTreeMap, HashMap };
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
    /// Number of within-stratum permutations for sparse tables.
    #[serde(default = "default_permutations")]
    pub permutations: usize,
    /// Minimum expected cell count for the asymptotic test.
    #[serde(default = "default_expected")]
    pub min_expected: f64,
    /// Maximum fraction of active cells below min_expected.
    #[serde(default = "default_sparse_fraction")]
    pub max_sparse_fraction: f64,
    /// Maximum distinct conditional tests per run.
    #[serde(default = "default_test_limit")]
    pub max_ci_tests: usize,
}
fn default_permutations() -> usize {
    499
}
fn default_expected() -> f64 {
    5.0
}
fn default_sparse_fraction() -> f64 {
    0.2
}
fn default_test_limit() -> usize {
    10_000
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
            permutations: default_permutations(),
            min_expected: default_expected(),
            max_sparse_fraction: default_sparse_fraction(),
            max_ci_tests: default_test_limit(),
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
/// Conditional Pearson test with a stratified permutation fallback.
/// None means no within-stratum variation supports a test.
fn chi_p(
    rows: &[Vec<usize>],
    x: usize,
    y: usize,
    z: &[usize],
    bins: usize,
    c: &RcdConfig
) -> Option<f64> {
    struct Stratum {
        x: Vec<usize>,
        y: Vec<usize>,
        expected: Vec<f64>,
    }
    fn statistic(s: &Stratum, ys: &[usize], bins: usize) -> f64 {
        let mut cells = vec![0usize;bins*bins];
        for (&a, &b) in s.x.iter().zip(ys) {
            cells[a * bins + b] += 1;
        }
        cells
            .iter()
            .zip(&s.expected)
            .filter(|(_, e)| **e > 0.0)
            .map(|(&v, &e)| ((v as f64) - e).powi(2) / e)
            .sum()
    }
    let mut groups: BTreeMap<Vec<usize>, Vec<(usize, usize)>> = BTreeMap::new();
    for r in rows {
        groups
            .entry(
                z
                    .iter()
                    .map(|&i| r[i])
                    .collect()
            )
            .or_default()
            .push((r[x], r[y]));
    }
    let (mut df, mut small, mut active) = (0usize, 0usize, 0usize);
    let mut strata = vec![];
    let mut below_one = false;
    for pairs in groups.values() {
        let mut a = vec![0usize;bins];
        let mut b = vec![0usize;bins];
        for &(i, j) in pairs {
            a[i] += 1;
            b[j] += 1;
        }
        let na = a
            .iter()
            .filter(|&&v| v > 0)
            .count();
        let nb = b
            .iter()
            .filter(|&&v| v > 0)
            .count();
        if na < 2 || nb < 2 {
            continue;
        }
        df += (na - 1) * (nb - 1);
        let mut expected = vec![0.;bins*bins];
        for i in 0..bins {
            for j in 0..bins {
                if a[i] == 0 || b[j] == 0 {
                    continue;
                }
                let e = ((a[i] as f64) * (b[j] as f64)) / (pairs.len() as f64);
                expected[i * bins + j] = e;
                active += 1;
                if e < c.min_expected {
                    small += 1;
                }
                if e < 1.0 {
                    below_one = true;
                }
            }
        }
        strata.push(Stratum {
            x: pairs
                .iter()
                .map(|p| p.0)
                .collect(),
            y: pairs
                .iter()
                .map(|p| p.1)
                .collect(),
            expected,
        });
    }
    if df == 0 {
        return None;
    }
    let observed: f64 = strata
        .iter()
        .map(|s| statistic(s, &s.y, bins))
        .sum();
    if !below_one && (small as f64) / (active as f64) <= c.max_sparse_fraction {
        return ChiSquared::new(df as f64)
            .ok()
            .map(|d| d.sf(observed).clamp(0.0, 1.0));
    }
    // Permute Y within each Z stratum, preserving both marginal counts.
    let mut seed =
        c.seed ^
        (x.min(y) as u64).wrapping_mul(0x9e3779b97f4a7c15) ^
        (x.max(y) as u64).rotate_left(23);
    for &v in z {
        seed = seed.rotate_left(11) ^ (v as u64).wrapping_add(0x517cc1b727220a95);
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut exceed = 0usize;
    for _ in 0..c.permutations {
        let mut value = 0.0;
        for s in &strata {
            let mut ys = s.y.clone();
            ys.shuffle(&mut rng);
            value += statistic(s, &ys, bins);
        }
        if value >= observed - 1e-10 {
            exceed += 1;
        }
    }
    Some(((exceed + 1) as f64) / ((c.permutations + 1) as f64))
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

/// Cache tests across alpha levels and enforce the configured work budget.
struct Tests<'a> {
    rows: &'a [Vec<usize>],
    config: &'a RcdConfig,
    cache: HashMap<(usize, usize, Vec<usize>), Option<f64>>,
    exhausted: bool,
}
impl Tests<'_> {
    fn p(&mut self, x: usize, y: usize, z: &[usize]) -> Option<f64> {
        let mut z = z.to_vec();
        z.sort_unstable();
        z.dedup();
        let key = (x.min(y), x.max(y), z);
        if let Some(p) = self.cache.get(&key) {
            return *p;
        }
        if self.cache.len() >= self.config.max_ci_tests {
            self.exhausted = true;
            return None;
        }
        let p = chi_p(self.rows, key.0, key.1, &key.2, self.config.bins, self.config);
        self.cache.insert(key, p);
        p
    }
}
/// Returns candidate metrics associated with the incident indicator.
/// Rank candidate metrics associated with the incident indicator.
pub fn find_root_causes(normal: &Frame, abnormal: &Frame, c: &RcdConfig) -> Result<Vec<String>> {
    normal.compatible(abnormal)?;
    if
        c.gamma < 2 ||
        c.gamma > 256 ||
        c.bins < 2 ||
        c.bins > 64 ||
        c.max_conditioning > 8 ||
        c.start_alpha <= 0.0 ||
        c.permutations == 0 ||
        c.permutations > 100_000 ||
        c.max_ci_tests == 0 ||
        !c.min_expected.is_finite() ||
        c.min_expected <= 0.0 ||
        !c.max_sparse_fraction.is_finite() ||
        !(0.0..=1.0).contains(&c.max_sparse_fraction) ||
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
    let mut tests = Tests { rows: &rows, config: c, cache: HashMap::new(), exhausted: false };
    let select = |ids: &[usize], tests: &mut Tests<'_>| -> Vec<(usize, f64)> {
        let mut candidates = ids.to_vec();
        let mut last = vec![];
        for level in 0..=1000 {
            let alpha = c.start_alpha + (level as f64) * c.alpha_step;
            if alpha >= c.alpha_limit || !alpha.is_finite() {
                break;
            }
            if tests.exhausted {
                break;
            }
            let mut current = vec![];
            for &i in &candidates {
                let Some(p) = tests.p(i, n, &[]) else {
                    continue;
                };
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
                            tests.exhausted || tests.p(i, n, &z).is_some_and(|p| p > alpha)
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
                select(chunk, &mut tests)
                    .into_iter()
                    .map(|x| x.0)
            );
        }
        ids = next;
        if tests.exhausted {
            return Err("RCD conditional test budget exceeded".into());
        }
        if ids.len() <= c.gamma || ids.len() >= old {
            break;
        }
    }
    if ids.is_empty() {
        return Ok(vec![]);
    }
    let mut result = select(&ids, &mut tests);
    if tests.exhausted {
        return Err("RCD conditional test budget exceeded".into());
    }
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
                        tests.exhausted || tests.p(i, n, &z).is_some_and(|p| p > c.start_alpha)
                    })
                )
            )
        });
    }
    if tests.exhausted {
        return Err("RCD conditional test budget exceeded".into());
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
        let config = RcdConfig { bins: 2, ..Default::default() };
        assert!(chi_p(&rows, 0, 1, &[], 2, &config).unwrap() < 0.001);
        let independent: Vec<_> = (0..100).map(|i| vec![i % 2, (i / 2) % 2]).collect();
        assert!(chi_p(&independent, 0, 1, &[], 2, &config).unwrap() > 0.99);
    }
    #[test]
    fn sparse_tables_use_reproducible_permutations() {
        let rows = vec![vec![0, 0], vec![0, 0], vec![1, 1], vec![1, 1]];
        let config = RcdConfig { bins: 2, permutations: 199, ..Default::default() };
        let p = chi_p(&rows, 0, 1, &[], 2, &config).unwrap();
        assert!(p > 0.0 && p <= 1.0);
        assert_eq!(Some(p), chi_p(&rows, 0, 1, &[], 2, &config));
    }
    #[test]
    fn constant_strata_are_inconclusive() {
        let rows = vec![vec![0, 0, 0], vec![1, 1, 1]];
        assert!(chi_p(&rows, 0, 1, &[2], 2, &RcdConfig::default()).is_none());
    }
    #[test]
    fn test_budget_is_enforced() {
        let rows = vec![vec![0, 0, 0], vec![1, 1, 1]];
        let config = RcdConfig { bins: 2, max_ci_tests: 1, ..Default::default() };
        let mut tests = Tests {
            rows: &rows,
            config: &config,
            cache: HashMap::new(),
            exhausted: false,
        };
        tests.p(0, 1, &[]);
        tests.p(1, 0, &[]);
        assert!(!tests.exhausted);
        tests.p(0, 2, &[]);
        assert!(tests.exhausted);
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
