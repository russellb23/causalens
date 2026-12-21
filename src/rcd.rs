//! Localized, discretized conditional-independence root cause discovery.
use crate::{ Frame, Result, stats::quantile };
use rand::{ seq::SliceRandom, SeedableRng };
use rand_chacha::ChaCha8Rng;
use serde::{ Deserialize, Serialize };
use std::collections::HashMap;
use statrs::distribution::{ ChiSquared, ContinuousCDF };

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
        }
    }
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
/// Uses quantile bins and bounded conditioning, unlike upstream k-means bins.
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
    let cuts: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let v: Vec<_> = normal.rows
                .iter()
                .chain(&abnormal.rows)
                .map(|r| r[i])
                .collect();
            (1..c.bins).map(|b| quantile(&v, (b as f64) / (c.bins as f64))).collect()
        })
        .collect();
    for (flag, f) in [
        (0, &normal.rows),
        (1, &abnormal.rows),
    ] {
        for r in f {
            let mut v: Vec<_> = (0..n).map(|i| cuts[i].partition_point(|&x| r[i] > x)).collect();
            v.push(flag);
            rows.push(v);
        }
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
