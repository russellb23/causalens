use crate::{ Frame, Result, graph::Graph, stats::{ correlation, mean } };
use nalgebra::{ DMatrix, DVector };
use serde::{ Serialize, Deserialize };

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
/// Domain constraints for roots, leaves, forbidden links, and required links.
pub struct Knowledge {
    pub roots: Vec<String>,
    pub leaves: Vec<String>,
    pub forbids: Vec<(String, String)>,
    pub requires: Vec<(String, String)>,
}
/// Check domain constraints during graph discovery.
impl Knowledge {
    /// Check whether a directed link is allowed by domain constraints.
    fn allowed(&self, a: &str, b: &str) -> bool {
        a != b &&
            !self.leaves.iter().any(|n| n == a) &&
            !self.roots.iter().any(|n| n == b) &&
            !self.forbids.iter().any(|(x, y)| x == a && y == b)
    }
    /// Validate constraint node names and reject conflicting required links.
    fn validate(&self, names: &[String]) -> Result<()> {
        if
            self.roots
                .iter()
                .chain(&self.leaves)
                .any(|n| !names.contains(n)) ||
            self.forbids
                .iter()
                .chain(&self.requires)
                .any(|(a, b)| (!names.contains(a) || !names.contains(b) || a == b))
        {
            return Err("unknown or invalid knowledge node".into());
        }
        if self.requires.iter().any(|(a, b)| !self.allowed(a, b)) {
            return Err("conflicting knowledge".into());
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
/// Controls causal discovery tests, search limits, and domain constraints.
pub struct DiscoveryConfig {
    pub alpha: f64,
    pub max_conditioning: usize,
    pub max_degree: usize,
    pub penalty_discount: f64,
    pub lower_limit: f64,
    pub max_num_points: usize,
    pub orient_dag: bool,
    pub knowledge: Knowledge,
    pub n_sampling: usize,
    pub min_causal_effect: f64,
    pub seed: u64,
}
/// Construct default discovery parameters.
impl Default for DiscoveryConfig {
    /// Return the default discovery configuration.
    fn default() -> Self {
        Self {
            alpha: 0.01,
            max_conditioning: 2,
            max_degree: 5,
            penalty_discount: 1.0,
            lower_limit: 0.1,
            max_num_points: 5_000_000,
            orient_dag: true,
            knowledge: Knowledge::default(),
            n_sampling: 0,
            min_causal_effect: 0.01,
            seed: 0,
        }
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
/// Select the causal discovery algorithm.
pub enum Method {
    Pc,
    Ges,
    Fges,
    Lingam,
}
/// Validate discovery inputs and extract metric columns within the row limit.
fn columns(f: &Frame, c: &DiscoveryConfig) -> Result<Vec<Vec<f64>>> {
    f.validate()?;
    c.knowledge.validate(&f.columns)?;
    if
        f.columns.len() > 256 ||
        c.max_conditioning > 4 ||
        f.rows.len() < 4 ||
        c.max_num_points < 4 ||
        !(c.alpha > 0.0 && c.alpha < 1.0) ||
        !c.penalty_discount.is_finite() ||
        c.penalty_discount < 0.0 ||
        !c.lower_limit.is_finite()
    {
        return Err("invalid discovery configuration or insufficient data".into());
    }
    Ok(
        (0..f.columns.len())
            .map(|i|
                f.rows
                    .iter()
                    .take(c.max_num_points)
                    .map(|r| r[i])
                    .collect()
            )
            .collect()
    )
}
/// Remove the linear contribution of conditioning variables from a series.
fn residual(y: &[f64], z: &[&[f64]]) -> Vec<f64> {
    if z.is_empty() {
        let m = mean(y);
        return y
            .iter()
            .map(|v| v - m)
            .collect();
    }
    let x = DMatrix::from_fn(y.len(), z.len() + 1, |r, c| if c == 0 { 1.0 } else { z[c - 1][r] });
    let b = x
        .clone()
        .svd(true, true)
        .solve(&DVector::from_column_slice(y), 1e-10)
        .unwrap_or_else(|_| DVector::zeros(z.len() + 1));
    (0..y.len())
        .map(
            |r|
                y[r] -
                b[0] -
                z
                    .iter()
                    .enumerate()
                    .map(|(i, v)| b[i + 1] * v[r])
                    .sum::<f64>()
        )
        .collect()
}
/// Compute correlation between residuals after conditioning.
fn partial(x: &[f64], y: &[f64], z: &[&[f64]]) -> f64 {
    correlation(&residual(x, z), &residual(y, z))
}
/// Estimate a two-sided independence p-value using Fisher's transform.
fn fisher_p(r: f64, n: usize, k: usize) -> f64 {
    if n <= k + 3 {
        return 1.0;
    }
    let z =
        r
            .abs()
            .min(1.0 - 1e-15)
            .atanh() * ((n - k - 3) as f64).sqrt();
    (1.0 - statrs::function::erf::erf(z / std::f64::consts::SQRT_2)).clamp(0.0, 1.0)
}
/// Visit index combinations until the callback returns true.
fn combinations(n: usize, k: usize, mut visit: impl FnMut(&[usize]) -> bool) -> bool {
    /// Recursively enumerate index combinations.
    fn rec(
        n: usize,
        k: usize,
        start: usize,
        v: &mut Vec<usize>,
        f: &mut impl FnMut(&[usize]) -> bool
    ) -> bool {
        if v.len() == k {
            return f(v);
        }
        for i in start..n {
            v.push(i);
            if rec(n, k, i + 1, v, f) {
                return true;
            }
            v.pop();
        }
        false
    }
    rec(n, k, 0, &mut Vec::new(), &mut visit)
}
/// Check whether a directed path connects two nodes.
fn reaches(adj: &[Vec<bool>], start: usize, end: usize) -> bool {
    let mut stack = vec![start];
    let mut seen = vec![false;adj.len()];
    while let Some(i) = stack.pop() {
        if i == end {
            return true;
        }
        if seen[i] {
            continue;
        }
        seen[i] = true;
        for j in 0..adj.len() {
            if adj[i][j] {
                stack.push(j);
            }
        }
    }
    false
}
/// Convert a boolean adjacency matrix into a named graph.
fn make_graph(names: &[String], a: &[Vec<bool>]) -> Graph {
    let mut edges = vec![];
    for i in 0..a.len() {
        for j in 0..a.len() {
            if a[i][j] {
                edges.push((names[i].clone(), names[j].clone()));
            }
        }
    }
    Graph { nodes: names.to_vec(), edges }
}
/// Orient a skeleton using colliders and domain constraints.
fn orient(
    names: &[String],
    s: &[Vec<bool>],
    sep: &[Vec<Vec<usize>>],
    c: &DiscoveryConfig
) -> Result<Graph> {
    let n = names.len();
    let mut a = vec![vec![false;n];n];
    let mut und = s.to_vec();
    let mut direct = |i: usize, j: usize| {
        a[i][j] = true;
        und[i][j] = false;
        und[j][i] = false;
    };
    for i in 0..n {
        for j in 0..n {
            if
                s[i][j] &&
                !c.knowledge.allowed(&names[j], &names[i]) &&
                c.knowledge.allowed(&names[i], &names[j])
            {
                direct(i, j);
            }
        }
    }
    for (x, y) in &c.knowledge.requires {
        let i = names
            .iter()
            .position(|v| v == x)
            .unwrap();
        let j = names
            .iter()
            .position(|v| v == y)
            .unwrap();
        direct(i, j);
    }
    for mid in 0..n {
        for i in 0..n {
            for j in i + 1..n {
                if
                    i != mid &&
                    j != mid &&
                    s[i][mid] &&
                    s[j][mid] &&
                    !s[i][j] &&
                    !sep[i][j].contains(&mid) &&
                    und[i][mid] &&
                    und[j][mid] &&
                    c.knowledge.allowed(&names[i], &names[mid]) &&
                    c.knowledge.allowed(&names[j], &names[mid])
                {
                    a[i][mid] = true;
                    a[j][mid] = true;
                    und[i][mid] = false;
                    und[mid][i] = false;
                    und[j][mid] = false;
                    und[mid][j] = false;
                }
            }
        }
    }
    for i in 0..n {
        for j in 0..n {
            if und[i][j] && c.knowledge.allowed(&names[i], &names[j]) {
                a[i][j] = true;
            }
        }
    }
    let g = make_graph(names, &a);
    if c.orient_dag {
        let dag = crate::graph::pdag_to_dag(&g)?;
        if dag.edges.iter().any(|(u, v)| !c.knowledge.allowed(u, v)) {
            return Err("DAG extension conflicts with domain knowledge".into());
        }
        Ok(dag)
    } else {
        Ok(g)
    }
}
/// Stable skeleton discovery with Gaussian partial-correlation tests and collider orientation.
/// Discover a causal graph using stable PC skeleton discovery.
pub fn pc(frame: &Frame, c: &DiscoveryConfig) -> Result<Graph> {
    let x = columns(frame, c)?;
    let n = x.len();
    let mut s = vec![vec![true;n];n];
    let mut sep = vec![vec![Vec::new();n];n];
    for i in 0..n {
        s[i][i] = false;
    }
    for k in 0..=c.max_conditioning.min(n.saturating_sub(2)) {
        let old = s.clone();
        for i in 0..n {
            for j in i + 1..n {
                if !old[i][j] {
                    continue;
                }
                let neigh: Vec<_> = (0..n).filter(|&t| t != j && old[i][t]).collect();
                if neigh.len() < k {
                    continue;
                }
                let mut found = vec![];
                let independent = combinations(neigh.len(), k, |idx| {
                    let z: Vec<&[f64]> = idx
                        .iter()
                        .map(|&v| x[neigh[v]].as_slice())
                        .collect();
                    let p = fisher_p(partial(&x[i], &x[j], &z), x[i].len(), k);
                    if p > c.alpha {
                        found = idx
                            .iter()
                            .map(|&v| neigh[v])
                            .collect();
                        true
                    } else {
                        false
                    }
                });
                if independent {
                    s[i][j] = false;
                    s[j][i] = false;
                    sep[i][j] = found.clone();
                    sep[j][i] = found;
                }
            }
        }
    }
    orient(&frame.columns, &s, &sep, c)
}

/// Compute a penalized Gaussian regression score.
fn bic(y: &[f64], z: &[&[f64]], penalty: f64) -> f64 {
    let r = residual(y, z);
    let rss = r
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .max(1e-20);
    let n = y.len() as f64;
    -0.5 * n * (rss / n).ln() - 0.5 * penalty * ((z.len() + 1) as f64) * n.ln()
}
/// Greedy forward/backward DAG score search. This is a DAG-space alternative
/// to equivalence-class GES and FGES used by upstream PyRCA.
/// Search directed acyclic graphs using forward and backward BIC moves.
pub fn greedy_bic(frame: &Frame, c: &DiscoveryConfig) -> Result<Graph> {
    let x = columns(frame, c)?;
    let n = x.len();
    let mut a = vec![vec![false;n];n];
    let mut required = vec![vec![false;n];n];
    for (u, v) in &c.knowledge.requires {
        let i = frame.columns
            .iter()
            .position(|s| s == u)
            .unwrap();
        let j = frame.columns
            .iter()
            .position(|s| s == v)
            .unwrap();
        a[i][j] = true;
        required[i][j] = true;
    }
    make_graph(&frame.columns, &a).order()?;
    let score = |j: usize, m: &[Vec<bool>]| {
        let z: Vec<&[f64]> = (0..n)
            .filter(|&i| m[i][j])
            .map(|i| x[i].as_slice())
            .collect();
        bic(&x[j], &z, c.penalty_discount)
    };
    for add in [true, false] {
        loop {
            let mut best = 1e-9;
            let mut change = None;
            for i in 0..n {
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    if add {
                        if
                            a[i][j] ||
                            !c.knowledge.allowed(&frame.columns[i], &frame.columns[j]) ||
                            (0..n).filter(|&k| a[k][j]).count() >= c.max_degree ||
                            reaches(&a, j, i)
                        {
                            continue;
                        }
                    } else if !a[i][j] || required[i][j] {
                        continue;
                    }
                    let before = score(j, &a);
                    a[i][j] = add;
                    let gain = score(j, &a) - before;
                    a[i][j] = !add;
                    if gain > best {
                        best = gain;
                        change = Some((i, j));
                    }
                }
            }
            if let Some((i, j)) = change {
                a[i][j] = add;
            } else {
                break;
            }
        }
    }
    Ok(make_graph(&frame.columns, &a))
}
/// Estimate a non-Gaussian entropy contrast.
fn entropy(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let logcosh =
        x
            .iter()
            .map(|v| v.abs() + (1.0 + (-2.0 * v.abs()).exp()).ln() - std::f64::consts::LN_2)
            .sum::<f64>() / n;
    let tail =
        x
            .iter()
            .map(|v| v * ((-v * v) / 2.0).exp())
            .sum::<f64>() / n;
    0.5 * (1.0 + (2.0 * std::f64::consts::PI).ln()) -
        79.047 * (logcosh - 0.37457).powi(2) -
        7.4129 * tail.powi(2)
}
/// Center and scale a series to unit variance when possible.
fn standardized(x: &[f64]) -> Vec<f64> {
    let m = mean(x);
    let sd = crate::stats::variance(x).sqrt().max(1e-12);
    x.iter()
        .map(|v| (v - m) / sd)
        .collect()
}
/// DirectLiNGAM-style ordering using a non-Gaussian entropy contrast.
/// Estimate a direct causal ordering and fit linear coefficients.
fn lingam_once(frame: &Frame, c: &DiscoveryConfig) -> Result<Graph> {
    let x = columns(frame, c)?;
    let n = x.len();
    let mut work = x.clone();
    let mut remaining: Vec<_> = (0..n).collect();
    let mut order = vec![];
    while !remaining.is_empty() {
        let mut best = (f64::INFINITY, remaining[0]);
        for &i in &remaining {
            let mut score = 0.0;
            for &j in &remaining {
                if i != j {
                    let xi = standardized(&work[i]);
                    let xj = standardized(&work[j]);
                    let rij = standardized(&residual(&xj, &[&xi]));
                    let rji = standardized(&residual(&xi, &[&xj]));
                    let diff = entropy(&xj) + entropy(&rji) - entropy(&xi) - entropy(&rij);
                    score += diff.min(0.0).powi(2);
                }
            }
            if score < best.0 {
                best = (score, i);
            }
        }
        let i = best.1;
        order.push(i);
        remaining.retain(|&j| j != i);
        for &j in &remaining {
            work[j] = residual(&work[j], &[&work[i]]);
        }
    }
    let mut a = vec![vec![false;n];n];
    for pos in 0..n {
        let j = order[pos];
        let p = &order[..pos];
        if p.is_empty() {
            continue;
        }
        let design = DMatrix::from_fn(x[j].len(), p.len() + 1, |r, k| (
            if k == 0 {
                1.0
            } else {
                x[p[k - 1]][r]
            }
        ));
        let beta = design
            .svd(true, true)
            .solve(&DVector::from_column_slice(&x[j]), 1e-10)
            .unwrap_or_else(|_| DVector::zeros(p.len() + 1));
        for (k, &i) in p.iter().enumerate() {
            if
                beta[k + 1].abs() >= c.lower_limit &&
                c.knowledge.allowed(&frame.columns[i], &frame.columns[j])
            {
                a[i][j] = true;
            }
        }
    }
    for (u, v) in &c.knowledge.requires {
        let i = frame.columns
            .iter()
            .position(|s| s == u)
            .unwrap();
        let j = frame.columns
            .iter()
            .position(|s| s == v)
            .unwrap();
        if reaches(&a, j, i) {
            return Err("required link conflicts with learned order".into());
        }
        a[i][j] = true;
    }
    Ok(make_graph(&frame.columns, &a))
}
/// DirectLiNGAM-style discovery, optionally with bootstrap edge frequencies.
/// Run direct LiNGAM-style discovery with optional bootstrap edge frequencies.
pub fn lingam(frame: &Frame, c: &DiscoveryConfig) -> Result<Graph> {
    if c.n_sampling == 0 {
        return lingam_once(frame, c);
    }
    use rand::{ Rng, SeedableRng };
    use rand_chacha::ChaCha8Rng;
    if
        c.n_sampling > 1000 ||
        !(0.0..=1.0).contains(&c.lower_limit) ||
        !c.min_causal_effect.is_finite() ||
        c.min_causal_effect < 0.0
    {
        return Err("invalid bootstrap configuration".into());
    }
    columns(frame, c)?;
    let n = frame.columns.len();
    let count = frame.rows.len().min(c.max_num_points);
    let mut hits = vec![vec![0usize;n];n];
    let mut rng = ChaCha8Rng::seed_from_u64(c.seed);
    let mut cfg = c.clone();
    cfg.lower_limit = c.min_causal_effect;
    cfg.n_sampling = 0;
    for _ in 0..c.n_sampling {
        let sample = Frame {
            columns: frame.columns.clone(),
            rows: (0..count).map(|_| frame.rows[rng.gen_range(0..count)].clone()).collect(),
        };
        let adj = lingam_once(&sample, &cfg)?.adjacency()?;
        for i in 0..n {
            for j in 0..n {
                hits[i][j] += adj[i][j] as usize;
            }
        }
    }
    let adj: Vec<Vec<bool>> = hits
        .iter()
        .map(|r|
            r
                .iter()
                .map(|&v| v > 0 && (v as f64) / (c.n_sampling as f64) >= c.lower_limit)
                .collect()
        )
        .collect();
    let g = Graph::from_adjacency(frame.columns.clone(), &adj)?;
    g.order()?;
    Ok(g)
}
/// Dispatch to the selected causal discovery method.
pub fn discover(frame: &Frame, c: &DiscoveryConfig, method: Method) -> Result<Graph> {
    match method {
        Method::Pc => pc(frame, c),
        Method::Ges | Method::Fges => equivalence_search(frame, c),
        Method::Lingam => lingam(frame, c),
    }
}

// A bounded equivalence-class search. Covered edge reversals enumerate the DAGs
// in a Markov equivalence class without assuming an arbitrary fixed ordering.
/// Encode parent sets as bit masks for small graphs.
fn key(a: &[Vec<bool>]) -> Vec<u64> {
    (0..a.len())
        .map(|j| (0..a.len()).filter(|&i| a[i][j]).fold(0, |m, i| m | (1u64 << i)))
        .collect()
}
/// Decode parent-set bit masks into an adjacency matrix.
fn from_key(k: &[u64]) -> Vec<Vec<bool>> {
    (0..k.len()).map(|i| (0..k.len()).map(|j| (k[j] & (1 << i)) != 0).collect()).collect()
}
/// Enumerate reachable Markov-equivalent DAGs within the search limit.
fn class_members(
    a: &[Vec<bool>],
    names: &[String],
    c: &DiscoveryConfig
) -> Result<Vec<Vec<Vec<bool>>>> {
    use std::collections::{ HashSet, VecDeque };
    let mut seen = HashSet::new();
    let first = key(a);
    seen.insert(first.clone());
    let mut q = VecDeque::from([first]);
    let mut out = vec![];
    while let Some(k) = q.pop_front() {
        let g = from_key(&k);
        for i in 0..g.len() {
            for j in 0..g.len() {
                if
                    !g[i][j] ||
                    !c.knowledge.allowed(&names[j], &names[i]) ||
                    c.knowledge.requires.iter().any(|(u, v)| u == &names[i] && v == &names[j])
                {
                    continue;
                }
                // An edge i -> j is covered iff Pa(j) = Pa(i) union {i}.
                if (0..g.len()).any(|p| p != i && g[p][j] != g[p][i]) {
                    continue;
                }
                let mut next = k.clone();
                next[j] &= !(1 << i);
                next[i] |= 1 << j;
                if seen.insert(next.clone()) {
                    if seen.len() > 4096 {
                        return Err("equivalence class exceeds 4096 DAGs".into());
                    }
                    q.push_back(next);
                }
            }
        }
        out.push(g);
    }
    Ok(out)
}
/// Forward/backward Gaussian BIC search over Markov equivalence classes.
/// The bounded implementation is intended for small metric graphs.
/// Search small equivalence classes using Gaussian BIC scores.
pub fn equivalence_search(frame: &Frame, c: &DiscoveryConfig) -> Result<Graph> {
    use std::collections::HashMap;
    let x = columns(frame, c)?;
    let n = x.len();
    if n > 8 {
        return Err(
            "equivalence search supports at most 8 metrics; use PC or greedy_bic for larger graphs".into()
        );
    }
    let mut a = vec![vec![false;n];n];
    let mut required = vec![vec![false;n];n];
    for (u, v) in &c.knowledge.requires {
        let i = frame.columns
            .iter()
            .position(|s| s == u)
            .unwrap();
        let j = frame.columns
            .iter()
            .position(|s| s == v)
            .unwrap();
        a[i][j] = true;
        required[i][j] = true;
    }
    make_graph(&frame.columns, &a).order()?;
    let mut cache: HashMap<(usize, u64), f64> = HashMap::new();
    let mut score = |g: &[Vec<bool>]| {
        let k = key(g);
        let mut total = 0.0;
        for j in 0..n {
            let s = *cache.entry((j, k[j])).or_insert_with(|| {
                let z: Vec<&[f64]> = (0..n)
                    .filter(|&i| g[i][j])
                    .map(|i| x[i].as_slice())
                    .collect();
                bic(&x[j], &z, c.penalty_discount)
            });
            total += s;
        }
        total
    };
    let mut current = score(&a);
    for add in [true, false] {
        loop {
            let members = class_members(&a, &frame.columns, c)?;
            let mut best = current + 1e-8;
            let mut winner = None;
            for g in members {
                for i in 0..n {
                    for j in 0..n {
                        if i == j {
                            continue;
                        }
                        if add {
                            if
                                g[i][j] ||
                                g[j][i] ||
                                !c.knowledge.allowed(&frame.columns[i], &frame.columns[j]) ||
                                (0..n).filter(|&k| g[k][j]).count() >= c.max_degree ||
                                reaches(&g, j, i)
                            {
                                continue;
                            }
                        } else if !g[i][j] || required[i][j] {
                            continue;
                        }
                        let mut candidate = g.clone();
                        candidate[i][j] = add;
                        let value = score(&candidate);
                        if value > best {
                            best = value;
                            winner = Some(candidate);
                        }
                    }
                }
            }
            if let Some(next) = winner {
                a = next;
                current = best;
            } else {
                break;
            }
        }
    }
    if c.orient_dag {
        return Ok(make_graph(&frame.columns, &a));
    }
    let members = class_members(&a, &frame.columns, c)?;
    let mut union = vec![vec![false;n];n];
    for g in members {
        for i in 0..n {
            for j in 0..n {
                union[i][j] |= g[i][j];
            }
        }
    }
    Ok(make_graph(&frame.columns, &union))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame() -> Frame {
        Frame {
            columns: vec!["x".into(), "y".into(), "z".into()],
            rows: (0..100)
                .map(|i| {
                    let x = ((i as f64) - 50.0) / 10.0;
                    let noise = ((((i * 17) % 13) as f64) - 6.0) / 10.0;
                    vec![x, 2.0 * x + noise, ((((i * 31) % 19) as f64) - 9.0) / 5.0]
                })
                .collect(),
        }
    }
    #[test]
    fn partial_correlation_and_combinations() {
        assert!(partial(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0], &[]) > 0.99);
        let mut count = 0;
        assert!(
            !combinations(4, 2, |_| {
                count += 1;
                false
            })
        );
        assert_eq!(count, 6);
        assert!(fisher_p(0.99, 100, 0) < 0.01);
    }
    #[test]
    fn discovery_methods_return_acyclic_graphs() {
        for method in [Method::Pc, Method::Ges, Method::Fges, Method::Lingam] {
            let graph = discover(&frame(), &DiscoveryConfig::default(), method).unwrap();
            assert_eq!(graph.nodes, frame().columns);
            assert!(graph.order().is_ok());
        }
    }
    #[test]
    fn required_and_forbidden_links() {
        let mut config = DiscoveryConfig::default();
        config.knowledge.requires.push(("x".into(), "y".into()));
        config.knowledge.forbids.push(("y".into(), "x".into()));
        let graph = pc(&frame(), &config).unwrap();
        assert!(graph.edges.contains(&("x".into(), "y".into())));
        config.knowledge.forbids.push(("x".into(), "y".into()));
        assert!(pc(&frame(), &config).is_err());
    }
    #[test]
    fn rejects_bad_configuration() {
        let config = DiscoveryConfig { alpha: 0.0, ..Default::default() };
        assert!(pc(&frame(), &config).is_err());
        let config = DiscoveryConfig { max_conditioning: 5, ..Default::default() };
        assert!(pc(&frame(), &config).is_err());
    }
}
