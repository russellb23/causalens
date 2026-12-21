use crate::{ Frame, Result, graph::Graph, stats::{ mean, variance, correlation, quantile } };
use serde::{ Serialize, Deserialize };
use std::collections::BTreeMap;
use nalgebra::{ DMatrix, DVector };
use rand::{ Rng, SeedableRng };
use rand_chacha::ChaCha8Rng;

/// A ranked root-cause candidate with an optional causal path.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Cause {
    pub metric: String,
    pub score: f64,
    pub path: Option<Vec<String>>,
}
/// Sort candidates by descending score and keep the first k.
fn ranked(mut v: Vec<Cause>, k: usize) -> Vec<Cause> {
    v.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.metric.cmp(&b.metric)));
    v.truncate(k);
    v
}
/// Validate a probability strictly between zero and one.
fn check_prob(p: f64) -> Result<()> {
    if p > 0.0 && p < 1.0 { Ok(()) } else { Err("probability must be in (0,1)".into()) }
}

/// Parameters controlling epsilon diagnosis and bootstrap reproducibility.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpsilonConfig {
    pub alpha: f64,
    pub bootstrap_time: usize,
    pub root_cause_top_k: usize,
    pub seed: u64,
}
/// Construct the default epsilon diagnosis configuration.
impl Default for EpsilonConfig {
    /// Return the default configuration.
    fn default() -> Self {
        Self { alpha: 0.05, bootstrap_time: 200, root_cause_top_k: 3, seed: 0 }
    }
}
/// A trained correlation-based epsilon diagnosis model.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpsilonDiagnosis {
    pub config: EpsilonConfig,
    pub normal: Frame,
    pub thresholds: Vec<f64>,
}
/// Train and apply epsilon diagnosis to aligned metric windows.
impl EpsilonDiagnosis {
    /// Fit the model on normal observations using the supplied configuration.
    pub fn train(normal: Frame, config: EpsilonConfig) -> Result<Self> {
        normal.validate()?;
        check_prob(config.alpha)?;
        if normal.rows.len() < 3 || config.bootstrap_time == 0 {
            return Err("need >=3 rows and bootstrap_time > 0".into());
        }
        let n = normal.columns.len();
        let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
        let mut scores = vec![Vec::with_capacity(config.bootstrap_time);n];
        // Estimate each metric's null correlation against an independent resample.
        for _ in 0..config.bootstrap_time {
            for (i, values) in scores.iter_mut().enumerate() {
                let a: Vec<_> = (0..normal.rows.len())
                    .map(|_| normal.rows[rng.gen_range(0..normal.rows.len())][i])
                    .collect();
                let b: Vec<_> = (0..normal.rows.len())
                    .map(|_| normal.rows[rng.gen_range(0..normal.rows.len())][i])
                    .collect();
                values.push(correlation(&a, &b).powi(2));
            }
        }
        let thresholds = scores
            .iter()
            .map(|s| quantile(s, 1.0 - config.alpha))
            .collect();
        Ok(Self { config, normal, thresholds })
    }
    /// Rank candidate causes from an incident window.
    pub fn find_root_causes(&self, abnormal: &Frame) -> Result<Vec<Cause>> {
        self.normal.compatible(abnormal)?;
        if self.normal.rows.len() != abnormal.rows.len() {
            return Err("epsilon correlation requires equal row counts".into());
        }
        let mut out = vec![];
        for (i, name) in self.normal.columns.iter().enumerate() {
            let s = correlation(&self.normal.column(i), &abnormal.column(i)).powi(2);
            if s > self.thresholds[i] {
                out.push(Cause { metric: name.clone(), score: s, path: None });
            }
        }
        Ok(ranked(out, self.config.root_cause_top_k))
    }
}

/// Fit a linear regression and estimate its residual center and spread.
fn regression(frame: &Frame, target: usize, parents: &[usize]) -> (Vec<f64>, f64, f64) {
    let n = frame.rows.len();
    let p = parents.len() + 1;
    let x = DMatrix::from_fn(n, p, |r, c| if c == 0 { 1.0 } else { frame.rows[r][parents[c - 1]] });
    let y = DVector::from_iterator(
        n,
        frame.rows.iter().map(|r| r[target])
    );
    let beta = x
        .svd(true, true)
        .solve(&y, 1e-10)
        .unwrap_or_else(|_| DVector::zeros(p));
    let coeff = beta.as_slice().to_vec();
    let residual: Vec<_> = frame.rows
        .iter()
        .map(
            |r|
                r[target] -
                coeff[0] -
                parents
                    .iter()
                    .enumerate()
                    .map(|(j, &k)| coeff[j + 1] * r[k])
                    .sum::<f64>()
        )
        .collect();
    let m = mean(&residual);
    let sd = variance(&residual).sqrt();
    (coeff, m, if sd < 1e-12 { 1.0 } else { sd })
}
/// Evaluate a fitted regression residual for one observation.
fn residual(row: &[f64], i: usize, p: &[usize], b: &[f64]) -> f64 {
    row[i] -
        b[0] -
        p
            .iter()
            .enumerate()
            .map(|(j, &k)| b[j + 1] * row[k])
            .sum::<f64>()
}
#[derive(Clone, Debug, Serialize, Deserialize)]
/// Linear regression parameters and residual statistics for one metric.
pub struct RegressionNode {
    pub parents: Vec<usize>,
    pub coefficients: Vec<f64>,
    pub center: f64,
    pub spread: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
/// A trained regression-based hypothesis-testing model.
pub struct HypothesisTesting {
    pub graph: Graph,
    pub nodes: Vec<RegressionNode>,
    pub aggregator: String,
    pub top_k: usize,
}
/// Fit and score metric regressions on a causal graph.
impl HypothesisTesting {
    /// Fit per-node regressions on normal data for the supplied causal DAG.
    pub fn train(graph: Graph, normal: &Frame, aggregator: &str, top_k: usize) -> Result<Self> {
        graph.check_frame(normal)?;
        graph.order()?;
        if !matches!(aggregator, "max" | "min" | "sum") {
            return Err("aggregator must be max, min or sum".into());
        }
        let parents = graph.parents()?;
        let nodes = parents
            .into_iter()
            .enumerate()
            .map(|(i, p)| {
                let (coefficients, center, spread) = regression(normal, i, &p);
                RegressionNode { parents: p, coefficients, center, spread }
            })
            .collect();
        Ok(Self { graph, nodes, aggregator: aggregator.into(), top_k })
    }
    /// Score abnormal regression residuals and optionally adjust for descendants.
    pub fn find_root_causes(
        &self,
        abnormal: &Frame,
        adjustment: bool,
        target: Option<&str>
    ) -> Result<Vec<Cause>> {
        self.graph.check_frame(abnormal)?;
        let mut scores: Vec<f64> = self.nodes
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let v: Vec<_> = abnormal.rows
                    .iter()
                    .map(|r|
                        ((residual(r, i, &n.parents, &n.coefficients) - n.center) / n.spread).abs()
                    )
                    .collect();
                match self.aggregator.as_str() {
                    "min" => v.iter().copied().fold(f64::INFINITY, f64::min),
                    "sum" => v.iter().sum(),
                    _ => v.iter().copied().fold(0.0, f64::max),
                }
            })
            .collect();
        if adjustment {
            let children = self.graph.indexed()?;
            let base = scores.clone();
            for i in (0..scores.len()).rev() {
                if base[i] > 3.0 {
                    let mut stack = children[i].clone();
                    let mut seen = vec![false;scores.len()];
                    let mut best = 0f64;
                    while let Some(j) = stack.pop() {
                        if seen[j] {
                            continue;
                        }
                        seen[j] = true;
                        best = best.max(base[j]);
                        if base[j] < 3.0 {
                            stack.extend(&children[j]);
                        }
                    }
                    scores[i] += best;
                }
            }
        }
        let target_idx = target
            .map(|n|
                self.graph.nodes
                    .iter()
                    .position(|x| x == n)
                    .ok_or("unknown target")
            )
            .transpose()?;
        let mut out = vec![];
        for (i, &score) in scores.iter().enumerate() {
            out.push(Cause {
                metric: self.graph.nodes[i].clone(),
                score,
                path: match target_idx {
                    Some(j) => self.graph.shortest_path(i, j)?,
                    None => None,
                },
            });
        }
        Ok(ranked(out, self.top_k))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
/// Controls transition weighting, walk length, repeat count, and random seed.
pub struct WalkConfig {
    /// Use correlations conditioned on neighboring parent metrics.
    pub use_partial_corr: bool,
    pub rho: f64,
    pub num_steps: usize,
    pub num_repeats: usize,
    pub root_cause_top_k: usize,
    pub seed: u64,
}
/// Construct the default random-walk configuration.
impl Default for WalkConfig {
    /// Return the default configuration.
    fn default() -> Self {
        Self {
            use_partial_corr: false,
            rho: 0.1,
            num_steps: 10,
            num_repeats: 1000,
            root_cause_top_k: 5,
            seed: 0,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
/// Graph and configuration for correlation-weighted random-walk RCA.
pub struct RandomWalk {
    pub graph: Graph,
    pub config: WalkConfig,
}
/// Run random walks over the graph using incident observations.
impl RandomWalk {
    /// Rank upstream roots using weighted random walks from anomalous metrics.
    pub fn find_root_causes(&self, frame: &Frame, anomalies: &[String]) -> Result<Vec<Cause>> {
        self.graph.check_frame(frame)?;
        self.graph.order()?;
        let c = &self.config;
        if
            !c.rho.is_finite() ||
            c.rho < 0.0 ||
            c.num_steps == 0 ||
            c.num_repeats == 0 ||
            anomalies.is_empty()
        {
            return Err("invalid walk configuration or empty anomalies".into());
        }
        let n = frame.columns.len();
        let parents = self.graph.parents()?;
        let children = self.graph.indexed()?;
        let ids: Vec<_> = anomalies
            .iter()
            .map(|a|
                frame.columns
                    .iter()
                    .position(|x| x == a)
                    .ok_or_else(|| format!("unknown anomaly {a}"))
            )
            .collect::<Result<_>>()?;
        let cols: Vec<_> = (0..n).map(|i| frame.column(i)).collect();
        let mut weights = vec![vec![0.;n];ids.len()];
        for (a, &i) in ids.iter().enumerate() {
            for j in 0..n {
                weights[a][j] = if i == j {
                    1.0
                } else if children[i].contains(&j) {
                    0.0
                } else if c.use_partial_corr {
                    let mut z = parents[i].clone();
                    z.extend(&parents[j]);
                    z.sort_unstable();
                    z.dedup();
                    z.retain(|&k| k != i && k != j);
                    if z.is_empty() {
                        correlation(&cols[i], &cols[j]).abs()
                    } else {
                        let (bi, mi, si) = regression(frame, i, &z);
                        let (bj, mj, sj) = regression(frame, j, &z);
                        let x: Vec<_> = frame.rows
                            .iter()
                            .map(|r| (residual(r, i, &z, &bi) - mi) / si)
                            .collect();
                        let y: Vec<_> = frame.rows
                            .iter()
                            .map(|r| (residual(r, j, &z, &bj) - mj) / sj)
                            .collect();
                        correlation(&x, &y).abs()
                    }
                } else {
                    correlation(&cols[i], &cols[j]).abs()
                };
            }
        }
        let node_w: Vec<_> = (0..n)
            .map(|j|
                weights
                    .iter()
                    .map(|w| w[j])
                    .fold(0.0, f64::max)
            )
            .collect();
        let mut self_w = vec![0f64;n];
        for j in 0..n {
            if ids.contains(&j) {
                continue;
            }
            for w in &weights {
                let p = parents[j]
                    .iter()
                    .map(|&k| w[k])
                    .fold(0.0, f64::max);
                self_w[j] = self_w[j].max((w[j] - p).max(0.0));
            }
        }
        let transitions: Vec<Vec<(usize, f64)>> = (0..n)
            .map(|j| {
                let mut t = vec![];
                for &p in &parents[j] {
                    t.push((p, node_w[p]));
                }
                for &k in &children[j] {
                    t.push((k, node_w[k] * c.rho));
                }
                t.push((j, self_w[j]));
                // Store cumulative weights once for fast sampling.
                let mut sum = 0.0;
                for (_, w) in &mut t {
                    sum += *w;
                    *w = sum;
                }
                t
            })
            .collect();
        let mut counts = vec![0u64;n];
        let mut rng = ChaCha8Rng::seed_from_u64(c.seed);
        for &a in &ids {
            for _ in 0..c.num_repeats {
                let mut j = a;
                for _ in 0..c.num_steps {
                    let total = transitions[j].last().map_or(0.0, |x| x.1);
                    if total > 0.0 {
                        let r = rng.gen::<f64>() * total;
                        let pos = transitions[j].partition_point(|&(_, w)| w <= r);
                        if let Some(&(k, _)) = transitions[j].get(pos) {
                            j = k;
                        }
                    }
                    counts[j] += 1;
                }
            }
        }
        let total = counts.iter().sum::<u64>().max(1) as f64;
        let mut out = vec![];
        for j in 0..n {
            if parents[j].is_empty() {
                let mut path = None;
                for &a in &ids {
                    if let Some(p) = self.graph.shortest_path(j, a)? {
                        path = Some(p);
                        break;
                    }
                }
                out.push(Cause {
                    metric: frame.columns[j].clone(),
                    score: (counts[j] as f64) / total,
                    path,
                });
            }
        }
        Ok(ranked(out, c.root_cause_top_k))
    }
}

/// Binary conditional probability tables, indexed by parent bits in parent order.
#[derive(Clone, Debug, Serialize, Deserialize)]
/// A binary Bayesian network with conditional probability tables and optional latent causes.
pub struct BayesianNetwork {
    pub graph: Graph,
    pub parents: Vec<Vec<usize>>,
    pub probabilities: Vec<Vec<f64>>,
    pub top_k: usize,
    pub root_nodes: Vec<usize>,
}
#[derive(Clone, Copy, Debug)]
/// Choose posterior probability or evidence likelihood for ranking.
pub enum InferenceMode {
    Posterior,
    Likelihood,
}
/// Train, customize, and query the binary Bayesian network.
impl BayesianNetwork {
    /// Train from continuous metrics using a fitted statistical detector.
    /// Fit a detector on continuous training frames and train the binary network.
    pub fn train_from_frames(
        graph: Graph,
        frames: &[Frame],
        config: crate::stats::DetectorConfig,
        top_k: usize
    ) -> Result<Self> {
        let first = frames.first().ok_or("no training frames")?;
        graph.check_frame(first)?;
        let mut rows = vec![];
        for f in frames {
            first.compatible(f)?;
            rows.extend_from_slice(&f.rows);
        }
        let combined = Frame { columns: first.columns.clone(), rows };
        let detector = crate::stats::StatsDetector::train(&combined, config)?;
        let labels: Vec<Vec<bool>> = combined.rows
            .iter()
            .map(|r|
                r
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        let b = &detector.bounds[&combined.columns[i]];
                        v < b.lower || v > b.upper
                    })
                    .collect()
            )
            .collect();
        Self::train(graph, &labels, top_k)
    }
    /// Estimate binary conditional probability tables from labeled observations.
    pub fn train(graph: Graph, labels: &[Vec<bool>], top_k: usize) -> Result<Self> {
        graph.order()?;
        let parents = graph.parents()?;
        let n = parents.len();
        if
            n > 256 ||
            parents.iter().any(|p| p.len() > 16) ||
            labels.is_empty() ||
            labels.iter().any(|r| r.len() != n)
        {
            return Err("invalid binary data or network exceeds size limits".into());
        }
        let mut probabilities = vec![];
        for (i, p) in parents.iter().enumerate() {
            let size = 1usize << p.len();
            let mut hits = vec![0usize;size];
            let mut all = vec![0usize;size];
            for r in labels {
                let idx = p
                    .iter()
                    .enumerate()
                    .fold(0, |v, (b, &j)| v | ((r[j] as usize) << b));
                all[idx] += 1;
                hits[idx] += r[i] as usize;
            }
            let mut probs: Vec<_> = (0..size)
                .map(|j|
                    (if all[j] == 0 { 0.5 } else { (hits[j] as f64) / (all[j] as f64) }).clamp(
                        0.01,
                        0.99
                    )
                )
                .collect();
            if p.len() > 1 {
                for mask in 1..size {
                    for bit in 0..p.len() {
                        if (mask & (1 << bit)) != 0 {
                            probs[mask] = probs[mask].max(probs[mask ^ (1 << bit)] + 0.1).min(0.99);
                        }
                    }
                }
            }
            probabilities.push(probs);
        }
        Ok(Self { graph, parents, probabilities, top_k, root_nodes: vec![] })
    }
    /// Add a latent binary cause and its conditional effect on a metric.
    /// Probabilities are P(metric=0 | root=0) and P(metric=0 | root=1).
    /// Attach a named latent cause to a metric using conditional probabilities and a prior.
    pub fn add_root_cause(
        &mut self,
        name: &str,
        metric: &str,
        normal: f64,
        fault: f64,
        prior: f64
    ) -> Result<()> {
        if [normal, fault, prior].iter().any(|p| (!p.is_finite() || *p <= 0.0 || *p >= 1.0)) {
            return Err("probabilities must be in (0,1)".into());
        }
        let m = self.graph.nodes
            .iter()
            .position(|s| s == metric)
            .ok_or("unknown metric")?;
        if self.graph.nodes.iter().any(|s| s == name) {
            return Err("root name already exists".into());
        }
        if self.parents.len() >= 256 || self.parents[m].len() >= 16 {
            return Err("network size limit".into());
        }
        let i = self.parents.len();
        let size = self.probabilities[m].len();
        if size == 1 {
            self.probabilities[m] = vec![1.0 - normal, 1.0 - fault];
        } else {
            self.probabilities[m].extend(std::iter::repeat_n(1.0 - fault, size));
        }
        self.parents[m].push(i);
        self.parents.push(vec![]);
        self.probabilities.push(vec![prior]);
        self.graph.nodes.push(name.into());
        self.graph.edges.push((name.into(), metric.into()));
        self.root_nodes.push(i);
        Ok(())
    }
    /// Set the probability of an active metric for the specified active-parent combination.
    pub fn update_probability(
        &mut self,
        metric: &str,
        active_parents: &[String],
        prob: f64
    ) -> Result<()> {
        if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
            return Err("invalid probability".into());
        }
        let i = self.graph.nodes
            .iter()
            .position(|x| x == metric)
            .ok_or("unknown metric")?;
        let p = &self.parents[i];
        let mut mask = 0;
        for name in active_parents {
            let j = self.graph.nodes
                .iter()
                .position(|x| x == name)
                .ok_or("unknown parent")?;
            let bit = p
                .iter()
                .position(|&v| v == j)
                .ok_or("not a parent")?;
            mask |= 1 << bit;
        }
        self.probabilities[i][mask] = prob;
        Ok(())
    }
    /// Exact variable elimination with hard evidence and a bounded factor size.
    /// Compute the exact probability of a query variable given hard evidence by factor elimination.
    pub fn posterior(&self, query: usize, evidence: &BTreeMap<usize, bool>) -> Result<f64> {
        let n = self.parents.len();
        if query >= n || evidence.keys().any(|&i| i >= n) {
            return Err("invalid query".into());
        }
        if let Some(&v) = evidence.get(&query) {
            return Ok(v as u8 as f64);
        }
        let mut factors = vec![];
        for i in 0..n {
            let mut scope = self.parents[i].clone();
            scope.push(i);
            let vars: Vec<_> = scope
                .iter()
                .copied()
                .filter(|v| !evidence.contains_key(v))
                .collect();
            let mut values = Vec::with_capacity(1 << vars.len());
            for mask in 0..1usize << vars.len() {
                let value = |v: usize|
                    evidence
                        .get(&v)
                        .copied()
                        .unwrap_or_else(
                            ||
                                (mask &
                                    (1 <<
                                        vars
                                            .iter()
                                            .position(|&k| k == v)
                                            .unwrap())) != 0
                        );
                let idx = self.parents[i]
                    .iter()
                    .enumerate()
                    .fold(0, |a, (b, &p)| a | ((value(p) as usize) << b));
                let p = self.probabilities[i][idx];
                values.push(if value(i) { p } else { 1.0 - p });
            }
            factors.push(Factor { vars, values });
        }
        let mut free: Vec<_> = (0..n)
            .filter(|i| *i != query && !evidence.contains_key(i))
            .collect();
        while !free.is_empty() {
            // Min-neighborhood elimination keeps sparse networks inexpensive.
            let (pos, _) = free
                .iter()
                .enumerate()
                .map(|(p, &v)| {
                    let mut s = std::collections::HashSet::new();
                    for f in &factors {
                        if f.vars.contains(&v) {
                            s.extend(f.vars.iter().copied());
                        }
                    }
                    (p, s.len())
                })
                .min_by_key(|x| x.1)
                .unwrap();
            let v = free.swap_remove(pos);
            let mut selected = vec![];
            let mut rest = vec![];
            for f in factors {
                if f.vars.contains(&v) {
                    selected.push(f);
                } else {
                    rest.push(f);
                }
            }
            let product = Factor::multiply(&selected)?;
            rest.push(product.sum_out(v));
            factors = rest;
        }
        let f = Factor::multiply(&factors)?;
        let total: f64 = f.values.iter().sum();
        if total <= 0.0 || !total.is_finite() {
            return Err("impossible evidence".into());
        }
        Ok(f.values[1] / total)
    }
    /// Ranks graph roots by posterior probability given observed anomalous metrics.
    /// Rank latent causes using posterior inference.
    pub fn find_root_causes(&self, anomalies: &[String]) -> Result<Vec<Cause>> {
        self.find_root_causes_with_mode(anomalies, InferenceMode::Posterior)
    }
    /// Rank reachable latent causes using the selected inference mode.
    pub fn find_root_causes_with_mode(
        &self,
        anomalies: &[String],
        mode: InferenceMode
    ) -> Result<Vec<Cause>> {
        // Upstream introduces default latent causes for graph roots.
        if self.root_nodes.is_empty() {
            let mut model = self.clone();
            let roots: Vec<_> = (0..self.parents.len())
                .filter(|&i| self.parents[i].is_empty())
                .collect();
            for i in roots {
                let metric = self.graph.nodes[i].clone();
                model.add_root_cause(&format!("ROOT_{metric}"), &metric, 0.99, 0.01, 0.5)?;
            }
            return model.find_root_causes_with_mode(anomalies, mode);
        }
        let mut evidence = BTreeMap::new();
        for a in anomalies {
            let i = self.graph.nodes
                .iter()
                .position(|n| n == a)
                .ok_or_else(|| format!("unknown metric {a}"))?;
            evidence.insert(i, true);
        }
        if evidence.is_empty() {
            return Err("empty evidence".into());
        }
        let mut out = vec![];
        for &i in &self.root_nodes {
            if !evidence.contains_key(&i) {
                let path = evidence
                    .keys()
                    .find_map(|&j| self.graph.shortest_path(i, j).ok().flatten());
                if path.is_some() {
                    let score = match mode {
                        InferenceMode::Posterior => self.posterior(i, &evidence)?,
                        InferenceMode::Likelihood => self.likelihood(i, &evidence)?,
                    };
                    out.push(Cause { metric: self.graph.nodes[i].clone(), score, path });
                }
            }
        }
        Ok(ranked(out, self.top_k))
    }
    /// Probability of the observed evidence conditional on a candidate cause.
    /// Compute the probability of the evidence conditional on an active root cause.
    pub fn likelihood(&self, root: usize, evidence: &BTreeMap<usize, bool>) -> Result<f64> {
        if root >= self.parents.len() || evidence.contains_key(&root) {
            return Err("invalid root".into());
        }
        let mut given = BTreeMap::from([(root, true)]);
        let mut p = 1.0;
        for (&i, &v) in evidence {
            let q = self.posterior(i, &given)?;
            p *= if v { q } else { 1.0 - q };
            given.insert(i, v);
        }
        Ok(p)
    }
}

/// An internal binary probability factor over indexed variables.
struct Factor {
    vars: Vec<usize>,
    values: Vec<f64>,
}
/// Combine and marginalize binary probability factors.
impl Factor {
    /// Multiply factors, rejecting excessively large intermediate scopes.
    fn multiply(fs: &[Self]) -> Result<Self> {
        let mut vars: Vec<_> = fs
            .iter()
            .flat_map(|f| f.vars.iter().copied())
            .collect();
        vars.sort_unstable();
        vars.dedup();
        if vars.len() > 20 {
            return Err("exact inference factor exceeds 20 variables".into());
        }
        let maps: Vec<Vec<usize>> = fs
            .iter()
            .map(|f|
                f.vars
                    .iter()
                    .map(|v| vars.binary_search(v).unwrap())
                    .collect()
            )
            .collect();
        let mut values = Vec::with_capacity(1 << vars.len());
        for mask in 0..1usize << vars.len() {
            let mut p = 1.0;
            for (f, map) in fs.iter().zip(&maps) {
                let idx = map
                    .iter()
                    .enumerate()
                    .fold(0, |a, (b, &j)| a | (((mask >> j) & 1) << b));
                p *= f.values[idx];
            }
            values.push(p);
        }
        Ok(Self { vars, values })
    }
    /// Marginalize one variable from this factor.
    fn sum_out(self, v: usize) -> Self {
        let bit = self.vars
            .iter()
            .position(|&x| x == v)
            .unwrap();
        let mut vars = self.vars;
        vars.remove(bit);
        let low = (1usize << bit) - 1;
        let values = (0..1usize << vars.len())
            .map(|i| {
                let j = (i & low) | ((i & !low) << 1);
                self.values[j] + self.values[j | (1 << bit)]
            })
            .collect();
        Self { vars, values }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph() -> Graph {
        Graph { nodes: vec!["a".into(), "b".into()], edges: vec![("a".into(), "b".into())] }
    }
    fn normal() -> Frame {
        Frame {
            columns: graph().nodes,
            rows: (0..60)
                .map(|i| {
                    let x = (i as f64) / 10.0;
                    vec![x, 2.0 * x + ((i % 3) as f64) * 0.01]
                })
                .collect(),
        }
    }
    #[test]
    fn epsilon_requires_aligned_windows() {
        let model = EpsilonDiagnosis::train(normal(), EpsilonConfig {
            bootstrap_time: 5,
            ..Default::default()
        }).unwrap();
        assert!(model.find_root_causes(&normal()).is_ok());
        let mut short = normal();
        short.rows.pop();
        assert!(model.find_root_causes(&short).is_err());
        assert!(
            EpsilonDiagnosis::train(normal(), EpsilonConfig {
                alpha: 1.0,
                ..Default::default()
            }).is_err()
        );
    }
    #[test]
    fn hypothesis_testing_detects_residual_shift() {
        let model = HypothesisTesting::train(graph(), &normal(), "max", 2).unwrap();
        let mut incident = normal();
        for row in &mut incident.rows {
            row[1] += 10.0;
        }
        let causes = model.find_root_causes(&incident, false, Some("b")).unwrap();
        assert_eq!(causes[0].metric, "b");
        assert!(causes[0].score > 3.0);
        assert!(HypothesisTesting::train(graph(), &normal(), "unknown", 2).is_err());
    }
    #[test]
    fn random_walk_is_seeded_and_validates_anomalies() {
        let model = RandomWalk {
            graph: graph(),
            config: WalkConfig { num_repeats: 20, seed: 7, ..Default::default() },
        };
        let anomalies = vec!["b".into()];
        let a = model.find_root_causes(&normal(), &anomalies).unwrap();
        let b = model.find_root_causes(&normal(), &anomalies).unwrap();
        assert_eq!(a[0].metric, "a");
        assert_eq!(a[0].score, b[0].score);
        assert!(model.find_root_causes(&normal(), &["missing".into()]).is_err());
    }
    #[test]
    fn bayesian_posterior_and_latent_cause() {
        let mut model = BayesianNetwork::train(
            graph(),
            &[vec![false, false], vec![true, true], vec![true, true]],
            3
        ).unwrap();
        let evidence = BTreeMap::from([(1, true)]);
        let p = model.posterior(0, &evidence).unwrap();
        assert!(p > 0.5 && p <= 1.0);
        model.add_root_cause("fault", "a", 0.99, 0.01, 0.5).unwrap();
        assert!(model.posterior(2, &evidence).unwrap() > 0.5);
        assert_eq!(model.find_root_causes(&["b".into()]).unwrap()[0].metric, "fault");
        assert!(model.update_probability("a", &["missing".into()], 0.5).is_err());
    }
    #[test]
    fn factor_marginalization() {
        let factor = Factor { vars: vec![0, 1], values: vec![0.1, 0.2, 0.3, 0.4] };
        let marginal = factor.sum_out(1);
        assert!((marginal.values[0] - 0.4).abs() < 1e-12);
        assert!((marginal.values[1] - 0.6).abs() < 1e-12);
    }
}
