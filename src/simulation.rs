use crate::{ Frame, Result, graph::Graph };
use rand::{ Rng, SeedableRng };
use rand_chacha::ChaCha8Rng;
use rand_distr::{ StandardNormal, Distribution };
use serde::{ Serialize, Deserialize };

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
/// Noise distribution used by the structural simulation.
pub enum Noise {
    Normal,
    Exponential,
    Uniform,
    Laplace,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
/// Transformation applied to parent values in the structural model.
pub enum Function {
    Identity,
    Square,
    Sin,
    Tanh,
}
/// Evaluate a structural transformation.
impl Function {
    /// Apply the selected transformation to a scalar.
    fn apply(self, x: f64) -> f64 {
        match self {
            Self::Identity => x,
            Self::Square => x * x,
            Self::Sin => x.sin(),
            Self::Tanh => x.tanh(),
        }
    }
}
/// Draw one sample from the chosen noise distribution.
fn noise(r: &mut ChaCha8Rng, n: Noise) -> f64 {
    match n {
        Noise::Normal => StandardNormal.sample(r),
        Noise::Exponential => -r.gen_range(f64::MIN_POSITIVE..1.0).ln(),
        Noise::Uniform => r.gen_range(-0.5..0.5),
        Noise::Laplace => {
            let u = r.gen_range(-0.5f64..0.5);
            -u.signum() * (1.0 - 2.0 * u.abs()).ln()
        }
    }
}
/// Draw a signed nonzero structural coefficient.
fn weight(r: &mut ChaCha8Rng) -> f64 {
    let x: f64 = StandardNormal.sample(r);
    x.signum() * (x.abs() + 0.2)
}
/// Generate a connected directed acyclic graph with a single terminal node.
///
/// The edge count is clamped to the feasible range. The seed controls sampling.
pub fn generate_dag(nodes: usize, edges: usize, seed: u64) -> Result<Graph> {
    if nodes < 2 || nodes > 4096 {
        return Err("nodes must be in 2..=4096".into());
    }
    let mut r = ChaCha8Rng::seed_from_u64(seed);
    let names: Vec<_> = (0..nodes).map(|i| format!("metric_{i}")).collect();
    let mut pairs = std::collections::HashSet::new();
    for i in 1..nodes {
        pairs.insert((i, r.gen_range(0..i)));
    }
    let max = (nodes * (nodes - 1)) / 2;
    let target = edges.clamp(nodes - 1, max);
    // Sparse graphs avoid allocating the full quadratic candidate set.
    if target <= max / 2 {
        while pairs.len() < target {
            let i = r.gen_range(1..nodes);
            let j = r.gen_range(0..i);
            pairs.insert((i, j));
        }
    } else {
        // Sample without replacement from the remaining pairs for dense graphs.
        let mut remaining = max - pairs.len();
        let mut needed = target - pairs.len();
        for i in 1..nodes {
            for j in 0..i {
                if pairs.contains(&(i, j)) {
                    continue;
                }
                if r.gen_range(0..remaining) < needed {
                    pairs.insert((i, j));
                    needed -= 1;
                }
                remaining -= 1;
            }
        }
    }
    let mut pairs: Vec<_> = pairs.into_iter().collect();
    pairs.sort_unstable();
    Ok(Graph {
        nodes: names.clone(),
        edges: pairs
            .iter()
            .map(|&(i, j)| (names[i].clone(), names[j].clone()))
            .collect(),
    })
}
#[derive(Clone, Debug, Serialize, Deserialize)]
/// A structural causal model with parent coefficients and noise scales.
pub struct StructuralModel {
    pub graph: Graph,
    pub parent_weights: Vec<Vec<f64>>,
    pub noise_weights: Vec<f64>,
    pub noise: Noise,
    pub function: Function,
}
/// Construct and sample a structural causal model.
impl StructuralModel {
    /// Initialize structural coefficients using a deterministic random seed.
    pub fn new(graph: Graph, noise: Noise, function: Function, seed: u64) -> Result<Self> {
        graph.order()?;
        let n = graph.nodes.len();
        let p = graph.parents()?;
        let mut r = ChaCha8Rng::seed_from_u64(seed);
        let mut w = vec![vec![0.;n];n];
        let mut s = vec![1.;n];
        for i in 0..n {
            if !p[i].is_empty() {
                s[i] = weight(&mut r);
                for &j in &p[i] {
                    w[j][i] = weight(&mut r);
                }
            }
        }
        Ok(Self { graph, parent_weights: w, noise_weights: s, noise, function })
    }
    /// Generate a metric frame, optionally injecting a fault.
    pub fn generate(&self, samples: usize, seed: u64, fault: Option<&Fault>) -> Result<Frame> {
        let order = self.graph.order()?;
        let p = self.graph.parents()?;
        let n = p.len();
        if
            samples == 0 ||
            self.parent_weights.len() != n ||
            self.parent_weights.iter().any(|w| w.len() != n) ||
            self.noise_weights.len() != n ||
            fault.is_some_and(
                |f|
                    f.node >= n ||
                    !f.magnitude.is_finite() ||
                    matches!(f.kind,FaultKind::EdgeWeight{parent} if parent>=n || !p[f.node].contains(&parent))
            )
        {
            return Err("invalid structural model, sample count or fault".into());
        }
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut rows = Vec::with_capacity(samples);
        for _ in 0..samples {
            let mut row = vec![0.;n];
            for &i in &order {
                let mut v = 0.0;
                for &j in &p[i] {
                    let delta = match fault {
                        Some(f) if f.node == i =>
                            match f.kind {
                                FaultKind::EdgeWeight { parent } if parent == j => f.magnitude,
                                _ => 0.0,
                            }
                        _ => 0.0,
                    };
                    v += (self.parent_weights[j][i] + delta) * self.function.apply(row[j]);
                }
                let mut scale = self.noise_weights[i];
                let mut shift = 0.0;
                if let Some(f) = fault {
                    if f.node == i {
                        match f.kind {
                            FaultKind::Shift => {
                                shift = f.magnitude;
                            }
                            FaultKind::NoiseScale => {
                                scale += f.magnitude;
                            }
                            _ => (),
                        }
                    }
                }
                row[i] = v + scale * noise(&mut rng, self.noise) + shift;
                if !row[i].is_finite() {
                    return Err("simulation overflow".into());
                }
            }
            rows.push(row);
        }
        Ok(Frame { columns: self.graph.nodes.clone(), rows })
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
/// The type of intervention applied during simulation.
pub enum FaultKind {
    Shift,
    NoiseScale,
    EdgeWeight {
        parent: usize,
    },
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
/// A simulated intervention with a target node and magnitude.
pub struct Fault {
    pub node: usize,
    pub magnitude: f64,
    pub kind: FaultKind,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_dag_is_connected_and_seeded() {
        let a = generate_dag(8, 12, 42).unwrap();
        let b = generate_dag(8, 12, 42).unwrap();
        assert_eq!(a.edges, b.edges);
        assert_eq!(a.edges.len(), 12);
        assert!(a.order().is_ok());
        let children = a.indexed().unwrap();
        assert_eq!(
            children
                .iter()
                .filter(|c| c.is_empty())
                .count(),
            1
        );
        assert!(generate_dag(1, 0, 0).is_err());
    }
    #[test]
    fn structural_samples_and_faults_are_reproducible() {
        let g = generate_dag(4, 3, 1).unwrap();
        let model = StructuralModel::new(g, Noise::Normal, Function::Identity, 2).unwrap();
        let normal = model.generate(20, 3, None).unwrap();
        assert_eq!(normal.rows, model.generate(20, 3, None).unwrap().rows);
        let fault = Fault { node: 0, magnitude: 5.0, kind: FaultKind::Shift };
        let incident = model.generate(20, 3, Some(&fault)).unwrap();
        assert!((incident.rows[0][0] - normal.rows[0][0] - 5.0).abs() < 1e-10);
        let bad = Fault { node: 99, ..fault };
        assert!(model.generate(1, 0, Some(&bad)).is_err());
    }
    #[test]
    fn noise_and_function_variants_are_finite() {
        let g = generate_dag(3, 2, 1).unwrap();
        for noise in [Noise::Normal, Noise::Exponential, Noise::Uniform, Noise::Laplace] {
            for function in [Function::Identity, Function::Square, Function::Sin, Function::Tanh] {
                let model = StructuralModel::new(g.clone(), noise, function, 2).unwrap();
                assert!(model.generate(10, 3, None).unwrap().validate().is_ok());
            }
        }
    }
}
