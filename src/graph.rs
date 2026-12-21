use crate::Result;
use serde::{ Deserialize, Serialize };
use std::collections::{ HashMap, VecDeque };

/// Directed edges are (cause, effect).
#[derive(Clone, Debug, Serialize, Deserialize)]
/// A named graph whose edges point from cause to effect. Reciprocal edges can represent undirected links.
pub struct Graph {
    pub nodes: Vec<String>,
    pub edges: Vec<(String, String)>,
}
/// Validate and query named graphs and their adjacency representations.
impl Graph {
    /// Convert an adjacency matrix where row i causes column j.
    /// Build a graph from a boolean matrix with causes in rows and effects in columns.
    pub fn from_adjacency(nodes: Vec<String>, matrix: &[Vec<bool>]) -> Result<Self> {
        let n = nodes.len();
        if matrix.len() != n || matrix.iter().any(|r| r.len() != n) {
            return Err("invalid adjacency shape".into());
        }
        let mut edges = vec![];
        for i in 0..n {
            for j in 0..n {
                if matrix[i][j] {
                    edges.push((nodes[i].clone(), nodes[j].clone()));
                }
            }
        }
        let graph = Self { nodes, edges };
        graph.indexed()?;
        Ok(graph)
    }
    /// Return the boolean adjacency matrix in node order.
    pub fn adjacency(&self) -> Result<Vec<Vec<bool>>> {
        let adj = self.indexed()?;
        let mut m = vec![vec![false;adj.len()];adj.len()];
        for (i, children) in adj.iter().enumerate() {
            for &j in children {
                m[i][j] = true;
            }
        }
        Ok(m)
    }
    /// Return nodes without incoming edges.
    pub fn roots(&self) -> Result<Vec<String>> {
        Ok(
            self
                .parents()?
                .iter()
                .enumerate()
                .filter(|(_, p)| p.is_empty())
                .map(|(i, _)| self.nodes[i].clone())
                .collect()
        )
    }
    /// Validate node names and return outgoing neighbors as indices.
    pub fn indexed(&self) -> Result<Vec<Vec<usize>>> {
        if self.nodes.is_empty() {
            return Err("empty graph".into());
        }
        let map: HashMap<_, _> = self.nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.as_str(), i))
            .collect();
        if map.len() != self.nodes.len() {
            return Err("duplicate graph nodes".into());
        }
        let mut adj = vec![vec![];self.nodes.len()];
        for (a, b) in &self.edges {
            let i = *map.get(a.as_str()).ok_or_else(|| format!("unknown node {a}"))?;
            let j = *map.get(b.as_str()).ok_or_else(|| format!("unknown node {b}"))?;
            if i == j {
                return Err("self edge".into());
            }
            if !adj[i].contains(&j) {
                adj[i].push(j);
            }
        }
        Ok(adj)
    }
    /// Return incoming neighbor indices for each node.
    pub fn parents(&self) -> Result<Vec<Vec<usize>>> {
        let adj = self.indexed()?;
        let mut p = vec![vec![];adj.len()];
        for (i, children) in adj.iter().enumerate() {
            for &j in children {
                p[j].push(i);
            }
        }
        Ok(p)
    }
    /// Return a topological ordering or an error for a cyclic graph.
    pub fn order(&self) -> Result<Vec<usize>> {
        let adj = self.indexed()?;
        let mut deg: Vec<_> = self.parents()?.iter().map(Vec::len).collect();
        let mut q: VecDeque<_> = (0..deg.len()).filter(|&i| deg[i] == 0).collect();
        let mut order = Vec::new();
        while let Some(i) = q.pop_front() {
            order.push(i);
            for &j in &adj[i] {
                deg[j] -= 1;
                if deg[j] == 0 {
                    q.push_back(j);
                }
            }
        }
        if order.len() != deg.len() {
            return Err("graph contains a directed cycle".into());
        }
        Ok(order)
    }
    /// Require the frame columns to match the graph nodes in order.
    pub fn check_frame(&self, f: &crate::Frame) -> Result<()> {
        f.validate()?;
        if self.nodes != f.columns {
            return Err("graph nodes must match frame columns in order".into());
        }
        Ok(())
    }
    /// Find the shortest directed path between two node indices.
    pub fn shortest_path(&self, start: usize, end: usize) -> Result<Option<Vec<String>>> {
        let adj = self.indexed()?;
        let mut q = VecDeque::from([start]);
        let mut prev = vec![None;adj.len()];
        if start >= adj.len() || end >= adj.len() {
            return Err("invalid node index".into());
        }
        prev[start] = Some(start);
        while let Some(i) = q.pop_front() {
            if i == end {
                let mut p = vec![i];
                let mut j = i;
                while j != start {
                    j = prev[j].unwrap();
                    p.push(j);
                }
                p.reverse();
                return Ok(
                    Some(
                        p
                            .iter()
                            .map(|&k| self.nodes[k].clone())
                            .collect()
                    )
                );
            }
            for &j in &adj[i] {
                if prev[j].is_none() {
                    prev[j] = Some(i);
                    q.push_back(j);
                }
            }
        }
        Ok(None)
    }
}

/// Consistent extension of a partially directed graph. An edge present in
/// both directions denotes an undirected edge.
/// Find a consistent acyclic extension of a partially directed graph.
pub fn pdag_to_dag(graph: &Graph) -> Result<Graph> {
    let mut a = graph.adjacency()?;
    let n = a.len();
    let mut result = a.clone();
    let mut active = vec![true;n];
    let mut left = n;
    while left > 0 {
        let sink = (0..n)
            .find(|&i| {
                if !active[i] || (0..n).any(|j| active[j] && a[i][j] && !a[j][i]) {
                    return false;
                }
                let neighbors: Vec<_> = (0..n)
                    .filter(|&j| active[j] && a[i][j] && a[j][i])
                    .collect();
                let adjacent: Vec<_> = (0..n)
                    .filter(|&j| active[j] && (a[i][j] || a[j][i]))
                    .collect();
                neighbors.iter().all(|&j| adjacent.iter().all(|&k| (j == k || a[j][k] || a[k][j])))
            })
            .ok_or("partial graph has no consistent DAG extension")?;
        for j in 0..n {
            if active[j] && a[sink][j] && a[j][sink] {
                result[sink][j] = false;
                result[j][sink] = true;
            }
        }
        active[sink] = false;
        left -= 1;
        for j in 0..n {
            a[sink][j] = false;
            a[j][sink] = false;
        }
    }
    let dag = Graph::from_adjacency(graph.nodes.clone(), &result)?;
    dag.order()?;
    Ok(dag)
}
#[derive(Debug, Serialize)]
/// Graph comparison metrics including adjacency precision, recall, F1, and structural Hamming distance.
pub struct GraphEvaluation {
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub shd: usize,
}
/// Compare two graphs with identical ordered node names.
pub fn evaluate(truth: &Graph, estimated: &Graph) -> Result<GraphEvaluation> {
    truth.indexed()?;
    estimated.indexed()?;
    if truth.nodes != estimated.nodes {
        return Err("graph nodes must match".into());
    }
    use std::collections::HashSet;
    let pairs = |g: &Graph| -> HashSet<(usize, usize)> {
        g.edges
            .iter()
            .map(|(a, b)| {
                let i = g.nodes
                    .iter()
                    .position(|n| n == a)
                    .unwrap();
                let j = g.nodes
                    .iter()
                    .position(|n| n == b)
                    .unwrap();
                (i, j)
            })
            .collect()
    };
    let a = pairs(truth);
    let b = pairs(estimated);
    let skeleton = |s: &HashSet<(usize, usize)>| -> HashSet<(usize, usize)> {
        s.iter()
            .map(|&(i, j)| (i.min(j), i.max(j)))
            .collect()
    };
    let sa = skeleton(&a);
    let sb = skeleton(&b);
    let tp = sa.intersection(&sb).count() as f64;
    let precision = if sb.is_empty() { 0.0 } else { tp / (sb.len() as f64) };
    let recall = if sa.is_empty() { 0.0 } else { tp / (sa.len() as f64) };
    let mut shd = sa.symmetric_difference(&sb).count();
    for &(i, j) in sa.intersection(&sb) {
        if (a.contains(&(i, j)), a.contains(&(j, i))) != (b.contains(&(i, j)), b.contains(&(j, i))) {
            shd += 1;
        }
    }
    Ok(GraphEvaluation {
        precision,
        recall,
        f1: (2.0 * precision * recall) / (precision + recall + 1e-7),
        shd,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph() -> Graph {
        Graph {
            nodes: vec!["a".into(), "b".into(), "c".into()],
            edges: vec![("a".into(), "b".into()), ("b".into(), "c".into())],
        }
    }
    #[test]
    fn traverses_and_round_trips_adjacency() {
        let g = graph();
        assert_eq!(g.roots().unwrap(), vec!["a"]);
        assert_eq!(g.order().unwrap(), vec![0, 1, 2]);
        assert_eq!(g.shortest_path(0, 2).unwrap().unwrap(), vec!["a", "b", "c"]);
        assert!(g.shortest_path(2, 0).unwrap().is_none());
        let restored = Graph::from_adjacency(g.nodes.clone(), &g.adjacency().unwrap()).unwrap();
        assert_eq!(restored.edges, g.edges);
    }
    #[test]
    fn rejects_cycles_and_unknown_nodes() {
        let mut g = graph();
        g.edges.push(("c".into(), "a".into()));
        assert!(g.order().is_err());
        g.edges.push(("missing".into(), "a".into()));
        assert!(g.indexed().is_err());
    }
    #[test]
    fn evaluates_reversed_edges() {
        let g = graph();
        let mut other = g.clone();
        other.edges[0] = ("b".into(), "a".into());
        let result = evaluate(&g, &other).unwrap();
        assert_eq!(result.precision, 1.0);
        assert_eq!(result.recall, 1.0);
        assert_eq!(result.shd, 1);
    }
    #[test]
    fn extends_undirected_graph() {
        let g = Graph {
            nodes: vec!["a".into(), "b".into()],
            edges: vec![("a".into(), "b".into()), ("b".into(), "a".into())],
        };
        let dag = pdag_to_dag(&g).unwrap();
        assert_eq!(dag.edges.len(), 1);
        assert!(dag.order().is_ok());
    }
}
