//! Fast Causal Inference using Gaussian conditional independence tests.
//!
//! Results are partial ancestral graphs (PAGs). Circle endpoints represent
//! unresolved orientations and arrowheads can indicate latent confounding.
//!
//! ```
//! use causalens::{Frame, fci::{fci, FciConfig}};
//! let frame = Frame {
//!     columns: vec!["cpu".into(), "latency".into()],
//!     rows: (0..100).map(|i| {
//!         let x = i as f64;
//!         vec![x, 2.0*x + (i%3) as f64]
//!     }).collect(),
//! };
//! let result = fci(&frame, &FciConfig::default())?;
//! println!("{:?}", result.edges);
//! # Ok::<(), String>(())
//! ```
use crate::{ Frame, Result, stats::{ correlation, mean } };
use nalgebra::{ DMatrix, DVector };
use serde::{ Deserialize, Serialize };

/// Endpoint at one end of a PAG edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Endpoint {
    Circle,
    Tail,
    Arrow,
}

/// An edge with explicit endpoint marks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FciEdge {
    pub a: String,
    pub b: String,
    pub at_a: Endpoint,
    pub at_b: Endpoint,
}

/// A partial ancestral graph and the number of conditional independence tests.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FciResult {
    pub nodes: Vec<String>,
    pub edges: Vec<FciEdge>,
    pub independence_tests: usize,
}

/// Limits and significance level for FCI.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct FciConfig {
    /// Reject independence when its p-value is at most alpha.
    pub alpha: f64,
    /// Maximum number of conditioning variables in any CI test.
    pub max_conditioning: usize,
    /// Maximum number of edges in path searches.
    pub max_path_length: usize,
    /// Maximum number of CI tests before returning an error.
    pub max_tests: usize,
    /// Maximum path-search states examined during orientation.
    pub max_path_states: usize,
}
impl Default for FciConfig {
    fn default() -> Self {
        Self {
            alpha: 0.01,
            max_conditioning: 3,
            max_path_length: 8,
            max_tests: 100_000,
            max_path_states: 1_000_000,
        }
    }
}

/// Internal endpoint matrix. Marks at [a][b] are proximal to a.
#[derive(Clone)]
struct Pag {
    marks: Vec<Vec<Option<Endpoint>>>,
}
impl Pag {
    fn complete(n: usize) -> Self {
        let mut marks = vec![vec![Some(Endpoint::Circle);n];n];
        for (i, row) in marks.iter_mut().enumerate() {
            row[i] = None;
        }
        Self { marks }
    }
    fn n(&self) -> usize {
        self.marks.len()
    }
    fn adjacent(&self, a: usize, b: usize) -> bool {
        self.marks[a][b].is_some()
    }
    fn at(&self, a: usize, b: usize, e: Endpoint) -> bool {
        self.marks[a][b] == Some(e)
    }
    fn directed(&self, a: usize, b: usize) -> bool {
        self.at(a, b, Endpoint::Tail) && self.at(b, a, Endpoint::Arrow)
    }
    fn circle_arrow(&self, a: usize, b: usize) -> bool {
        self.at(a, b, Endpoint::Circle) && self.at(b, a, Endpoint::Arrow)
    }
    fn set(&mut self, a: usize, b: usize, e: Endpoint) -> bool {
        if self.at(a, b, Endpoint::Circle) && e != Endpoint::Circle {
            self.marks[a][b] = Some(e);
            true
        } else {
            false
        }
    }
    fn remove(&mut self, a: usize, b: usize) {
        self.marks[a][b] = None;
        self.marks[b][a] = None;
    }
    fn neighbors(&self, a: usize) -> Vec<usize> {
        (0..self.n()).filter(|&b| self.adjacent(a, b)).collect()
    }
    fn result(&self, names: &[String], tests: usize) -> FciResult {
        let mut edges = vec![];
        for a in 0..self.n() {
            for b in a + 1..self.n() {
                if let (Some(at_a), Some(at_b)) = (self.marks[a][b], self.marks[b][a]) {
                    edges.push(FciEdge { a: names[a].clone(), b: names[b].clone(), at_a, at_b });
                }
            }
        }
        FciResult { nodes: names.to_vec(), edges, independence_tests: tests }
    }
}

/// Enumerate fixed-size subsets until the visitor returns true.
fn subsets(
    items: &[usize],
    k: usize,
    start: usize,
    chosen: &mut Vec<usize>,
    f: &mut impl FnMut(&[usize]) -> Result<bool>
) -> Result<bool> {
    if chosen.len() == k {
        return f(chosen);
    }
    for i in start..items.len() {
        chosen.push(items[i]);
        if subsets(items, k, i + 1, chosen, f)? {
            return Ok(true);
        }
        chosen.pop();
    }
    Ok(false)
}

/// Residualize a series against conditioning variables using least squares.
fn residual(y: &[f64], cols: &[Vec<f64>], z: &[usize]) -> Vec<f64> {
    if z.is_empty() {
        let m = mean(y);
        return y
            .iter()
            .map(|v| v - m)
            .collect();
    }
    let x = DMatrix::from_fn(y.len(), z.len() + 1, |r, c| (
        if c == 0 {
            1.0
        } else {
            cols[z[c - 1]][r]
        }
    ));
    let beta = x
        .svd(true, true)
        .solve(&DVector::from_column_slice(y), 1e-10)
        .unwrap_or_else(|_| DVector::zeros(z.len() + 1));
    (0..y.len())
        .map(
            |r|
                y[r] -
                beta[0] -
                z
                    .iter()
                    .enumerate()
                    .map(|(i, &j)| beta[i + 1] * cols[j][r])
                    .sum::<f64>()
        )
        .collect()
}

/// Cached Fisher-Z conditional independence tests.
struct Ci<'a> {
    cols: &'a [Vec<f64>],
    cache: std::collections::HashMap<(usize, usize, Vec<usize>), f64>,
    count: usize,
    limit: usize,
}
impl Ci<'_> {
    fn independent(&mut self, a: usize, b: usize, z: &[usize], alpha: f64) -> Result<bool> {
        let mut z = z.to_vec();
        z.sort_unstable();
        z.dedup();
        let key = (a.min(b), a.max(b), z.clone());
        if let Some(&p) = self.cache.get(&key) {
            return Ok(p > alpha);
        }
        if self.count >= self.limit {
            return Err("FCI conditional independence test limit exceeded".into());
        }
        self.count += 1;
        let n = self.cols[a].len();
        if n <= z.len() + 3 {
            return Err("insufficient samples for FCI conditioning depth".into());
        }
        let p = {
            let r = correlation(
                &residual(&self.cols[a], self.cols, &z),
                &residual(&self.cols[b], self.cols, &z)
            );
            let t =
                r
                    .abs()
                    .min(1.0 - 1e-15)
                    .atanh() * ((n - z.len() - 3) as f64).sqrt();
            (1.0 - statrs::function::erf::erf(t / std::f64::consts::SQRT_2)).clamp(0.0, 1.0)
        };
        self.cache.insert(key, p);
        Ok(p > alpha)
    }
}

/// Orient unshielded colliders using the separating sets.
fn colliders(g: &mut Pag, seps: &[Vec<Option<Vec<usize>>>]) {
    for b in 0..g.n() {
        let adj = g.neighbors(b);
        for (p, &a) in adj.iter().enumerate() {
            for &c in &adj[p + 1..] {
                if !g.adjacent(a, c) && seps[a][c].as_ref().is_some_and(|s| !s.contains(&b)) {
                    g.set(b, a, Endpoint::Arrow);
                    g.set(b, c, Endpoint::Arrow);
                }
            }
        }
    }
}

/// Collect possible-D-SEP nodes through collider or triangle paths.
fn possible_dsep(g: &Pag, start: usize, exclude: usize, max_len: usize) -> Vec<usize> {
    let mut found = vec![false;g.n()];
    let mut queue = std::collections::VecDeque::new();
    let mut seen = std::collections::HashSet::new();
    for next in g.neighbors(start) {
        if next != exclude {
            queue.push_back((start, next, 1usize));
            seen.insert((start, next));
            found[next] = true;
        }
    }
    while let Some((prev, cur, depth)) = queue.pop_front() {
        if depth >= max_len {
            continue;
        }
        for next in g.neighbors(cur) {
            if next == start || next == exclude || next == prev {
                continue;
            }
            let collider = g.at(cur, prev, Endpoint::Arrow) && g.at(cur, next, Endpoint::Arrow);
            if (collider || g.adjacent(prev, next)) && seen.insert((cur, next)) {
                found[next] = true;
                queue.push_back((cur, next, depth + 1));
            }
        }
    }
    (0..g.n()).filter(|&i| found[i] && i != start && i != exclude).collect()
}

/// Find an independence separator within the supplied candidate set.
fn separator(
    ci: &mut Ci<'_>,
    a: usize,
    b: usize,
    candidates: &[usize],
    cfg: &FciConfig
) -> Result<Option<Vec<usize>>> {
    for k in 0..=cfg.max_conditioning.min(candidates.len()) {
        let mut answer = None;
        subsets(
            candidates,
            k,
            0,
            &mut vec![],
            &mut (|z| {
                if ci.independent(a, b, z, cfg.alpha)? {
                    answer = Some(z.to_vec());
                    Ok(true)
                } else {
                    Ok(false)
                }
            })
        )?;
        if answer.is_some() {
            return Ok(answer);
        }
    }
    Ok(None)
}

/// Track bounded graph searches across all orientation passes.
struct SearchBudget {
    remaining: usize,
}
impl SearchBudget {
    fn visit(&mut self) -> Result<()> {
        if self.remaining == 0 {
            return Err("FCI path search limit exceeded".into());
        }
        self.remaining -= 1;
        Ok(())
    }
}

/// Search for an uncovered circle or potentially directed path.
fn uncovered_path(
    g: &Pag,
    start: usize,
    end: usize,
    first: usize,
    circles: bool,
    long_path: bool,
    max_len: usize,
    budget: &mut SearchBudget
) -> Result<Option<Vec<usize>>> {
    fn walk(
        g: &Pag,
        path: &mut Vec<usize>,
        end: usize,
        circles: bool,
        long_path: bool,
        max_len: usize,
        budget: &mut SearchBudget
    ) -> Result<Option<Vec<usize>>> {
        budget.visit()?;
        let cur = *path.last().unwrap();
        if path.len() - 1 >= max_len {
            return Ok(None);
        }
        for next in g.neighbors(cur) {
            if path.contains(&next) {
                continue;
            }
            if path.len() >= 2 && g.adjacent(path[path.len() - 2], next) {
                continue;
            }
            let valid = if circles {
                g.at(cur, next, Endpoint::Circle) && g.at(next, cur, Endpoint::Circle)
            } else {
                !g.at(cur, next, Endpoint::Arrow) && !g.at(next, cur, Endpoint::Tail)
            };
            if !valid {
                continue;
            }
            path.push(next);
            if next == end {
                if
                    path.len() >= (if long_path { 4 } else { 3 }) &&
                    (!long_path || !g.adjacent(path[1], end)) &&
                    (!circles || !g.adjacent(path[path.len() - 2], path[0]))
                {
                    return Ok(Some(path.clone()));
                }
            } else if let Some(found) = walk(g, path, end, circles, long_path, max_len, budget)? {
                return Ok(Some(found));
            }
            path.pop();
        }
        Ok(None)
    }
    if first == end || first == start || !g.adjacent(start, first) {
        return Ok(None);
    }
    let valid = if circles {
        g.at(start, first, Endpoint::Circle) && g.at(first, start, Endpoint::Circle)
    } else {
        !g.at(start, first, Endpoint::Arrow) && !g.at(first, start, Endpoint::Tail)
    };
    if !valid {
        return Ok(None);
    }
    walk(g, &mut vec![start, first], end, circles, long_path, max_len, budget)
}

/// Find discriminating paths ending at beta, gamma and return theta, alpha.
fn discriminating(
    g: &Pag,
    beta: usize,
    gamma: usize,
    max_len: usize,
    budget: &mut SearchBudget
) -> Result<Vec<(usize, usize)>> {
    fn walk(
        g: &Pag,
        path: &mut Vec<usize>,
        gamma: usize,
        max_len: usize,
        budget: &mut SearchBudget,
        out: &mut Vec<(usize, usize)>
    ) -> Result<()> {
        budget.visit()?;
        let cur = *path.last().unwrap();
        let toward_beta = path[path.len() - 2];
        if
            path.len() >= max_len ||
            !g.directed(cur, gamma) ||
            !g.at(cur, toward_beta, Endpoint::Arrow)
        {
            return Ok(());
        }
        for next in g.neighbors(cur) {
            if next == gamma || path.contains(&next) {
                continue;
            }
            if !g.adjacent(next, gamma) {
                out.push((next, path[1]));
            } else {
                path.push(next);
                walk(g, path, gamma, max_len, budget, out)?;
                path.pop();
            }
        }
        Ok(())
    }
    let mut out = vec![];
    for alpha in g.neighbors(beta) {
        if alpha == gamma {
            continue;
        }
        walk(g, &mut vec![beta, alpha], gamma, max_len, budget, &mut out)?;
    }
    Ok(out)
}

/// Orient a directed edge when neither endpoint contradicts that direction.
fn direct(g: &mut Pag, a: usize, b: usize) -> bool {
    if !g.adjacent(a, b) || g.at(a, b, Endpoint::Arrow) || g.at(b, a, Endpoint::Tail) {
        return false;
    }
    let x = g.set(a, b, Endpoint::Tail);
    g.set(b, a, Endpoint::Arrow) || x
}

/// Apply FCI orientation rules until no endpoint changes.
fn orient(g: &mut Pag, seps: &[Vec<Option<Vec<usize>>>], cfg: &FciConfig) -> Result<()> {
    let n = g.n();
    let mut budget = SearchBudget { remaining: cfg.max_path_states };
    loop {
        let mut changed = false;
        for b in 0..n {
            let adj = g.neighbors(b);
            for &a in &adj {
                for &c in &adj {
                    if a == c {
                        continue;
                    }
                    // R1: A *-> B o-* C, A and C nonadjacent.
                    if
                        !g.adjacent(a, c) &&
                        g.at(b, a, Endpoint::Arrow) &&
                        g.at(b, c, Endpoint::Circle)
                    {
                        changed |= direct(g, b, c);
                    }
                    // R2: A -> B *-> C or A *-> B -> C.
                    if
                        g.at(c, a, Endpoint::Circle) &&
                        ((g.directed(a, b) && g.at(c, b, Endpoint::Arrow)) ||
                            (g.at(b, a, Endpoint::Arrow) && g.directed(b, c)))
                    {
                        changed |= g.set(c, a, Endpoint::Arrow);
                    }
                    // R3: A *-> B <-* C, A *-o D o-* C, D o-* B.
                    if
                        !g.adjacent(a, c) &&
                        g.at(b, a, Endpoint::Arrow) &&
                        g.at(b, c, Endpoint::Arrow)
                    {
                        for d in 0..n {
                            if
                                d != a &&
                                d != b &&
                                d != c &&
                                g.at(d, a, Endpoint::Circle) &&
                                g.at(d, c, Endpoint::Circle) &&
                                g.at(d, b, Endpoint::Circle)
                            {
                                changed |= g.set(b, d, Endpoint::Arrow);
                            }
                        }
                    }
                }
            }
        }
        // R4: discriminating paths.
        for beta in 0..n {
            for gamma in g.neighbors(beta) {
                if !g.at(beta, gamma, Endpoint::Circle) {
                    continue;
                }
                for (theta, alpha) in discriminating(
                    g,
                    beta,
                    gamma,
                    cfg.max_path_length,
                    &mut budget
                )? {
                    if let Some(sep) = &seps[theta][gamma] {
                        if sep.contains(&beta) {
                            changed |= g.set(beta, gamma, Endpoint::Tail);
                        } else if
                            !g.at(beta, alpha, Endpoint::Tail) &&
                            !g.at(beta, gamma, Endpoint::Tail)
                        {
                            changed |= g.set(beta, alpha, Endpoint::Arrow);
                            changed |= g.set(beta, gamma, Endpoint::Arrow);
                        }
                    }
                }
            }
        }
        // R5: uncovered circle cycles.
        for a in 0..n {
            for b in g
                .neighbors(a)
                .into_iter()
                .filter(|&b| b > a) {
                if !g.at(a, b, Endpoint::Circle) || !g.at(b, a, Endpoint::Circle) {
                    continue;
                }
                for first in g.neighbors(a) {
                    if
                        let Some(path) = uncovered_path(
                            g,
                            a,
                            b,
                            first,
                            true,
                            true,
                            cfg.max_path_length,
                            &mut budget
                        )?
                    {
                        changed |= g.set(a, b, Endpoint::Tail);
                        changed |= g.set(b, a, Endpoint::Tail);
                        for pair in path.windows(2) {
                            changed |= g.set(pair[0], pair[1], Endpoint::Tail);
                            changed |= g.set(pair[1], pair[0], Endpoint::Tail);
                        }
                        break;
                    }
                }
            }
        }
        for b in 0..n {
            for c in g.neighbors(b) {
                for a in g.neighbors(b) {
                    if a == c {
                        continue;
                    }
                    // R6 and R7.
                    if
                        g.at(b, c, Endpoint::Circle) &&
                        g.at(b, a, Endpoint::Tail) &&
                        (g.at(a, b, Endpoint::Tail) ||
                            (g.at(a, b, Endpoint::Circle) && !g.adjacent(a, c)))
                    {
                        changed |= g.set(b, c, Endpoint::Tail);
                    }
                    // R8: A -> B -> C or A -o B -> C, A o-> C.
                    if
                        g.circle_arrow(a, c) &&
                        g.directed(b, c) &&
                        (g.directed(a, b) ||
                            (g.at(a, b, Endpoint::Tail) && g.at(b, a, Endpoint::Circle)))
                    {
                        changed |= g.set(a, c, Endpoint::Tail);
                    }
                }
            }
        }
        // R9 and R10: uncovered potentially directed paths.
        for a in 0..n {
            for c in g.neighbors(a) {
                if !g.circle_arrow(a, c) {
                    continue;
                }
                for first in g.neighbors(a) {
                    if
                        uncovered_path(
                            g,
                            a,
                            c,
                            first,
                            false,
                            true,
                            cfg.max_path_length,
                            &mut budget
                        )?.is_some()
                    {
                        changed |= g.set(a, c, Endpoint::Tail);
                        break;
                    }
                }
                if !g.circle_arrow(a, c) {
                    continue;
                }
                let parents: Vec<_> = g
                    .neighbors(c)
                    .into_iter()
                    .filter(|&b| g.directed(b, c))
                    .collect();
                'parents: for (i, &b) in parents.iter().enumerate() {
                    for &d in &parents[i + 1..] {
                        let mut left = vec![];
                        let mut right = vec![];
                        for first in g.neighbors(a) {
                            if
                                (first == b &&
                                    !g.at(a, b, Endpoint::Arrow) &&
                                    !g.at(b, a, Endpoint::Tail)) ||
                                uncovered_path(
                                    g,
                                    a,
                                    b,
                                    first,
                                    false,
                                    false,
                                    cfg.max_path_length,
                                    &mut budget
                                )?.is_some()
                            {
                                left.push(first);
                            }
                            if
                                (first == d &&
                                    !g.at(a, d, Endpoint::Arrow) &&
                                    !g.at(d, a, Endpoint::Tail)) ||
                                uncovered_path(
                                    g,
                                    a,
                                    d,
                                    first,
                                    false,
                                    false,
                                    cfg.max_path_length,
                                    &mut budget
                                )?.is_some()
                            {
                                right.push(first);
                            }
                        }
                        if left.iter().any(|&x| right.iter().any(|&y| x != y && !g.adjacent(x, y))) {
                            changed |= g.set(a, c, Endpoint::Tail);
                            break 'parents;
                        }
                    }
                }
            }
        }
        if !changed {
            return Ok(());
        }
    }
}

/// Discover a partial ancestral graph using bounded FCI and Gaussian Fisher-Z tests.
///
/// The input must contain independent observations of continuous variables.
/// Bounds can leave edges or endpoints unresolved. An error is returned when
/// a configured test or path-search budget is exhausted.
pub fn fci(frame: &Frame, cfg: &FciConfig) -> Result<FciResult> {
    frame.validate()?;
    let n = frame.columns.len();
    if n < 2 || n > 64 || frame.rows.len() < 4 {
        return Err("FCI requires 2–64 columns and at least 4 rows".into());
    }
    if
        !cfg.alpha.is_finite() ||
        cfg.alpha <= 0.0 ||
        cfg.alpha >= 1.0 ||
        cfg.max_conditioning > 8 ||
        !(3..=16).contains(&cfg.max_path_length) ||
        cfg.max_tests == 0 ||
        cfg.max_path_states == 0
    {
        return Err("invalid FCI configuration".into());
    }
    if
        (0..n).any(|i| {
            let first = frame.rows[0][i];
            frame.rows.iter().all(|r| r[i] == first)
        })
    {
        return Err("FCI requires nonconstant columns".into());
    }
    let cols: Vec<_> = (0..n).map(|i| frame.column(i)).collect();
    let mut ci = Ci { cols: &cols, cache: Default::default(), count: 0, limit: cfg.max_tests };
    let mut g = Pag::complete(n);
    let mut seps = vec![vec![None;n];n];
    // Stable adjacency search: freeze neighbors at each conditioning depth.
    for depth in 0..=cfg.max_conditioning {
        let snapshot = g.clone();
        let mut removals = vec![];
        for a in 0..n {
            for b in a + 1..n {
                if !snapshot.adjacent(a, b) {
                    continue;
                }
                let mut found = None;
                for (from, exclude) in [
                    (a, b),
                    (b, a),
                ] {
                    let candidates: Vec<_> = snapshot
                        .neighbors(from)
                        .into_iter()
                        .filter(|&v| v != exclude)
                        .collect();
                    if candidates.len() < depth {
                        continue;
                    }
                    subsets(
                        &candidates,
                        depth,
                        0,
                        &mut vec![],
                        &mut (|z| {
                            if ci.independent(a, b, z, cfg.alpha)? {
                                found = Some(z.to_vec());
                                Ok(true)
                            } else {
                                Ok(false)
                            }
                        })
                    )?;
                    if found.is_some() {
                        break;
                    }
                }
                if let Some(sep) = found {
                    removals.push((a, b, sep));
                }
            }
        }
        if removals.is_empty() && (0..n).all(|a| g.neighbors(a).len() <= depth + 1) {
            break;
        }
        for (a, b, sep) in removals {
            g.remove(a, b);
            seps[a][b] = Some(sep.clone());
            seps[b][a] = Some(sep);
        }
    }
    colliders(&mut g, &seps);
    // Possible-D-SEP search can remove edges missed by adjacency search.
    let snapshot = g.clone();
    let mut removals = vec![];
    for a in 0..n {
        for b in a + 1..n {
            if !snapshot.adjacent(a, b) {
                continue;
            }
            for (from, exclude) in [
                (a, b),
                (b, a),
            ] {
                let candidates = possible_dsep(&snapshot, from, exclude, cfg.max_path_length);
                if let Some(sep) = separator(&mut ci, a, b, &candidates, cfg)? {
                    removals.push((a, b, sep));
                    break;
                }
            }
        }
    }
    for (a, b, sep) in removals {
        g.remove(a, b);
        seps[a][b] = Some(sep.clone());
        seps[b][a] = Some(sep);
    }
    for a in 0..n {
        for b in 0..n {
            if g.adjacent(a, b) {
                g.marks[a][b] = Some(Endpoint::Circle);
            }
        }
    }
    colliders(&mut g, &seps);
    orient(&mut g, &seps, cfg)?;
    Ok(g.result(&frame.columns, ci.count))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a sparse endpoint graph from explicitly marked edges.
    fn graph(n: usize, edges: &[(usize, usize, Endpoint, Endpoint)]) -> Pag {
        let mut g = Pag::complete(n);
        for a in 0..n {
            for b in 0..n {
                g.remove(a, b);
            }
        }
        for &(a, b, x, y) in edges {
            g.marks[a][b] = Some(x);
            g.marks[b][a] = Some(y);
        }
        g
    }

    #[test]
    fn collider_and_propagation() {
        use Endpoint::*;
        let mut g = graph(
            4,
            &[
                (0, 1, Circle, Circle),
                (2, 1, Circle, Circle),
                (1, 3, Circle, Circle),
            ]
        );
        let mut sep = vec![vec![None;4];4];
        sep[0][2] = Some(vec![]);
        sep[2][0] = Some(vec![]);
        colliders(&mut g, &sep);
        assert!(g.at(1, 0, Arrow) && g.at(1, 2, Arrow));
        orient(&mut g, &sep, &FciConfig::default()).unwrap();
        assert!(g.directed(1, 3));
    }

    #[test]
    fn directed_path_rule() {
        use Endpoint::*;
        let mut g = graph(
            3,
            &[
                (0, 1, Tail, Arrow),
                (1, 2, Tail, Arrow),
                (0, 2, Circle, Arrow),
            ]
        );
        orient(&mut g, &vec![vec![None;3];3], &FciConfig::default()).unwrap();
        assert!(g.directed(0, 2));
    }

    #[test]
    fn circle_cycle_rule() {
        use Endpoint::*;
        let mut g = graph(
            4,
            &[
                (0, 1, Circle, Circle),
                (1, 2, Circle, Circle),
                (2, 3, Circle, Circle),
                (3, 0, Circle, Circle),
            ]
        );
        orient(&mut g, &vec![vec![None;4];4], &FciConfig::default()).unwrap();
        for (a, b) in [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
        ] {
            assert!(g.at(a, b, Tail) && g.at(b, a, Tail));
        }
    }

    #[test]
    fn independent_columns_are_removed() {
        let frame = Frame {
            columns: vec!["x".into(), "y".into()],
            rows: (0..128)
                .map(|i|
                    vec![
                        if (i & 1) == 0 {
                            -1.0
                        } else {
                            1.0
                        },
                        if (i & 2) == 0 {
                            -1.0
                        } else {
                            1.0
                        }
                    ]
                )
                .collect(),
        };
        let result = fci(&frame, &FciConfig::default()).unwrap();
        assert!(result.edges.is_empty());
        assert_eq!(result.independence_tests, 1);
    }

    #[test]
    fn correlated_columns_keep_uncertainty() {
        let frame = Frame {
            columns: vec!["x".into(), "y".into()],
            rows: (0..100)
                .map(|i| {
                    let x = i as f64;
                    vec![x, 2.0 * x + ((i % 3) as f64)]
                })
                .collect(),
        };
        let result = fci(&frame, &FciConfig::default()).unwrap();
        assert_eq!(result.edges.len(), 1);
        assert_eq!(result.edges[0].at_a, Endpoint::Circle);
        assert_eq!(result.edges[0].at_b, Endpoint::Circle);
    }

    #[test]
    fn rejects_invalid_inputs_and_limits() {
        let frame = Frame {
            columns: vec!["x".into(), "y".into()],
            rows: (0..20).map(|i| vec![i as f64, (i % 3) as f64]).collect(),
        };
        let mut cfg = FciConfig::default();
        cfg.alpha = f64::NAN;
        assert!(fci(&frame, &cfg).is_err());
        cfg = FciConfig::default();
        cfg.max_tests = 0;
        assert!(fci(&frame, &cfg).is_err());
        cfg = FciConfig::default();
        cfg.max_path_states = 0;
        assert!(fci(&frame, &cfg).is_err());
        let mut constant = frame;
        constant.rows.iter_mut().for_each(|r| {
            r[0] = 1.0;
        });
        assert!(fci(&constant, &FciConfig::default()).is_err());
    }
}
