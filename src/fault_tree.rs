//! Static fault trees for ITSM service failures.
//!
//! Basic events are identified by incident or failure-mode keys. Repeated
//! references denote the same event. Use analyze_joint for dependent events
//! represented by weighted joint scenarios.
use crate::Result;
use serde::{ Deserialize, Serialize };
use std::collections::{ BTreeMap, BTreeSet };

/// An ITSM incident mapped to a failure mode and observation window.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IncidentRecord {
    /// Unique ITSM ticket identifier used to detect conflicting records.
    pub incident_id: String,
    /// Basic event ID in the fault tree, such as "database_unavailable".
    pub failure_mode: String,
    /// Exposure window containing the incident, such as a calendar day.
    pub window_id: String,
}

/// Estimate per-window probabilities from distinct exposed windows.
///
/// Multiple tickets for the same mode in one window count once. Windows with
/// no incidents must also be supplied. This estimates marginal probabilities;
/// it does not establish independence between failure modes.
pub fn estimate_probabilities(
    incidents: &[IncidentRecord],
    windows: &[String]
) -> Result<BTreeMap<String, f64>> {
    let exposure: BTreeSet<_> = windows.iter().map(String::as_str).collect();
    if
        exposure.is_empty() ||
        exposure.len() != windows.len() ||
        exposure.iter().any(|w| w.is_empty())
    {
        return Err("exposure windows must be nonempty and unique".into());
    }
    let mut seen: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    let mut ids = BTreeMap::new();
    for incident in incidents {
        // Reject unknown windows and conflicting IDs before counting occurrences.
        if
            incident.incident_id.is_empty() ||
            incident.failure_mode.is_empty() ||
            !exposure.contains(incident.window_id.as_str())
        {
            return Err("incident has invalid ID, failure mode or window".into());
        }
        let pair = (incident.failure_mode.as_str(), incident.window_id.as_str());
        if let Some(previous) = ids.insert(incident.incident_id.as_str(), pair) {
            if previous != pair {
                return Err("conflicting records for incident ID".into());
            }
        }
        seen.entry(pair.0).or_default().insert(pair.1);
    }
    // Divide distinct affected windows by all exposed windows, including quiet ones.
    Ok(
        seen
            .into_iter()
            .map(|(mode, w)| (mode.to_owned(), (w.len() as f64) / (exposure.len() as f64)))
            .collect()
    )
}

/// A basic failure event or a Boolean gate.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Node {
    /// An atomic failure mode with an estimated probability in [0, 1].
    Event {
        probability: f64,
    },
    /// Failure occurs if any child occurs.
    Or {
        children: Vec<String>,
    },
    /// Failure occurs if all children occur.
    And {
        children: Vec<String>,
    },
    /// Failure occurs if at least k distinct children occur.
    AtLeast {
        k: usize,
        children: Vec<String>,
    },
}
impl Node {
    /// Return referenced node IDs.
    fn children(&self) -> &[String] {
        match self {
            Self::Event { .. } => &[],
            Self::Or { children } | Self::And { children } | Self::AtLeast { children, .. } =>
                children,
        }
    }
}

/// Named fault tree. IDs can reference ITSM failure modes or service incidents.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FaultTree {
    /// ID of the top-level service failure.
    pub top: String,
    /// Nodes indexed by unique IDs.
    pub nodes: BTreeMap<String, Node>,
}

/// Bounds for exact analysis.
#[derive(Clone, Debug)]
pub struct AnalysisConfig {
    /// Maximum reachable basic events to analyze.
    pub max_events: usize,
    /// Maximum Boolean assignments for independent exact analysis.
    pub max_states: usize,
    /// Maximum intermediate cut sets for joint analysis.
    pub max_cut_sets: usize,
}
impl Default for AnalysisConfig {
    /// Use a conservative enumeration limit.
    fn default() -> Self {
        Self { max_events: 16, max_states: 65_536, max_cut_sets: 10_000 }
    }
}

/// A possible joint outcome. Omitted basic events are considered absent.
/// Weights may be counts or probabilities and are normalized by the analyzer.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JointScenario {
    pub active: BTreeSet<String>,
    pub weight: f64,
}

/// Build an empirical joint distribution from equal-duration exposure windows.
/// Every window must be supplied, including windows without incidents.
pub fn joint_from_incidents(
    incidents: &[IncidentRecord],
    windows: &[String]
) -> Result<Vec<JointScenario>> {
    estimate_probabilities(incidents, windows)?;
    // Start with every window so incident-free periods remain in the distribution.
    let mut by_window: BTreeMap<&str, BTreeSet<String>> = windows
        .iter()
        .map(|w| (w.as_str(), BTreeSet::new()))
        .collect();
    for incident in incidents {
        by_window
            .get_mut(incident.window_id.as_str())
            .unwrap()
            .insert(incident.failure_mode.clone());
    }
    let mut counts: BTreeMap<BTreeSet<String>, usize> = BTreeMap::new();
    // Compress identical active-event combinations into weighted scenarios.
    for active in by_window.into_values() {
        *counts.entry(active).or_default() += 1;
    }
    Ok(
        counts
            .into_iter()
            .map(|(active, n)| JointScenario { active, weight: n as f64 })
            .collect()
    )
}

/// Exact top-event probability and minimal sufficient sets of basic events.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Analysis {
    /// Probability of the top event under the selected probability model.
    pub top_probability: f64,
    /// Smallest event combinations sufficient to trigger the top event.
    pub minimal_cut_sets: Vec<Vec<String>>,
    /// Probability decrease if each event were prevented, holding others fixed.
    pub risk_reduction: BTreeMap<String, f64>,
}

impl FaultTree {
    /// Analyze an explicit joint distribution, including dependent basic events.
    ///
    /// Event probabilities stored in nodes are validated but joint weights
    /// determine the result. Risk reduction is a counterfactual that forces one
    /// event off while holding other sampled events fixed.
    pub fn analyze_joint(
        &self,
        scenarios: &[JointScenario],
        config: &AnalysisConfig
    ) -> Result<Analysis> {
        self.validate()?;
        if config.max_events == 0 || config.max_cut_sets == 0 {
            return Err("invalid joint analysis limits".into());
        }
        let mut seen = BTreeSet::new();
        let mut events = BTreeSet::new();
        let mut stack = vec![self.top.as_str()];
        // Traverse only the portion of the tree reachable from the top event.
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            let node = &self.nodes[id];
            if matches!(node, Node::Event { .. }) {
                events.insert(id.to_owned());
            }
            stack.extend(node.children().iter().map(String::as_str));
        }
        if events.len() > config.max_events {
            return Err("fault tree event limit exceeded".into());
        }
        let total: f64 = scenarios
            .iter()
            .map(|s| s.weight)
            .sum();
        // Reject invalid weights and references to gates or unknown event IDs.
        if
            scenarios.is_empty() ||
            !total.is_finite() ||
            total <= 0.0 ||
            scenarios
                .iter()
                .any(
                    |s|
                        !s.weight.is_finite() ||
                        s.weight < 0.0 ||
                        s.active
                            .iter()
                            .any(|id| !matches!(self.nodes.get(id), Some(Node::Event { .. })))
                )
        {
            return Err("invalid joint scenarios or weights".into());
        }
        // Memoization evaluates shared gates once per scenario and intervention.
        fn eval(
            tree: &FaultTree,
            id: &str,
            active: &BTreeSet<String>,
            off: Option<&str>,
            memo: &mut BTreeMap<String, bool>
        ) -> bool {
            if let Some(&v) = memo.get(id) {
                return v;
            }
            let value = match &tree.nodes[id] {
                Node::Event { .. } => Some(id) != off && active.contains(id),
                Node::Or { children } => children.iter().any(|c| eval(tree, c, active, off, memo)),
                Node::And { children } => children.iter().all(|c| eval(tree, c, active, off, memo)),
                Node::AtLeast { k, children } =>
                    children
                        .iter()
                        .filter(|c| eval(tree, c, active, off, memo))
                        .count() >= *k,
            };
            memo.insert(id.to_owned(), value);
            value
        }
        type Cuts = Vec<BTreeSet<String>>;
        // A superset of an existing cut cannot be minimal. Remove supersets
        // when a smaller cut is discovered.
        fn insert_minimal(out: &mut Cuts, cut: BTreeSet<String>, limit: usize) -> Result<()> {
            if out.iter().any(|existing| existing.is_subset(&cut)) {
                return Ok(());
            }
            out.retain(|existing| !cut.is_subset(existing));
            if out.len() >= limit {
                return Err("fault tree cut-set limit exceeded".into());
            }
            out.push(cut);
            Ok(())
        }
        fn cuts(
            tree: &FaultTree,
            id: &str,
            limit: usize,
            memo: &mut BTreeMap<String, Cuts>
        ) -> Result<Cuts> {
            if let Some(v) = memo.get(id) {
                return Ok(v.clone());
            }
            let result = match &tree.nodes[id] {
                Node::Event { .. } => vec![BTreeSet::from([id.to_owned()])],
                node => {
                    let children = node.children();
                    let k = match node {
                        Node::Or { .. } => 1,
                        Node::And { .. } => children.len(),
                        Node::AtLeast { k, .. } => *k,
                        _ => unreachable!(),
                    };
                    // Dynamic programming over children, pruning supersets at each step.
                    let mut levels: Vec<Cuts> = vec![vec![];k+1];
                    levels[0].push(BTreeSet::new());
                    for (i, child) in children.iter().enumerate() {
                        let child_cuts = cuts(tree, child, limit, memo)?;
                        // Walk levels backwards so each child contributes at most
                        // once to the threshold count.
                        for level in (1..=k.min(i + 1)).rev() {
                            let previous = levels[level - 1].clone();
                            for a in &previous {
                                for b in &child_cuts {
                                    insert_minimal(
                                        &mut levels[level],
                                        a.union(b).cloned().collect(),
                                        limit
                                    )?;
                                }
                            }
                        }
                    }
                    levels.pop().unwrap()
                }
            };
            memo.insert(id.to_owned(), result.clone());
            Ok(result)
        }
        let mut cut_sets = cuts(self, &self.top, config.max_cut_sets, &mut BTreeMap::new())?;
        cut_sets.sort();
        let mut probability = 0.0;
        let mut reduction: BTreeMap<String, f64> = events
            .iter()
            .map(|e| (e.clone(), 0.0))
            .collect();
        for s in scenarios {
            if s.weight == 0.0 || !eval(self, &self.top, &s.active, None, &mut BTreeMap::new()) {
                continue;
            }
            let weight = s.weight / total;
            probability += weight;
            // Measure the probability mass where disabling an active event
            // prevents the top failure, keeping other events unchanged.
            for id in s.active.intersection(&events) {
                if !eval(self, &self.top, &s.active, Some(id), &mut BTreeMap::new()) {
                    *reduction.get_mut(id).unwrap() += weight;
                }
            }
        }
        Ok(Analysis {
            top_probability: probability.clamp(0.0, 1.0),
            minimal_cut_sets: cut_sets
                .into_iter()
                .map(|s| s.into_iter().collect())
                .collect(),
            risk_reduction: reduction,
        })
    }

    /// Validate references, gate arity, probabilities and cycles reachable from top.
    pub fn validate(&self) -> Result<()> {
        // The active set detects back edges. The done set avoids revisiting
        // shared subtrees that have already been validated.
        fn visit(
            tree: &FaultTree,
            id: &str,
            active: &mut BTreeSet<String>,
            done: &mut BTreeSet<String>
        ) -> Result<()> {
            if done.contains(id) {
                return Ok(());
            }
            if !active.insert(id.to_owned()) {
                return Err(format!("fault tree cycle at {id}"));
            }
            let node = tree.nodes.get(id).ok_or_else(|| format!("unknown node {id}"))?;
            match node {
                Node::Event { probability } if
                    !probability.is_finite() ||
                    !(0.0..=1.0).contains(probability)
                => {
                    return Err(format!("invalid probability for {id}"));
                }
                Node::Or { children } | Node::And { children } | Node::AtLeast { children, .. } => {
                    if
                        children.is_empty() ||
                        children.iter().collect::<BTreeSet<_>>().len() != children.len()
                    {
                        return Err(format!("empty or duplicate children for {id}"));
                    }
                    if let Node::AtLeast { k, .. } = node {
                        if *k == 0 || *k > children.len() {
                            return Err(format!("invalid threshold for {id}"));
                        }
                    }
                }
                _ => {}
            }
            for child in node.children() {
                visit(tree, child, active, done)?;
            }
            active.remove(id);
            done.insert(id.to_owned());
            Ok(())
        }
        visit(self, &self.top, &mut BTreeSet::new(), &mut BTreeSet::new())
    }

    /// Analyze independent events by enumerating all Boolean assignments.
    /// Shared events are counted once. Use analyze_joint for dependent events.
    pub fn analyze(&self, config: &AnalysisConfig) -> Result<Analysis> {
        self.validate()?;
        if config.max_events == 0 || config.max_states == 0 {
            return Err("invalid analysis limits".into());
        }
        fn collect(
            tree: &FaultTree,
            id: &str,
            seen: &mut BTreeSet<String>,
            events: &mut BTreeSet<String>
        ) {
            if !seen.insert(id.to_owned()) {
                return;
            }
            let node = &tree.nodes[id];
            if matches!(node, Node::Event { .. }) {
                events.insert(id.to_owned());
            }
            for child in node.children() {
                collect(tree, child, seen, events);
            }
        }
        let mut events = BTreeSet::new();
        collect(self, &self.top, &mut BTreeSet::new(), &mut events);
        if events.len() > config.max_events {
            return Err("fault tree event limit exceeded".into());
        }
        let events: Vec<_> = events.into_iter().collect();
        let indices: BTreeMap<_, _> = events
            .iter()
            .enumerate()
            .map(|(i, id)| (id.as_str(), i))
            .collect();
        let probabilities: Vec<_> = events
            .iter()
            .map(|id| {
                match self.nodes[id] {
                    Node::Event { probability } => probability,
                    _ => unreachable!(),
                }
            })
            .collect();
        fn eval(
            tree: &FaultTree,
            id: &str,
            mask: usize,
            indices: &BTreeMap<&str, usize>,
            memo: &mut BTreeMap<String, bool>
        ) -> bool {
            if let Some(&v) = memo.get(id) {
                return v;
            }
            let value = match &tree.nodes[id] {
                Node::Event { .. } => (mask & (1usize << indices[id])) != 0,
                Node::Or { children } =>
                    children.iter().any(|c| eval(tree, c, mask, indices, memo)),
                Node::And { children } =>
                    children.iter().all(|c| eval(tree, c, mask, indices, memo)),
                Node::AtLeast { k, children } =>
                    children
                        .iter()
                        .filter(|c| eval(tree, c, mask, indices, memo))
                        .count() >= *k,
            };
            memo.insert(id.to_owned(), value);
            value
        }
        let size = (1usize)
            .checked_shl(u32::try_from(events.len()).map_err(|_| "too many events")?)
            .filter(|&n| n <= config.max_states)
            .ok_or("exact state limit exceeded; use analyze_joint")?;
        // The state budget bounds the exponential size of this allocation.
        let mut failed = vec![false;size];
        let mut cuts = vec![];
        let mut top_probability = 0.0;
        let mut prevented = vec![0.;events.len()];
        for mask in 0..size {
            if !eval(self, &self.top, mask, &indices, &mut BTreeMap::new()) {
                continue;
            }
            failed[mask] = true;
            // Monotonic gates make immediate subsets sufficient for minimality.
            if (0..events.len()).all(|i| ((mask & (1 << i)) == 0 || !failed[mask ^ (1 << i)])) {
                cuts.push(
                    (0..events.len())
                        .filter(|&i| (mask & (1 << i)) != 0)
                        .map(|i| events[i].clone())
                        .collect()
                );
            }
            // Multiplication is valid here because this method assumes independence.
            let weight: f64 = probabilities
                .iter()
                .enumerate()
                .map(|(i, &p)| if (mask & (1 << i)) != 0 { p } else { 1.0 - p })
                .product();
            top_probability += weight;
            for (i, &p) in probabilities.iter().enumerate() {
                if (mask & (1 << i)) != 0 && p > 0.0 {
                    // Evaluate the same assignment with event i forced off.
                    let off = mask ^ (1 << i);
                    if !eval(self, &self.top, off, &indices, &mut BTreeMap::new()) {
                        prevented[i] += weight;
                    }
                }
            }
        }
        Ok(Analysis {
            top_probability: top_probability.clamp(0.0, 1.0),
            minimal_cut_sets: cuts,
            risk_reduction: events.into_iter().zip(prevented).collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tree(top: Node) -> FaultTree {
        FaultTree {
            top: "top".into(),
            nodes: BTreeMap::from([
                ("a".into(), Node::Event { probability: 0.1 }),
                ("b".into(), Node::Event { probability: 0.2 }),
                ("top".into(), top),
            ]),
        }
    }
    fn children() -> Vec<String> {
        vec!["a".into(), "b".into()]
    }
    #[test]
    fn or_and_probabilities() {
        let or = tree(Node::Or { children: children() }).analyze(&Default::default()).unwrap();
        assert!((or.top_probability - 0.28).abs() < 1e-12);
        assert_eq!(or.minimal_cut_sets.len(), 2);
        assert!((or.risk_reduction["a"] - 0.08).abs() < 1e-12);
        let and = tree(Node::And { children: children() }).analyze(&Default::default()).unwrap();
        assert!((and.top_probability - 0.02).abs() < 1e-12);
        assert_eq!(and.minimal_cut_sets, vec![children()]);
    }
    #[test]
    fn threshold_and_shared_events() {
        let mut t = tree(Node::AtLeast {
            k: 2,
            children: vec!["a".into(), "b".into(), "gate".into()],
        });
        t.nodes.insert("gate".into(), Node::Or { children: children() });
        let a = t.analyze(&Default::default()).unwrap();
        assert!((a.top_probability - 0.28).abs() < 1e-12);
        assert_eq!(a.minimal_cut_sets.len(), 2);
    }
    #[test]
    fn rejects_cycles_missing_nodes_and_limits() {
        let mut t = tree(Node::Or { children: vec!["top".into()] });
        assert!(t.validate().is_err());
        t.nodes.remove("top");
        assert!(t.validate().is_err());
        let t = tree(Node::And { children: children() });
        assert!(t.analyze(&(AnalysisConfig { max_events: 1, ..Default::default() })).is_err());
    }
    #[test]
    fn rejects_invalid_probabilities_and_thresholds() {
        let mut t = tree(Node::AtLeast { k: 3, children: children() });
        assert!(t.validate().is_err());
        t.nodes.insert("top".into(), Node::Or { children: children() });
        t.nodes.insert("a".into(), Node::Event { probability: f64::NAN });
        assert!(t.validate().is_err());
    }
    #[test]
    fn incident_windows_deduplicate_tickets() {
        let records = vec![
            IncidentRecord {
                incident_id: "INC1".into(),
                failure_mode: "db".into(),
                window_id: "w1".into(),
            },
            IncidentRecord {
                incident_id: "INC2".into(),
                failure_mode: "db".into(),
                window_id: "w1".into(),
            }
        ];
        let p = estimate_probabilities(&records, &["w1".into(), "w2".into()]).unwrap();
        assert_eq!(p["db"], 0.5);
        assert!(estimate_probabilities(&records, &["w2".into()]).is_err());
    }
    #[test]
    fn correlated_events_use_joint_weights() {
        let t = tree(Node::And { children: children() });
        let scenarios = vec![
            JointScenario { active: BTreeSet::from(["a".into(), "b".into()]), weight: 10.0 },
            JointScenario { active: BTreeSet::new(), weight: 90.0 }
        ];
        let a = t.analyze_joint(&scenarios, &Default::default()).unwrap();
        assert!((a.top_probability - 0.1).abs() < 1e-12);
        assert!((a.risk_reduction["a"] - 0.1).abs() < 1e-12);
        assert_eq!(a.minimal_cut_sets, vec![children()]);
        assert!((t.analyze(&Default::default()).unwrap().top_probability - 0.02).abs() < 1e-12);
    }
    #[test]
    fn joint_supports_more_than_twenty_events() {
        let children: Vec<_> = (0..30).map(|i| format!("e{i}")).collect();
        let mut nodes: BTreeMap<_, _> = children
            .iter()
            .map(|id| (id.clone(), Node::Event { probability: 0.1 }))
            .collect();
        nodes.insert("top".into(), Node::Or { children: children.clone() });
        let t = FaultTree { top: "top".into(), nodes };
        let config = AnalysisConfig { max_events: 100, ..Default::default() };
        let a = t
            .analyze_joint(
                &[
                    JointScenario {
                        active: BTreeSet::from(["e0".into()]),
                        weight: 1.0,
                    },
                ],
                &config
            )
            .unwrap();
        assert_eq!(a.minimal_cut_sets.len(), 30);
        assert_eq!(a.top_probability, 1.0);
        assert!(t.analyze(&config).is_err());
    }
    #[test]
    fn rejects_invalid_joint_and_cut_budget() {
        let t = tree(Node::Or { children: children() });
        let bad = [JointScenario { active: BTreeSet::from(["unknown".into()]), weight: 1.0 }];
        assert!(t.analyze_joint(&bad, &Default::default()).is_err());
        let good = [JointScenario { active: BTreeSet::new(), weight: 1.0 }];
        assert!(
            t
                .analyze_joint(&good, &(AnalysisConfig { max_cut_sets: 1, ..Default::default() }))
                .is_err()
        );
    }
    #[test]
    fn joint_windows_preserve_cooccurrence() {
        let records = vec![
            IncidentRecord {
                incident_id: "1".into(),
                failure_mode: "a".into(),
                window_id: "w1".into(),
            },
            IncidentRecord {
                incident_id: "2".into(),
                failure_mode: "b".into(),
                window_id: "w1".into(),
            }
        ];
        let s = joint_from_incidents(&records, &["w1".into(), "w2".into()]).unwrap();
        let a = tree(Node::And { children: children() })
            .analyze_joint(&s, &Default::default())
            .unwrap();
        assert_eq!(a.top_probability, 0.5);
    }
}
