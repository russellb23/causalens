//! JSON adapters for library callers. No server or command-line interface is required.
use crate::{
    Frame,
    Result,
    analyzers::{ Cause, HypothesisTesting, RandomWalk, WalkConfig },
    graph::Graph,
    stats::{ DetectionResults, DetectorConfig, StatsDetector },
};
use serde::{ Deserialize, Serialize };
use std::collections::BTreeMap;

/// Deserialize a Serde-compatible type from JSON text.
///
/// Syntax and type errors include the JSON line and column.
pub fn from_str<T: serde::de::DeserializeOwned>(input: &str) -> Result<T> {
    serde_json::from_str(input).map_err(|e| e.to_string())
}
/// Serialize a value to compact JSON text.
pub fn to_string<T: Serialize>(value: &T) -> Result<String> {
    serde_json::to_string(value).map_err(|e| e.to_string())
}
/// A frame accepts either { "columns": [...], "rows": [[...], ...] }
/// or an array of objects with numeric metric values.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
/// JSON representation of a metric table or array of numeric records.
pub enum JsonFrame {
    Table(Frame),
    Records(Vec<BTreeMap<String, f64>>),
}
/// Convert supported JSON frame representations to validated metric tables.
impl JsonFrame {
    /// Record keys are sorted for deterministic column order. All records must
    /// contain exactly the same keys. Table input preserves explicit order.
    /// Validate the JSON data and convert it into a frame.
    pub fn into_frame(self) -> Result<Frame> {
        let frame = match self {
            Self::Table(f) => f,
            Self::Records(records) => {
                let first = records.first().ok_or("empty records")?;
                let columns: Vec<_> = first.keys().cloned().collect();
                let mut rows = Vec::with_capacity(records.len());
                for record in &records {
                    if
                        record.len() != columns.len() ||
                        columns.iter().any(|k| !record.contains_key(k))
                    {
                        return Err("all records must contain the same metric keys".into());
                    }
                    rows.push(
                        columns
                            .iter()
                            .map(|k| record[k])
                            .collect()
                    );
                }
                Frame { columns, rows }
            }
        };
        frame.validate()?;
        Ok(frame)
    }
}
/// Parse and validate a frame from JSON text.
pub fn frame_from_str(input: &str) -> Result<Frame> {
    from_str::<JsonFrame>(input)?.into_frame()
}

#[derive(Clone, Debug, Deserialize, Serialize)]
/// JSON input containing normal and incident windows and optional graph and configuration.
pub struct AnalysisInput {
    pub normal: JsonFrame,
    pub incident: JsonFrame,
    #[serde(default)]
    pub graph: Option<Graph>,
    #[serde(default)]
    pub detector: Option<DetectorConfig>,
    #[serde(default)]
    pub walk: Option<WalkConfig>,
}
#[derive(Debug, Serialize)]
/// Detection results and optional random-walk and hypothesis-testing rankings.
pub struct AnalysisOutput {
    pub detection: DetectionResults,
    pub random_walk: Option<Vec<Cause>>,
    pub hypothesis_testing: Option<Vec<Cause>>,
}
/// Detect anomalies and optionally rank causes using the supplied causal DAG.
///
/// Normal and incident frames must share the same columns and order.
/// Returns an error if the frames, graph, or configuration are invalid.
pub fn analyze(input: AnalysisInput) -> Result<AnalysisOutput> {
    let normal = input.normal.into_frame()?;
    let incident = input.incident.into_frame()?;
    normal.compatible(&incident)?;
    let detector = StatsDetector::train(&normal, input.detector.unwrap_or_default())?;
    let detection = detector.predict(&incident)?;
    let (random_walk, hypothesis_testing) = if let Some(graph) = input.graph {
        graph.check_frame(&normal)?;
        graph.order()?;
        let walk = if detection.anomalous_metrics.is_empty() {
            Some(vec![])
        } else {
            Some(
                (RandomWalk {
                    graph: graph.clone(),
                    config: input.walk.unwrap_or_default(),
                }).find_root_causes(&incident, &detection.anomalous_metrics)?
            )
        };
        let ht = HypothesisTesting::train(graph, &normal, "max", 3)?.find_root_causes(
            &incident,
            false,
            None
        )?;
        (walk, Some(ht))
    } else {
        (None, None)
    };
    Ok(AnalysisOutput { detection, random_walk, hypothesis_testing })
}
/// Parse JSON text and run the analysis pipeline.
pub fn analyze_str(input: &str) -> Result<AnalysisOutput> {
    analyze(from_str(input)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_both_frame_formats() {
        let records = frame_from_str(r#"[{"b":2,"a":1},{"a":3,"b":4}]"#).unwrap();
        assert_eq!(records.columns, vec!["a", "b"]);
        assert_eq!(records.rows[1], vec![3.0, 4.0]);
        let table = frame_from_str(r#"{"columns":["b","a"],"rows":[[2,1]]}"#).unwrap();
        assert_eq!(table.columns, vec!["b", "a"]);
    }
    #[test]
    fn rejects_invalid_json_and_inconsistent_records() {
        assert!(frame_from_str("{").is_err());
        assert!(frame_from_str(r#"[{"a":1},{"b":2}]"#).is_err());
        assert!(frame_from_str(r#"{"columns":["a"],"rows":[[1,2]]}"#).is_err());
    }
    #[test]
    fn analyzes_graph_and_serializes_results() {
        let input =
            r#"{
          "normal":[{"a":1,"b":2},{"a":2,"b":4},{"a":3,"b":6}],
          "incident":[{"a":20,"b":40},{"a":21,"b":42}],
          "graph":{"nodes":["a","b"],"edges":[["a","b"]]},
          "walk":{"num_repeats":10,"seed":1}
        }"#;
        let result = analyze_str(input).unwrap();
        assert!(result.random_walk.is_some());
        assert!(result.hypothesis_testing.is_some());
        assert!(to_string(&result).unwrap().contains("detection"));
    }
    #[test]
    fn detects_graph_column_mismatch() {
        let input =
            r#"{
          "normal":[{"a":1}],"incident":[{"a":2}],
          "graph":{"nodes":["b"],"edges":[]}
        }"#;
        assert!(analyze_str(input).is_err());
    }
}
