//! Metric root cause analysis using statistical and causal methods.
//!
//! Frames store time-ordered samples in rows and named metrics in columns.
//! Graph edges point from a cause to its effect. Start with [`json::analyze_str`]
//! for JSON input or use the typed analyzers directly.
/// Statistical anomaly detection and descriptive statistics.
pub mod stats;
/// Named causal graphs, traversal, and graph evaluation.
pub mod graph;
/// Root-cause ranking algorithms and their configurations.
pub mod analyzers;
/// Causal graph discovery and domain constraints.
pub mod discovery;
/// Synthetic structural causal data and interventions.
pub mod simulation;
/// Localized conditional-independence root-cause discovery.
pub mod rcd;
/// Metric scaling, discretization, and filtering.
pub mod transform;
/// JSON adapters for frames and analysis requests.
pub mod json;

/// Library result type with a human-readable error message.
pub type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
/// A time-ordered table of named numeric metrics. Each row is one observation.
pub struct Frame {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<f64>>,
}
/// Validation and accessors for metric frames.
impl Frame {
    /// Check that the frame is nonempty, rectangular, finite, and has unique column names.
    pub fn validate(&self) -> Result<()> {
        use std::collections::HashSet;
        if self.columns.is_empty() || self.rows.is_empty() {
            return Err("empty frame".into());
        }
        if self.columns.iter().collect::<HashSet<_>>().len() != self.columns.len() {
            return Err("duplicate column names".into());
        }
        if
            self.rows
                .iter()
                .any(|r| (r.len() != self.columns.len() || r.iter().any(|v| !v.is_finite())))
        {
            return Err("rows must have equal width and finite values".into());
        }
        Ok(())
    }
    /// Copy one metric column. The index must be within the column range.
    pub fn column(&self, i: usize) -> Vec<f64> {
        self.rows
            .iter()
            .map(|r| r[i])
            .collect()
    }
    /// Validate both frames and require identical column names and order.
    pub fn compatible(&self, other: &Self) -> Result<()> {
        self.validate()?;
        other.validate()?;
        if self.columns != other.columns {
            return Err("column names and order must match".into());
        }
        Ok(())
    }
}
/// Write a trusted, version-specific binary model to a file.
pub fn save<T: serde::Serialize>(model: &T, path: &std::path::Path) -> Result<()> {
    use std::io::Write;
    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut writer = std::io::BufWriter::new(file);
    bincode::serialize_into(&mut writer, model).map_err(|e| e.to_string())?;
    writer.flush().map_err(|e| e.to_string())
}
/// Read a trusted binary model of the requested type from a file.
pub fn load<T: serde::de::DeserializeOwned>(path: &std::path::Path) -> Result<T> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    bincode::deserialize_from(std::io::BufReader::new(file)).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame() -> Frame {
        Frame { columns: vec!["a".into(), "b".into()], rows: vec![vec![1.0, 2.0], vec![3.0, 4.0]] }
    }
    #[test]
    fn validates_shape_names_and_finite_values() {
        let f = frame();
        assert!(f.validate().is_ok());
        let mut bad = f.clone();
        bad.rows[0].pop();
        assert!(bad.validate().is_err());
        bad = f.clone();
        bad.columns[1] = "a".into();
        assert!(bad.validate().is_err());
        bad = f;
        bad.rows[0][0] = f64::NAN;
        assert!(bad.validate().is_err());
    }
    #[test]
    fn compatibility_requires_column_order() {
        let f = frame();
        let mut other = f.clone();
        other.columns.swap(0, 1);
        assert!(f.compatible(&other).is_err());
    }
    #[test]
    fn binary_round_trip() {
        let path = std::env::temp_dir().join(format!("causalens-frame-{}.bin", std::process::id()));
        save(&frame(), &path).unwrap();
        let restored: Frame = load(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(restored.rows, frame().rows);
        assert_eq!(restored.columns, frame().columns);
    }
}
