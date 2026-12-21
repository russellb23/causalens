use crate::{ Frame, Result };
use serde::{ Deserialize, Serialize };
use std::collections::BTreeMap;

/// Compute the arithmetic mean, returning zero for an empty slice.
pub fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / (x.len().max(1) as f64)
}
/// Compute population variance.
pub fn variance(x: &[f64]) -> f64 {
    let m = mean(x);
    x
        .iter()
        .map(|v| (v - m).powi(2))
        .sum::<f64>() / (x.len().max(1) as f64)
}
/// Compute a linearly interpolated quantile with q clamped to [0, 1].
pub fn quantile(x: &[f64], q: f64) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    let mut s = x.to_vec();
    s.sort_by(f64::total_cmp);
    let p = q.clamp(0.0, 1.0) * ((s.len() - 1) as f64);
    let i = p.floor() as usize;
    let j = p.ceil() as usize;
    s[i] + (s[j] - s[i]) * (p - (i as f64))
}
/// Compute Pearson correlation, returning zero for incompatible or constant series.
pub fn correlation(x: &[f64], y: &[f64]) -> f64 {
    if x.len() != y.len() || x.len() < 2 {
        return 0.0;
    }
    let (a, b) = (mean(x), mean(y));
    let (mut xx, mut yy, mut xy) = (0.0, 0.0, 0.0);
    for (&u, &v) in x.iter().zip(y) {
        let (u, v) = (u - a, v - b);
        xx += u * u;
        yy += v * v;
        xy += u * v;
    }
    if xx * yy <= 1e-24 {
        0.0
    } else {
        (xy / (xx * yy).sqrt()).clamp(-1.0, 1.0)
    }
}
/// Compute a trailing moving average.
fn smooth(x: &[f64], window: usize) -> Vec<f64> {
    let mut sum = 0.0;
    let mut out = Vec::with_capacity(x.len());
    for (i, &v) in x.iter().enumerate() {
        sum += v;
        if i > window {
            sum -= x[i - window - 1];
        }
        out.push(sum / ((i.min(window) + 1) as f64));
    }
    out
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
/// Configuration for statistical bounds and anomaly score windows.
pub struct DetectorConfig {
    pub default_sigma: f64,
    pub thres_win_size: usize,
    pub thres_reduce_func: String,
    pub score_win_size: usize,
    pub anomaly_threshold: f64,
    pub sigmas: BTreeMap<String, f64>,
    pub manual_thresholds: BTreeMap<String, (f64, f64)>,
    pub custom_win_sizes: BTreeMap<String, usize>,
    pub custom_anomaly_thresholds: BTreeMap<String, f64>,
}
/// Construct default statistical detector settings.
impl Default for DetectorConfig {
    /// Return the default detector configuration.
    fn default() -> Self {
        Self {
            default_sigma: 4.0,
            thres_win_size: 5,
            thres_reduce_func: "mean".into(),
            score_win_size: 3,
            anomaly_threshold: 0.5,
            sigmas: Default::default(),
            manual_thresholds: Default::default(),
            custom_win_sizes: Default::default(),
            custom_anomaly_thresholds: Default::default(),
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
/// Fitted normal range and its center and spread.
pub struct Bounds {
    pub lower: f64,
    pub upper: f64,
    pub center: f64,
    pub spread: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
/// A fitted statistical anomaly detector.
pub struct StatsDetector {
    pub config: DetectorConfig,
    pub bounds: BTreeMap<String, Bounds>,
}
#[derive(Debug, Serialize, Deserialize)]
/// Detected metrics, point labels, row indices, bounds, and scores.
pub struct DetectionResults {
    pub anomalous_metrics: Vec<String>,
    pub anomaly_labels: BTreeMap<String, Vec<bool>>,
    pub anomaly_info: BTreeMap<String, Bounds>,
    pub scores: BTreeMap<String, Vec<f64>>,
    /// Row indices of points outside the bounds for each detected metric.
    pub anomaly_timestamps: BTreeMap<String, Vec<usize>>,
}
/// Fit, update, and apply per-metric anomaly bounds.
impl StatsDetector {
    /// Replace the bounds for a known metric.
    pub fn update_bounds(&mut self, name: &str, lower: f64, upper: f64) -> Result<()> {
        if !lower.is_finite() || !upper.is_finite() || lower > upper {
            return Err("invalid bounds".into());
        }
        let b = self.bounds.get_mut(name).ok_or("unknown metric")?;
        b.lower = lower;
        b.upper = upper;
        Ok(())
    }
    /// Estimate per-metric bounds from a normal training frame.
    pub fn train(frame: &Frame, config: DetectorConfig) -> Result<Self> {
        frame.validate()?;
        if
            !config.default_sigma.is_finite() ||
            config.default_sigma < 0.0 ||
            config.sigmas.values().any(|x| (!x.is_finite() || *x < 0.0))
        {
            return Err("invalid sigma".into());
        }
        if !matches!(config.thres_reduce_func.as_str(), "mean" | "median") {
            return Err("reduce must be mean or median".into());
        }
        if
            !(0.0..=1.0).contains(&config.anomaly_threshold) ||
            config.custom_anomaly_thresholds.values().any(|x| !(0.0..=1.0).contains(x))
        {
            return Err("invalid anomaly threshold".into());
        }
        let mut bounds = BTreeMap::new();
        for (i, name) in frame.columns.iter().enumerate() {
            let raw = frame.column(i);
            let sm = smooth(&raw, config.thres_win_size);
            let (lo, hi) = (quantile(&sm, 0.001), quantile(&sm, 0.999));
            let x: Vec<_> = sm
                .iter()
                .map(|v| v.clamp(lo, hi))
                .collect();
            let (center, spread) = if config.thres_reduce_func == "mean" {
                (mean(&x), variance(&x).sqrt())
            } else {
                let m = quantile(&x, 0.5);
                (
                    m,
                    quantile(
                        &x
                            .iter()
                            .map(|v| (v - m).abs())
                            .collect::<Vec<_>>(),
                        0.5
                    ),
                )
            };
            let sigma = *config.sigmas.get(name).unwrap_or(&config.default_sigma);
            let mut lower = (center - sigma * spread).max(
                raw.iter().copied().fold(f64::INFINITY, f64::min)
            );
            let mut upper = (center + sigma * spread).min(
                raw.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            );
            if let Some(&(l, u)) = config.manual_thresholds.get(name) {
                lower = l;
                upper = u;
            }
            if !lower.is_finite() || !upper.is_finite() || lower > upper {
                return Err("invalid bounds".into());
            }
            if lower == upper {
                upper += 1e-5;
            }
            bounds.insert(name.clone(), Bounds { lower, upper, center, spread });
        }
        Ok(Self { config, bounds })
    }
    /// Score an incident frame and return metrics exceeding the configured threshold.
    pub fn predict(&self, frame: &Frame) -> Result<DetectionResults> {
        frame.validate()?;
        let mut result = DetectionResults {
            anomalous_metrics: vec![],
            anomaly_labels: BTreeMap::new(),
            anomaly_info: BTreeMap::new(),
            scores: BTreeMap::new(),
            anomaly_timestamps: BTreeMap::new(),
        };
        for (i, name) in frame.columns.iter().enumerate() {
            let b = self.bounds.get(name).ok_or_else(|| format!("untrained metric {name}"))?;
            let labels: Vec<_> = frame
                .column(i)
                .iter()
                .map(|v| (*v < b.lower || *v > b.upper))
                .collect();
            let w = (*self.config.custom_win_sizes
                .get(name)
                .unwrap_or(&self.config.score_win_size)).max(1);
            let mut prefix = vec![0usize;labels.len()+1];
            for (j, &v) in labels.iter().enumerate() {
                prefix[j + 1] = prefix[j] + (v as usize);
            }
            let scores: Vec<_> = (0..labels.len())
                .map(|j| {
                    let a = j.saturating_sub(w);
                    let z = j.saturating_add(w).min(labels.len());
                    ((prefix[z] - prefix[a]) as f64) / ((z - a) as f64)
                })
                .collect();
            let threshold = *self.config.custom_anomaly_thresholds
                .get(name)
                .unwrap_or(&self.config.anomaly_threshold);
            if scores.iter().copied().fold(0.0, f64::max) > threshold {
                result.anomalous_metrics.push(name.clone());
                result.anomaly_timestamps.insert(
                    name.clone(),
                    labels
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &v)| v.then_some(i))
                        .collect()
                );
                result.anomaly_labels.insert(name.clone(), labels);
                result.anomaly_info.insert(name.clone(), b.clone());
            }
            result.scores.insert(name.clone(), scores);
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(values: &[f64]) -> Frame {
        Frame {
            columns: vec!["cpu".into()],
            rows: values
                .iter()
                .map(|&v| vec![v])
                .collect(),
        }
    }
    #[test]
    fn descriptive_statistics() {
        assert_eq!(mean(&[1.0, 2.0, 3.0]), 2.0);
        assert!((variance(&[1.0, 2.0, 3.0]) - 2.0 / 3.0).abs() < 1e-12);
        assert_eq!(quantile(&[4.0, 1.0, 2.0, 3.0], 0.5), 2.5);
        assert!((correlation(&[1.0, 2.0, 3.0], &[6.0, 4.0, 2.0]) + 1.0).abs() < 1e-12);
        assert_eq!(correlation(&[1.0, 1.0], &[2.0, 3.0]), 0.0);
        assert_eq!(quantile(&[], 0.5), 0.0);
    }
    #[test]
    fn smoothing_uses_available_history() {
        assert_eq!(smooth(&[2.0, 4.0, 6.0, 8.0], 1), vec![2.0, 3.0, 5.0, 7.0]);
    }
    #[test]
    fn detects_and_updates_bounds() {
        let mut model = StatsDetector::train(
            &frame(&[9.0, 10.0, 11.0, 10.0]),
            DetectorConfig::default()
        ).unwrap();
        let result = model.predict(&frame(&[50.0, 51.0, 52.0])).unwrap();
        assert_eq!(result.anomalous_metrics, vec!["cpu"]);
        assert_eq!(result.anomaly_timestamps["cpu"], vec![0, 1, 2]);
        model.update_bounds("cpu", 0.0, 100.0).unwrap();
        assert!(
            model
                .predict(&frame(&[50.0, 51.0]))
                .unwrap()
                .anomalous_metrics.is_empty()
        );
        assert!(model.update_bounds("missing", 0.0, 1.0).is_err());
        assert!(model.update_bounds("cpu", 2.0, 1.0).is_err());
    }
    #[test]
    fn validates_configuration_and_metric_names() {
        let mut config = DetectorConfig::default();
        config.default_sigma = -1.0;
        assert!(StatsDetector::train(&frame(&[1.0, 2.0]), config).is_err());
        let model = StatsDetector::train(&frame(&[1.0, 2.0]), DetectorConfig::default()).unwrap();
        let other = Frame { columns: vec!["memory".into()], rows: vec![vec![1.0]] };
        assert!(model.predict(&other).is_err());
    }
}
