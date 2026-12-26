use crate::{Frame, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Compute the arithmetic mean, returning zero for an empty slice.
pub fn mean(x: &[f64]) -> f64 { x.iter().sum::<f64>() / x.len().max(1) as f64 }
/// Compute population variance.
pub fn variance(x: &[f64]) -> f64 {
    let m=mean(x); x.iter().map(|v| (v-m).powi(2)).sum::<f64>() / x.len().max(1) as f64
}
/// Compute a linearly interpolated quantile with q clamped to [0, 1].
pub fn quantile(x: &[f64], q: f64) -> f64 {
    if x.is_empty() { return 0.; }
    let mut s=x.to_vec(); s.sort_by(f64::total_cmp);
    let p=q.clamp(0.,1.)*(s.len()-1) as f64;
    let i=p.floor() as usize; let j=p.ceil() as usize;
    s[i]+(s[j]-s[i])*(p-i as f64)
}
/// Compute Pearson correlation, returning zero for incompatible or constant series.
pub fn correlation(x: &[f64], y: &[f64]) -> f64 {
    if x.len()!=y.len() || x.len()<2 { return 0.; }
    let (a,b)=(mean(x),mean(y));
    let (mut xx,mut yy,mut xy)=(0.,0.,0.);
    for (&u,&v) in x.iter().zip(y) { let (u,v)=(u-a,v-b); xx+=u*u; yy+=v*v; xy+=u*v; }
    if xx*yy<=1e-24 { 0. } else { (xy/(xx*yy).sqrt()).clamp(-1.,1.) }
}
/// Compute a trailing moving average, ignoring non-finite observations.
/// A window with no finite observations produces NaN.
fn smooth(x:&[f64], window:usize) -> Vec<f64> {
    let mut sum=0.; let mut count=0usize; let mut out=Vec::with_capacity(x.len());
    for (i,&v) in x.iter().enumerate() {
        if v.is_finite() {sum+=v;count+=1;}
        if i>window {
            let old=x[i-window-1];
            if old.is_finite() {sum-=old;count-=1;}
        }
        out.push(if count==0 {f64::NAN} else {sum/count as f64});
    } out
}

/// Validate table shape and names while permitting missing/non-finite values.
fn validate_detector_frame(frame:&Frame)->Result<()> {
    let names:std::collections::HashSet<_>=frame.columns.iter().collect();
    if frame.columns.is_empty() || frame.rows.is_empty() || names.len()!=frame.columns.len() {
        return Err("frame must be nonempty with unique column names".into());
    }
    if frame.rows.iter().any(|row|row.len()!=frame.columns.len()) {
        return Err("rows must have equal width".into());
    }
    Ok(())
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
/// Configuration for statistical bounds and anomaly score windows.
pub struct DetectorConfig {
    pub default_sigma:f64, pub thres_win_size:usize, pub thres_reduce_func:String,
    pub score_win_size:usize, pub anomaly_threshold:f64,
    pub sigmas:BTreeMap<String,f64>, pub manual_thresholds:BTreeMap<String,(f64,f64)>,
    pub custom_win_sizes:BTreeMap<String,usize>, pub custom_anomaly_thresholds:BTreeMap<String,f64>,
}
/// Construct default statistical detector settings.
impl Default for DetectorConfig {
    /// Return the default detector configuration.
    fn default()->Self { Self { default_sigma:4.,thres_win_size:5,thres_reduce_func:"mean".into(),
        score_win_size:3,anomaly_threshold:0.5,sigmas:Default::default(),manual_thresholds:Default::default(),
        custom_win_sizes:Default::default(),custom_anomaly_thresholds:Default::default() } }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
/// Fitted normal range and its center and spread.
pub struct Bounds { pub lower:f64, pub upper:f64, pub center:f64, pub spread:f64 }
#[derive(Clone, Debug, Serialize, Deserialize)]
/// A fitted statistical anomaly detector.
pub struct StatsDetector { pub config:DetectorConfig, pub bounds:BTreeMap<String,Bounds> }
#[derive(Debug, Serialize, Deserialize)]
/// Detected metrics, point labels, row indices, bounds, and scores.
pub struct DetectionResults {
    pub anomalous_metrics:Vec<String>, pub anomaly_labels:BTreeMap<String,Vec<bool>>,
    pub anomaly_info:BTreeMap<String,Bounds>, pub scores:BTreeMap<String,Vec<f64>>,
    /// Legacy field containing row indices. Use anomaly_row_indices for clarity.
    pub anomaly_timestamps:BTreeMap<String,Vec<usize>>,
    /// Zero-based row indices of out-of-bounds points per detected metric.
    #[serde(default)]
    pub anomaly_row_indices:BTreeMap<String,Vec<usize>>,
    /// Unix timestamps in milliseconds, populated when supplied to predict_with_timestamps.
    #[serde(default)]
    pub anomaly_times_ms:BTreeMap<String,Vec<i64>>,
    /// True for finite input observations, including metrics without anomalies.
    #[serde(default)]
    pub valid_observations:BTreeMap<String,Vec<bool>>,
}
/// Fit, update, and apply per-metric anomaly bounds.
impl StatsDetector {
    /// Replace the bounds for a known metric.
    pub fn update_bounds(&mut self,name:&str,lower:f64,upper:f64)->Result<()> {
        if !lower.is_finite() || !upper.is_finite() || lower>upper {return Err("invalid bounds".into());}
        let b=self.bounds.get_mut(name).ok_or("unknown metric")?;
        b.lower=lower;b.upper=upper; Ok(())
    }
    /// Estimate per-metric bounds from a normal training frame.
    pub fn train(frame:&Frame, config:DetectorConfig)->Result<Self> {
        validate_detector_frame(frame)?;
        if !config.default_sigma.is_finite() || config.default_sigma<0. ||
            config.sigmas.values().any(|x| !x.is_finite() || *x<0.) { return Err("invalid sigma".into()); }
        if !matches!(config.thres_reduce_func.as_str(),"mean"|"median") { return Err("reduce must be mean or median".into()); }
        if !(0. ..=1.).contains(&config.anomaly_threshold) || config.custom_anomaly_thresholds.values().any(|x| !(0. ..=1.).contains(x)) { return Err("invalid anomaly threshold".into()); }
        let mut bounds=BTreeMap::new();
        for (i,name) in frame.columns.iter().enumerate() {
            let column=frame.column(i);
            let raw:Vec<_>=column.iter().copied().filter(|v|v.is_finite()).collect();
            if raw.is_empty() {return Err(format!("no finite training values for {name}"));}
            let sm:Vec<_>=smooth(&column,config.thres_win_size).into_iter().filter(|v|v.is_finite()).collect();
            if sm.is_empty() {return Err(format!("no finite training windows for {name}"));}
            let (lo,hi)=(quantile(&sm,0.001),quantile(&sm,0.999));
            let x:Vec<_>=sm.iter().map(|v| v.clamp(lo,hi)).collect();
            let (center,spread)=if config.thres_reduce_func=="mean" { (mean(&x),variance(&x).sqrt()) }
                else { let m=quantile(&x,0.5); (m,quantile(&x.iter().map(|v| (v-m).abs()).collect::<Vec<_>>(),0.5)) };
            let sigma=*config.sigmas.get(name).unwrap_or(&config.default_sigma);
            let mut lower=(center-sigma*spread).max(raw.iter().copied().fold(f64::INFINITY,f64::min));
            let mut upper=(center+sigma*spread).min(raw.iter().copied().fold(f64::NEG_INFINITY,f64::max));
            if let Some(&(l,u))=config.manual_thresholds.get(name) { lower=l; upper=u; }
            if !lower.is_finite() || !upper.is_finite() || lower>upper { return Err("invalid bounds".into()); }
            if lower==upper { upper+=1e-5; }
            bounds.insert(name.clone(),Bounds{lower,upper,center,spread});
        } Ok(Self{config,bounds})
    }
    /// Score an incident frame and return metrics exceeding the configured threshold.
    pub fn predict(&self, frame:&Frame)->Result<DetectionResults> {
        self.predict_internal(frame,None)
    }
    /// Score a frame with one Unix timestamp in milliseconds per row.
    /// Timestamps are returned for anomalous rows in anomaly_times_ms.
    pub fn predict_with_timestamps(&self,frame:&Frame,timestamps_ms:&[i64])->Result<DetectionResults> {
        if timestamps_ms.len()!=frame.rows.len() {return Err("timestamp count must match row count".into());}
        self.predict_internal(frame,Some(timestamps_ms))
    }
    /// Score while treating NaN and both infinities as missing observations.
    fn predict_internal(&self,frame:&Frame,timestamps_ms:Option<&[i64]>)->Result<DetectionResults> {
        validate_detector_frame(frame)?;
        let mut result=DetectionResults{anomalous_metrics:vec![],anomaly_labels:BTreeMap::new(),anomaly_info:BTreeMap::new(),scores:BTreeMap::new(),anomaly_timestamps:BTreeMap::new(),anomaly_row_indices:BTreeMap::new(),anomaly_times_ms:BTreeMap::new(),valid_observations:BTreeMap::new()};
        for (i,name) in frame.columns.iter().enumerate() {
            let b=self.bounds.get(name).ok_or_else(||format!("untrained metric {name}"))?;
            let values=frame.column(i);
            let valid:Vec<_>=values.iter().map(|v|v.is_finite()).collect();
            let labels:Vec<_>=values.iter().map(|v| v.is_finite() && (*v<b.lower || *v>b.upper)).collect();
            result.valid_observations.insert(name.clone(),valid.clone());
            let w=(*self.config.custom_win_sizes.get(name).unwrap_or(&self.config.score_win_size)).max(1);
            let mut prefix=vec![0usize;labels.len()+1];
            let mut valid_prefix=vec![0usize;labels.len()+1];
            for (j,&v) in labels.iter().enumerate() {
                prefix[j+1]=prefix[j]+v as usize;
                valid_prefix[j+1]=valid_prefix[j]+valid[j] as usize;
            }
            let scores:Vec<_>=(0..labels.len()).map(|j| {
                let a=j.saturating_sub(w); let z=j.saturating_add(w).min(labels.len());
                let count=valid_prefix[z]-valid_prefix[a];
                if count==0 {0.} else {(prefix[z]-prefix[a]) as f64/count as f64}
            }).collect();
            let threshold=*self.config.custom_anomaly_thresholds.get(name).unwrap_or(&self.config.anomaly_threshold);
            if scores.iter().copied().fold(0.,f64::max)>threshold {
                result.anomalous_metrics.push(name.clone());
                let indices:Vec<usize>=labels.iter().enumerate().filter_map(|(i,&v)|v.then_some(i)).collect();
                if let Some(times)=timestamps_ms {
                    result.anomaly_times_ms.insert(name.clone(),indices.iter().map(|&i|times[i]).collect());
                }
                result.anomaly_timestamps.insert(name.clone(),indices.clone());
                result.anomaly_row_indices.insert(name.clone(),indices);
                result.anomaly_labels.insert(name.clone(),labels);
                result.anomaly_info.insert(name.clone(),b.clone());
            }
            result.scores.insert(name.clone(),scores);
        } Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(values: &[f64]) -> Frame {
        Frame { columns: vec!["cpu".into()], rows: values.iter().map(|&v| vec![v]).collect() }
    }
    #[test]
    fn descriptive_statistics() {
        assert_eq!(mean(&[1., 2., 3.]), 2.);
        assert!((variance(&[1., 2., 3.]) - 2./3.).abs() < 1e-12);
        assert_eq!(quantile(&[4., 1., 2., 3.], 0.5), 2.5);
        assert!((correlation(&[1., 2., 3.], &[6., 4., 2.]) + 1.).abs() < 1e-12);
        assert_eq!(correlation(&[1., 1.], &[2., 3.]), 0.);
        assert_eq!(quantile(&[], 0.5), 0.);
    }
    #[test]
    fn smoothing_uses_available_history() {
        assert_eq!(smooth(&[2., 4., 6., 8.], 1), vec![2., 3., 5., 7.]);
    }
    #[test]
    fn detects_and_updates_bounds() {
        let mut model = StatsDetector::train(&frame(&[9., 10., 11., 10.]), DetectorConfig::default()).unwrap();
        let result = model.predict(&frame(&[50., 51., 52.])).unwrap();
        assert_eq!(result.anomalous_metrics, vec!["cpu"]);
        assert_eq!(result.anomaly_timestamps["cpu"], vec![0, 1, 2]);
        model.update_bounds("cpu", 0., 100.).unwrap();
        assert!(model.predict(&frame(&[50., 51.])).unwrap().anomalous_metrics.is_empty());
        assert!(model.update_bounds("missing", 0., 1.).is_err());
        assert!(model.update_bounds("cpu", 2., 1.).is_err());
    }
    #[test]
    fn validates_configuration_and_metric_names() {
        let mut config = DetectorConfig::default();
        config.default_sigma = -1.;
        assert!(StatsDetector::train(&frame(&[1., 2.]), config).is_err());
        let model = StatsDetector::train(&frame(&[1., 2.]), DetectorConfig::default()).unwrap();
        let other = Frame { columns: vec!["memory".into()], rows: vec![vec![1.]] };
        assert!(model.predict(&other).is_err());
    }
    #[test]
    fn handles_nonfinite_values_and_preserves_times() {
        let mut config=DetectorConfig::default();
        // Isolate missing-value and timestamp behavior from threshold estimation.
        config.score_win_size=1;
        config.anomaly_threshold=0.0;
        config.manual_thresholds.insert("cpu".into(),(8.,12.));
        let model=StatsDetector::train(
            &frame(&[9.,f64::NAN,10.,f64::INFINITY,11.,f64::NEG_INFINITY]),
            config).unwrap();
        let result=model.predict_with_timestamps(
            &frame(&[f64::NAN,50.,f64::INFINITY,51.,f64::NEG_INFINITY]),
            &[1000,2000,3000,4000,5000]).unwrap();
        assert_eq!(result.anomalous_metrics,vec!["cpu"]);
        assert_eq!(result.anomaly_row_indices["cpu"],vec![1,3]);
        assert_eq!(result.anomaly_times_ms["cpu"],vec![2000,4000]);
        assert_eq!(result.anomaly_timestamps["cpu"],vec![1,3]);
        assert_eq!(result.valid_observations["cpu"],vec![false,true,false,true,false]);
    }
    #[test]
    fn rejects_empty_training_and_mismatched_timestamps() {
        assert!(StatsDetector::train(&frame(&[f64::NAN,f64::INFINITY]),DetectorConfig::default()).is_err());
        let model=StatsDetector::train(&frame(&[1.,2.,3.]),DetectorConfig::default()).unwrap();
        assert!(model.predict_with_timestamps(&frame(&[2.,3.]),&[1000]).is_err());
        assert!(model.predict(&frame(&[f64::NAN,f64::INFINITY])).unwrap().anomalous_metrics.is_empty());
    }
    #[test]
    fn smoothing_ignores_nonfinite_without_shifting_rows() {
        let sm=smooth(&[f64::NAN,2.,f64::INFINITY,6.],1);
        assert!(sm[0].is_nan());
        assert_eq!(&sm[1..],&[2.,2.,6.]);
    }
}
