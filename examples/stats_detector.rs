mod common;
use causalens::stats::{ DetectorConfig, StatsDetector };

fn main() -> Result<(), String> {
    let mut detector = StatsDetector::train(&common::normal(), DetectorConfig::default())?;
    let result = detector.predict(&common::incident())?;
    println!("Detected metrics: {:?}", result.anomalous_metrics);
    println!("Rows: {:?}", result.anomaly_timestamps);
    detector.update_bounds("database", 0.0, 12.0)?;
    Ok(())
}
