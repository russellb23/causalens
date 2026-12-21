//! Small reproducible timing harness for local performance measurements.
use causalens::{
    simulation::{ self, StructuralModel, Noise, Function },
    stats::{ StatsDetector, DetectorConfig },
    analyzers::HypothesisTesting,
};
use std::time::Instant;
fn main() -> Result<(), String> {
    let graph = simulation::generate_dag(30, 45, 1)?;
    let system = StructuralModel::new(graph.clone(), Noise::Normal, Function::Identity, 2)?;
    let data = system.generate(10_000, 3, None)?;
    let start = Instant::now();
    let detector = StatsDetector::train(&data, DetectorConfig::default())?;
    println!("Detector training: {:?}", start.elapsed());
    let start = Instant::now();
    let result = detector.predict(&data)?;
    println!("Detection: {:?}, {} metrics", start.elapsed(), result.anomalous_metrics.len());
    let start = Instant::now();
    let model = HypothesisTesting::train(graph, &data, "max", 5)?;
    println!("Regression training: {:?}", start.elapsed());
    let start = Instant::now();
    let causes = model.find_root_causes(&data, false, None)?;
    println!("Scoring: {:?}, {} causes", start.elapsed(), causes.len());
    Ok(())
}
