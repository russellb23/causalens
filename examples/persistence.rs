mod common;
use causalens::{ save, load, stats::{ StatsDetector, DetectorConfig } };

fn main() -> Result<(), String> {
    let model = StatsDetector::train(&common::normal(), DetectorConfig::default())?;
    let dir = std::env::temp_dir().join(format!("causalens-example-{}", std::process::id()));
    std::fs::create_dir(&dir).map_err(|e| e.to_string())?;
    let path = dir.join("detector-model.bin");
    save(&model, &path)?;
    let restored: StatsDetector = load(&path)?;
    println!("{:?}", restored.predict(&common::incident())?.anomalous_metrics);
    // Remove the example artifact after loading.
    std::fs::remove_file(path).map_err(|e| e.to_string())?;
    std::fs::remove_dir(dir).map_err(|e| e.to_string())?;
    Ok(())
}
