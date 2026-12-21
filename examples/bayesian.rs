mod common;
use causalens::{ analyzers::{ BayesianNetwork, InferenceMode }, stats::DetectorConfig };
use std::collections::BTreeMap;

fn main() -> Result<(), String> {
    let mut model = BayesianNetwork::train_from_frames(
        common::graph(),
        &[common::normal()],
        DetectorConfig::default(),
        3
    )?;
    model.add_root_cause("disk_fault", "database", 0.99, 0.01, 0.5)?;
    let evidence = BTreeMap::from([(2, true)]); // latency is node 2
    println!("P(disk_fault | latency) = {}", model.posterior(3, &evidence)?);
    println!(
        "{:?}",
        model.find_root_causes_with_mode(&["latency".into()], InferenceMode::Posterior)?
    );
    Ok(())
}
