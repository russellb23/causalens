mod common;
use causalens::analyzers::{ EpsilonConfig, EpsilonDiagnosis };

fn main() -> Result<(), String> {
    // Epsilon diagnosis requires aligned windows of equal length.
    let model = EpsilonDiagnosis::train(common::normal(), EpsilonConfig::default())?;
    println!("{:?}", model.find_root_causes(&common::incident())?);
    Ok(())
}
