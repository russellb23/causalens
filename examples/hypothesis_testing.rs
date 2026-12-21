mod common;
use causalens::analyzers::HypothesisTesting;

fn main() -> Result<(), String> {
    let model = HypothesisTesting::train(common::graph(), &common::normal(), "max", 3)?;
    let causes = model.find_root_causes(&common::incident(), true, Some("latency"))?;
    println!("{causes:?}");
    Ok(())
}
