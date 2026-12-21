mod common;
use causalens::analyzers::{ RandomWalk, WalkConfig };

fn main() -> Result<(), String> {
    let model = RandomWalk {
        graph: common::graph(),
        config: WalkConfig { seed: 42, ..Default::default() },
    };
    let anomalies = vec!["latency".to_string()];
    println!("{:?}", model.find_root_causes(&common::incident(), &anomalies)?);
    Ok(())
}
