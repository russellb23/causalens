mod common;
use causalens::discovery::{ discover, DiscoveryConfig, Method };

fn main() -> Result<(), String> {
    let mut config = DiscoveryConfig::default();
    config.knowledge.requires.push(("database".into(), "api".into()));
    for method in [Method::Pc, Method::Ges, Method::Fges, Method::Lingam] {
        let graph = discover(&common::normal(), &config, method)?;
        println!("{method:?}: {:?}", graph.edges);
    }
    Ok(())
}
