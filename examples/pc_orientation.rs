use causalens::{Frame, discovery::{pc_with_options, ColliderPriority, ColliderRule, DiscoveryConfig, PcOptions}};

fn main() -> Result<(), String> {
    let frame = Frame {
        columns: vec!["database".into(), "network".into(), "latency".into()],
        rows: (0..200).map(|i| {
            let db = ((i * 37 % 101) as f64 - 50.) / 10.;
            let net = ((i * 53 % 103) as f64 - 51.) / 10.;
            vec![db, net, db + net + ((i * 13 % 7) as f64 - 3.) / 20.]
        }).collect(),
    };
    // Keep the partially directed graph to inspect compelled and unresolved edges.
    let config = DiscoveryConfig { orient_dag: false, ..Default::default() };
    for rule in [ColliderRule::Sepset, ColliderRule::MaxP, ColliderRule::DefiniteMaxP] {
        let result = pc_with_options(&frame, &config, PcOptions {
            rule, priority: ColliderPriority::Preserve,
        })?;
        println!("{rule:?}: {:?}", result.edges);
    }
    Ok(())
}
