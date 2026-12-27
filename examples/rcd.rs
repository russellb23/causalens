use causalens::rcd::{find_root_causes, BinStrategy, RcdConfig};
use causalens::Frame;

fn main() -> Result<(), String> {
    let normal = Frame {
        columns: vec!["cpu".into()],
        rows: (0..50).map(|i| vec![(i % 5) as f64]).collect(),
    };

    let incident = Frame {
        columns: normal.columns.clone(),
        rows: (0..50).map(|i| vec![10.0 + (i % 5) as f64]).collect(),
    };

    let config = RcdConfig {
        gamma: 32,
        bins: 5,
        max_conditioning: 3,
        bin_strategy: BinStrategy::KMeans,
        permutations: 999,
        min_expected: 5.0,
        max_sparse_fraction: 0.20,
        max_ci_tests: 10_000,
        ..Default::default()
    };

    let causes = find_root_causes(&normal, &incident, &config)?;
    println!("Root cause candidates: {causes:?}");

    Ok(())
}
