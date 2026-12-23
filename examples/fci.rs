use causalens::{ fci::{ fci, FciConfig }, Frame };
use rand::{ Rng, SeedableRng };
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;

fn main() -> Result<(), String> {
    let mut rng = ChaCha8Rng::seed_from_u64(42);

    let rows = (0..1000)
        .map(|_| {
            let hidden: f64 = rng.sample(StandardNormal);
            let cpu: f64 = rng.sample(StandardNormal);
            let e1: f64 = rng.sample(StandardNormal);
            let e2: f64 = rng.sample(StandardNormal);
            let e3: f64 = rng.sample(StandardNormal);

            let memory = hidden + e1;
            let latency = 0.8 * cpu + hidden + e2;
            let errors = 1.2 * latency + e3;

            vec![cpu, memory, latency, errors]
        })
        .collect();

    let frame = Frame {
        columns: vec!["cpu".into(), "memory".into(), "latency".into(), "errors".into()],
        rows,
    };

    let config = FciConfig {
        alpha: 0.01,
        max_conditioning: 3,
        max_path_length: 8,
        ..Default::default()
    };

    let result = fci(&frame, &config)?;

    println!("Discovered causal graph:");
    for edge in &result.edges {
        println!("{} {:?} -- {:?} {}", edge.a, edge.at_a, edge.at_b, edge.b);
    }

    println!("CI tests: {}", result.independence_tests);

    Ok(())
}
