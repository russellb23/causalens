use causalens::{Frame, mrmr::{select, MrmrConfig, Criterion}};

fn main() -> Result<(), String> {
    let frame = Frame {
        columns: vec![
            "cpu".into(),
            "memory".into(),
            "latency".into(),
        ],
        rows: vec![
            vec![10.0, 20.0, 15.0],
            vec![12.0, 21.0, 18.0],
            vec![15.0, 22.0, 22.0],
            vec![30.0, 25.0, 45.0],
            vec![40.0, 26.0, 60.0],
            vec![50.0, 28.0, 75.0],
        ],
    };

    let target = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];

    let config = MrmrConfig {
        k: 2,
        bins: 2,
        criterion: Criterion::Difference,
        ..Default::default()
    };

    let features = select(&frame, &target, &config)?;

    for feature in features {
        println!(
            "{} relevance={:.4} redundancy={:.4} score={:.4}",
            feature.name,
            feature.relevance,
            feature.redundancy,
            feature.score
        );
    }

    Ok(())
}
