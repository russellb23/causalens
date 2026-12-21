use causalens::{
    analyzers::{ HypothesisTesting, RandomWalk, WalkConfig, BayesianNetwork },
    discovery::{ self, DiscoveryConfig },
    simulation::{ self, StructuralModel, Noise, Function, Fault, FaultKind },
    stats::{ StatsDetector, DetectorConfig },
    graph,
};

fn main() -> Result<(), String> {
    let topology = simulation::generate_dag(5, 5, 42)?;
    let system = StructuralModel::new(topology.clone(), Noise::Laplace, Function::Identity, 7)?;
    let normal = system.generate(500, 1, None)?;
    let fault = Fault { node: 4, magnitude: 8.0, kind: FaultKind::Shift };
    let incident = system.generate(100, 2, Some(&fault))?;
    let detector = StatsDetector::train(&normal, DetectorConfig::default())?;
    let detections = detector.predict(&incident)?;
    println!("Anomalies: {:?}", detections.anomalous_metrics);
    let ht = HypothesisTesting::train(topology.clone(), &normal, "max", 3)?;
    println!("HT: {:?}", ht.find_root_causes(&incident, true, None)?);
    if !detections.anomalous_metrics.is_empty() {
        let walk = RandomWalk { graph: topology.clone(), config: WalkConfig::default() };
        println!("Walk: {:?}", walk.find_root_causes(&incident, &detections.anomalous_metrics)?);
        let bn = BayesianNetwork::train_from_frames(
            topology.clone(),
            &[normal.clone()],
            DetectorConfig::default(),
            3
        )?;
        println!("Bayesian: {:?}", bn.find_root_causes(&detections.anomalous_metrics)?);
    }
    let learned = discovery::pc(&normal, &DiscoveryConfig::default())?;
    println!("Graph metrics: {:?}", graph::evaluate(&topology, &learned)?);
    Ok(())
}
