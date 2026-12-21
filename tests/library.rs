use causalens::{Frame,analyzers::{BayesianNetwork,HypothesisTesting},graph::{Graph,evaluate},
    stats::{StatsDetector,DetectorConfig},discovery::{self,DiscoveryConfig}};

fn graph()->Graph {
    Graph{nodes:vec!["a".into(),"b".into()],edges:vec![("a".into(),"b".into())]}
}
fn frame()->Frame {
    Frame{columns:vec!["a".into(),"b".into()],rows:(0..100).map(|i| {
        let x=(i as f64-50.)/10.;vec![x,2.*x+((i%3) as f64-1.)*0.1]
    }).collect()}
}
#[test]
fn detection_and_regression() {
    let normal=frame();
    let detector=StatsDetector::train(&normal,DetectorConfig::default()).unwrap();
    let incident=Frame{columns:normal.columns.clone(),rows:vec![vec![0.,100.];10]};
    assert!(detector.predict(&incident).unwrap().anomalous_metrics.contains(&"b".into()));
    let model=HypothesisTesting::train(graph(),&normal,"max",2).unwrap();
    assert_eq!(model.find_root_causes(&incident,false,None).unwrap()[0].metric,"b");
}
#[test]
fn bayes_and_graph() {
    let model=BayesianNetwork::train(graph(),&[vec![false,false],vec![true,true],vec![true,true]],2).unwrap();
    let p=model.posterior(0,&std::collections::BTreeMap::from([(1,true)])).unwrap();
    assert!(p>0.5);
    assert_eq!(evaluate(&graph(),&graph()).unwrap().shd,0);
    assert!(discovery::pc(&frame(),&DiscoveryConfig::default()).is_ok());
}
