use causalens::{analyzers::{EpsilonConfig,EpsilonDiagnosis,RandomWalk,WalkConfig},
    discovery::{self,DiscoveryConfig,Method},graph::{Graph,pdag_to_dag},
    rcd::{self,RcdConfig},simulation::{self,StructuralModel,Noise,Function,Fault,FaultKind},
    transform::{Scaler,Scale}};

#[test]
fn seeded_workflow() {
    let g=simulation::generate_dag(4,3,17).unwrap();
    let m=StructuralModel::new(g.clone(),Noise::Laplace,Function::Identity,4).unwrap();
    let normal=m.generate(60,1,None).unwrap();
    let incident=m.generate(60,2,Some(&Fault{node:1,magnitude:5.,kind:FaultKind::Shift})).unwrap();
    let scaler=Scaler::fit(&normal,Scale::Standard).unwrap();
    assert_eq!(scaler.transform(&normal).unwrap().rows.len(),60);
    let epsilon=EpsilonDiagnosis::train(normal.clone(),EpsilonConfig{bootstrap_time:5,..Default::default()}).unwrap();
    assert!(epsilon.find_root_causes(&incident).is_ok());
    let walk=RandomWalk{graph:g,config:WalkConfig{num_repeats:20,..Default::default()}};
    assert!(walk.find_root_causes(&incident,&[incident.columns[0].clone()]).is_ok());
    assert!(rcd::find_root_causes(&normal,&incident,&RcdConfig{gamma:3,..Default::default()}).is_ok());
    for method in [Method::Pc,Method::Ges,Method::Fges,Method::Lingam] {
        let result=discovery::discover(&normal,&DiscoveryConfig::default(),method).unwrap();
        assert!(result.order().is_ok());
    }
}
#[test]
fn consistent_extension() {
    let g=Graph{nodes:vec!["a".into(),"b".into()],edges:vec![
        ("a".into(),"b".into()),("b".into(),"a".into())]};
    let dag=pdag_to_dag(&g).unwrap();
    assert_eq!(dag.edges.len(),1);
    assert!(dag.order().is_ok());
}
