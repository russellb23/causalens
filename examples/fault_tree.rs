//! Analyze service outage risk from ITSM incident windows.
use causalens::fault_tree::{
    estimate_probabilities,
    AnalysisConfig,
    FaultTree,
    IncidentRecord,
    Node,
    joint_from_incidents,
};
use std::collections::BTreeMap;

fn main() -> Result<(), String> {
    // Include windows with no incidents. Use equal-duration exposure windows.
    let windows: Vec<_> = (0..100).map(|i| format!("day-{i}")).collect();
    let records = vec![
        IncidentRecord {
            incident_id: "INC-101".into(),
            failure_mode: "database".into(),
            window_id: "day-1".into(),
        },
        IncidentRecord {
            incident_id: "INC-102".into(),
            failure_mode: "network".into(),
            window_id: "day-2".into(),
        },
        IncidentRecord {
            incident_id: "INC-103".into(),
            failure_mode: "network".into(),
            window_id: "day-3".into(),
        }
    ];
    let probabilities = estimate_probabilities(&records, &windows)?;
    let tree = FaultTree {
        top: "service_outage".into(),
        nodes: BTreeMap::from([
            ("database".into(), Node::Event { probability: probabilities["database"] }),
            ("network".into(), Node::Event { probability: probabilities["network"] }),
            (
                "service_outage".into(),
                Node::Or { children: vec!["database".into(), "network".into()] },
            ),
        ]),
    };
    let result = tree.analyze(&AnalysisConfig::default())?;
    println!("Outage probability: {:.4}", result.top_probability);
    println!("Minimal cut sets: {:?}", result.minimal_cut_sets);
    println!("Risk reduction: {:?}", result.risk_reduction);


    let scenarios = joint_from_incidents(&records, &windows)?;

    let config = AnalysisConfig {
        max_events: 1000,
        max_states: 1_000_000,
        max_cut_sets: 50_000,
    };

    let result = tree.analyze_joint(&scenarios, &config)?;

    println!("Probability: {}", result.top_probability);
    println!("Cut sets: {:?}", result.minimal_cut_sets);
    println!("Risk reduction: {:?}", result.risk_reduction);
    Ok(())
}
