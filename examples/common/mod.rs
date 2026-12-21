use causalens::{Frame, graph::Graph};

pub fn graph() -> Graph {
    Graph { nodes: vec!["database".into(), "api".into(), "latency".into()],
        edges: vec![("database".into(),"api".into()), ("api".into(),"latency".into())] }
}
pub fn normal() -> Frame {
    Frame { columns: graph().nodes, rows: (0..120).map(|i| {
        let db = 10.0 + (i % 11) as f64 * 0.2;
        let api = 2.0 * db + (i % 7) as f64 * 0.03;
        vec![db, api, 1.5 * api + (i % 5) as f64 * 0.02]
    }).collect() }
}
pub fn incident() -> Frame {
    let mut f = normal();
    for row in &mut f.rows {
        row[0] += 15.0;
        row[1] += 30.0;
        row[2] += 45.0;
    }
    f
}
