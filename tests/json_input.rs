use causalens::json;

#[test]
fn records_and_analysis() {
    let input = r#"{
      "normal":[{"cpu":10,"latency":20},{"cpu":11,"latency":22},{"cpu":9,"latency":18}],
      "incident":[{"cpu":90,"latency":180},{"cpu":92,"latency":184}],
      "graph":{"nodes":["cpu","latency"],"edges":[["cpu","latency"]]},
      "walk":{"num_repeats":10}
    }"#;
    let result = json::analyze_str(input).unwrap();
    assert!(result.detection.anomalous_metrics.contains(&"cpu".into()));
    assert!(result.random_walk.is_some());
    assert!(json::to_string(&result).is_ok());
}
#[test]
fn rejects_inconsistent_records() {
    assert!(json::frame_from_str(r#"[{"a":1},{"b":2}]"#).is_err());
}
#[test]
fn explicit_columns_preserve_order() {
    let f = json::frame_from_str(r#"{"columns":["z","a"],"rows":[[1,2]]}"#).unwrap();
    assert_eq!(f.columns, vec!["z", "a"]);
}
