use causalens::json;

fn main() -> Result<(), String> {
    let input =
        r#"{
      "normal": [{"cpu":10,"latency":20},{"cpu":11,"latency":22},
                 {"cpu":9,"latency":18},{"cpu":10,"latency":21}],
      "incident": [{"cpu":90,"latency":180},{"cpu":92,"latency":184},
                   {"cpu":95,"latency":190}],
      "graph": {"nodes":["cpu","latency"],"edges":[["cpu","latency"]]},
      "detector": {"default_sigma": 3.0},
      "walk": {"num_repeats": 100, "seed": 42}
    }"#;
    let result = json::analyze_str(input)?;
    println!("{}", json::to_string(&result)?);
    Ok(())
}
