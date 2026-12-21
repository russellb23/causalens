use causalens::json;

fn main() -> Result<(), String> {
    // The sample is bundled with the source and embedded at compile time.
    let input = include_str!("../data/incident.json");
    let result = json::analyze_str(input)?;
    println!("{}", json::to_string(&result)?);
    Ok(())
}
