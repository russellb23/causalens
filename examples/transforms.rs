mod common;
use causalens::transform::{ Scaler, Scale, discretize, remove_outliers };

fn main() -> Result<(), String> {
    let normal = common::normal();
    let scaler = Scaler::fit(&normal, Scale::Standard)?;
    let scaled = scaler.transform(&common::incident())?;
    let bins = discretize(&normal, 4)?;
    let filtered = remove_outliers(&normal, 3.0)?;
    println!(
        "Scaled rows: {}, binned rows: {}, filtered rows: {}",
        scaled.rows.len(),
        bins.len(),
        filtered.rows.len()
    );
    Ok(())
}
