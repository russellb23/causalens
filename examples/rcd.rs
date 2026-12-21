mod common;
use causalens::rcd::{ find_root_causes, RcdConfig };

fn main() -> Result<(), String> {
    let causes = find_root_causes(&common::normal(), &common::incident(), &RcdConfig::default())?;
    println!("RCD candidates: {causes:?}");
    Ok(())
}
