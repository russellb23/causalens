mod common;
use causalens::rcd::{find_root_causes, BinStrategy, RcdConfig};

fn main() -> Result<(), String> {
    for strategy in [BinStrategy::Quantile, BinStrategy::KMeans] {
        let config = RcdConfig { bins: 5, bin_strategy: strategy, ..Default::default() };
        let causes = find_root_causes(&common::normal(), &common::incident(), &config)?;
        println!("{strategy:?} RCD candidates: {causes:?}");
    }
    Ok(())
}
