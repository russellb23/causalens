//! Discover lagged state and interaction candidates from synthetic ITSM metrics.
use causalens::{Frame,discovery::state_interaction::{discover,StateInteractionConfig}};
use rand::{Rng,SeedableRng};
use rand_chacha::ChaCha8Rng;

fn main()->Result<(),String> {
    let mut rng=ChaCha8Rng::seed_from_u64(42);
    let (mut cpu,mut network)=(0usize,0usize);
    let mut rows=Vec::new();
    for _ in 0..1000 {
        let errors=cpu ^ network;
        cpu=rng.gen_range(0..2);
        network=rng.gen_range(0..2);
        rows.push(vec![cpu as f64,network as f64,errors as f64]);
    }
    let frame=Frame{columns:vec!["cpu".into(),"network".into(),"errors".into()],rows};
    let config=StateInteractionConfig{bins:2,max_lag:1,permutations:199,..Default::default()};
    let result=discover(&frame,&config)?;
    println!("State links: {:#?}",result.state_links);
    println!("Interaction links: {:#?}",result.interaction_links);
    Ok(())
}
