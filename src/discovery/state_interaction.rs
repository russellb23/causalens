//! Lagged state-transition and pairwise interaction discovery.
//!
//! Conditional mutual information measures predictive association beyond the
//! target's previous state. These candidates require causal validation.
use crate::{Frame,Result};
use rand::{seq::SliceRandom,SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize,Serialize};
use std::collections::BTreeMap;

/// Settings for discrete lagged discovery.
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct StateInteractionConfig {
    /// Maximum number of past rows to consider.
    pub max_lag:usize,
    /// Number of quantile states per variable.
    pub bins:usize,
    /// Number of within-history permutations per candidate.
    pub permutations:usize,
    /// Maximum permutation p-value to report.
    pub alpha:f64,
    /// Minimum interaction gain in nats over the strongest single input.
    pub min_gain:f64,
    /// Maximum number of candidate tests.
    pub max_tests:usize,
    /// Reproducible permutation seed.
    pub seed:u64,
}
impl Default for StateInteractionConfig {
    fn default()->Self {
        Self{max_lag:1,bins:3,permutations:199,alpha:0.05,min_gain:0.01,max_tests:10_000,seed:0}
    }
}

/// A directed lagged predictive association conditional on target history.
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct StateLink {
    pub source:String,
    pub target:String,
    pub lag:usize,
    pub information:f64,
    pub p_value:f64,
}
/// Joint predictive information from two lagged inputs.
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct InteractionLink {
    pub sources:[String;2],
    pub target:String,
    pub lag:usize,
    pub joint_information:f64,
    /// Joint information minus the larger single-source information.
    pub gain:f64,
    /// Tests joint association with the target, not a pure interaction null.
    pub joint_p_value:f64,
}
/// Reported state and interaction candidates.
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct StateInteractionResult {
    pub state_links:Vec<StateLink>,
    pub interaction_links:Vec<InteractionLink>,
    pub tests:usize,
}

/// Encode quantile states, keeping equal values together.
fn states(values:&[f64],bins:usize)->Vec<usize> {
    let mut sorted=values.to_vec();
    sorted.sort_by(f64::total_cmp);
    // Choose only boundaries between distinct values. A quantile equal to
    // the maximum would otherwise collapse an imbalanced binary variable.
    let boundaries:Vec<_>=(1..sorted.len()).filter(|&i|sorted[i-1]<sorted[i]).collect();
    let mut cuts=Vec::new();
    for i in 1..bins {
        let rank=(i as u128*sorted.len() as u128).div_ceil(bins as u128) as usize;
        if let Some(&split)=boundaries.iter().min_by_key(|&&b|(b.abs_diff(rank),b)) {
            let cut=sorted[split-1];
            if cuts.last().is_none_or(|&last|last<cut) {cuts.push(cut);}
        }
    }
    values.iter().map(|v|cuts.partition_point(|cut|v>cut)).collect()
}

/// Conditional mutual information I(X;Y|H), in nats.
fn information(x:&[usize],y:&[usize],h:&[usize])->f64 {
    let mut joint=BTreeMap::new();
    let mut xh=BTreeMap::new();
    let mut yh=BTreeMap::new();
    let mut history=BTreeMap::new();
    for ((&a,&b),&c) in x.iter().zip(y).zip(h) {
        *joint.entry((a,b,c)).or_insert(0usize)+=1;
        *xh.entry((a,c)).or_insert(0usize)+=1;
        *yh.entry((b,c)).or_insert(0usize)+=1;
        *history.entry(c).or_insert(0usize)+=1;
    }
    let n=x.len() as f64;
    joint.iter().map(|(&(a,b,c),&v)| {
        v as f64/n*(v as f64*history[&c] as f64/(xh[&(a,c)] as f64*yh[&(b,c)] as f64)).ln()
    }).sum::<f64>().max(0.)
}

/// Shuffle target states within each history stratum.
fn permutation_p(x:&[usize],y:&[usize],h:&[usize],count:usize,rng:&mut ChaCha8Rng)->f64 {
    let observed=information(x,y,h);
    let mut groups:BTreeMap<usize,Vec<usize>>=BTreeMap::new();
    for (i,&v) in h.iter().enumerate() {groups.entry(v).or_default().push(i);}
    let mut exceed=0usize;
    for _ in 0..count {
        let mut shuffled=y.to_vec();
        for indices in groups.values() {
            let mut values:Vec<_>=indices.iter().map(|&i|y[i]).collect();
            values.shuffle(rng);
            for (&i,v) in indices.iter().zip(values) {shuffled[i]=v;}
        }
        if information(x,&shuffled,h)>=observed-1e-12 {exceed+=1;}
    }
    (exceed+1) as f64/(count+1) as f64
}

/// Discover lagged single-source and two-source predictive candidates.
///
/// Rows must be equally spaced and time ordered. Each candidate conditions on
/// the target state one row before prediction. Both interaction inputs use the
/// same lag and exclude the target. Permutation p-values assume exchangeability
/// within history strata and are not adjusted for multiple comparisons.
pub fn discover(frame:&Frame,c:&StateInteractionConfig)->Result<StateInteractionResult> {
    frame.validate()?;
    let n=frame.columns.len();
    if n<2 || c.max_lag==0 || c.max_lag>=frame.rows.len() ||
        c.bins<2 || c.bins>32 || c.permutations==0 || c.permutations>100_000 ||
        !c.alpha.is_finite() || c.alpha<=0. || c.alpha>=1. ||
        !c.min_gain.is_finite() || c.min_gain<0. || c.max_tests==0 {
        return Err("invalid state interaction configuration or data".into());
    }
    let cols:Vec<_>=(0..n).map(|i|states(&frame.column(i),c.bins)).collect();
    let mut rng=ChaCha8Rng::seed_from_u64(c.seed);
    let mut result=StateInteractionResult{state_links:vec![],interaction_links:vec![],tests:0};
    for lag in 1..=c.max_lag {
        for target in 0..n {
            let y=&cols[target][lag..];
            let h=&cols[target][lag-1..frame.rows.len()-1];
            let sources:Vec<_>=(0..n).filter(|&i|i!=target).collect();
            let mut single=vec![0.;n];
            for &source in &sources {
                if result.tests>=c.max_tests {return Err("discovery test budget exceeded".into());}
                let x=&cols[source][..frame.rows.len()-lag];
                single[source]=information(x,y,h);
                let p=permutation_p(x,y,h,c.permutations,&mut rng);
                result.tests+=1;
                if p<=c.alpha {
                    result.state_links.push(StateLink{source:frame.columns[source].clone(),
                        target:frame.columns[target].clone(),lag,information:single[source],p_value:p});
                }
            }
            for (i,&a) in sources.iter().enumerate() {for &b in &sources[i+1..] {
                if result.tests>=c.max_tests {return Err("discovery test budget exceeded".into());}
                let mut pairs=BTreeMap::new();
                let x:Vec<_>=(0..y.len()).map(|t| {
                    let key=(cols[a][t],cols[b][t]);
                    let next=pairs.len();
                    *pairs.entry(key).or_insert(next)
                }).collect();
                let joint=information(&x,y,h);
                let gain=(joint-single[a].max(single[b])).max(0.);
                let p=permutation_p(&x,y,h,c.permutations,&mut rng);
                result.tests+=1;
                if p<=c.alpha && gain>=c.min_gain {
                    result.interaction_links.push(InteractionLink{
                        sources:[frame.columns[a].clone(),frame.columns[b].clone()],
                        target:frame.columns[target].clone(),lag,joint_information:joint,gain,joint_p_value:p});
                }
            }}
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn binary_states_survive_imbalanced_quantiles() {
        let values=[0.,1.,1.,1.,1.,1.];
        assert_eq!(states(&values,2),vec![0,1,1,1,1,1]);
        assert_eq!(states(&[4.,4.,4.],3),vec![0,0,0]);
    }
    #[test]
    fn conditional_information_known_values() {
        assert!((information(&[0,0,1,1],&[0,0,1,1],&[0;4])-std::f64::consts::LN_2).abs()<1e-12);
        assert!(information(&[0,0,1,1],&[0,0,1,1],&[0,0,1,1])<1e-12);
    }
    #[test]
    fn discovers_lagged_xor_interaction() {
        let mut rng=ChaCha8Rng::seed_from_u64(17);
        let mut rows=vec![];
        let (mut a,mut b)=(0usize,0usize);
        for _ in 0..800 {
            let y=a^b;
            a=rand::Rng::gen_range(&mut rng,0..2);
            b=rand::Rng::gen_range(&mut rng,0..2);
            rows.push(vec![a as f64,b as f64,y as f64]);
        }
        let frame=Frame{columns:vec!["a".into(),"b".into(),"out".into()],rows};
        let c=StateInteractionConfig{bins:2,permutations:39,..Default::default()};
        let r=discover(&frame,&c).unwrap();
        assert!(r.interaction_links.iter().any(|l|l.sources==["a","b"] && l.target=="out" && l.gain>0.4));
    }
    #[test]
    fn validates_limits() {
        let f=Frame{columns:vec!["a".into(),"b".into()],rows:vec![vec![0.,1.],vec![1.,0.],vec![0.,1.]]};
        assert!(discover(&f,&StateInteractionConfig{max_lag:3,..Default::default()}).is_err());
        assert!(discover(&f,&StateInteractionConfig{max_tests:1,..Default::default()}).is_err());
    }
}
