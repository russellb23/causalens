use causalens::stats::{ mean, variance, quantile, correlation };

fn main() {
    let x = [1.0, 2.0, 3.0, 4.0];
    let y = [2.0, 4.0, 6.0, 8.0];
    println!(
        "mean={}, variance={}, median={}, correlation={}",
        mean(&x),
        variance(&x),
        quantile(&x, 0.5),
        correlation(&x, &y)
    );
}
