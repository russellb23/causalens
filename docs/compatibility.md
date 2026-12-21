# Compatibility and performance

## Computation limits

* Exact Bayesian inference limits intermediate factors to 20 variables.
  Training supports up to 256 nodes and 16 parents per node. Dense networks
  can still require significant memory. Underflow can occur for very large
  networks with unlikely evidence.
* PC limits conditioning depth to four and discovery to 256 metrics.
  Runtime increases combinatorially with depth and graph density.
* Equivalence search is limited to eight metrics and 4,096 DAGs per class.
  It caches local scores. The faster DAG-space alternative is available as
  `greedy_bic`.
* RCD bounds chunk size, bins and conditioning depth. Sparse contingency tables
  can make chi-square tests unreliable.
* Random walks use a seeded generator. Runtime grows with anomalies, steps and
  repeats. Partial correlation requires additional regressions.
* Simulation and frame storage are in memory. Size inputs to available memory.

Release builds enable thin LTO. Algorithms run synchronously and do not start
background threads. Call them from a blocking worker when integrating with an
asynchronous runtime. Reuse fitted models rather than retraining on each
incident. Set explicit seeds for repeatable runs within this implementation.

## Known differences

* The reference PC implementation uses a full causal-learn orientation pipeline. The Rust version
  uses collider orientation and deterministic acyclic orientation for remaining
  edges. It does not guarantee the same CPDAG or DAG.
* The equivalence search enumerates covered reversals and scores candidate DAGs
  with Gaussian BIC. It is bounded for small graphs and is not Tetrad FGES.
* The statistical detector returns row indices instead of timestamps and
  rejects nonfinite inputs. Its score window follows the half-open
  centered window.
* Bayesian inference uses exact factor elimination. Root cause paths contain
  one shortest path rather than every scored path. Only binary variables are
  supported.
* RCD implements a bounded conditional-independence search with quantile
  discretization. It is not a line-for-line port of the reference skeleton
  discovery implementation.
* Hypothesis testing scores are absolute standardized residuals. The optional
  descendant adjustment uses the original scores during traversal.
* Binary persistence is intended for trusted, same-version model files.
  Loading untrusted files can consume excessive memory.

## Verification

The repository includes Rust unit/integration tests and a complete example.
Build and run them in release mode in your environment.
