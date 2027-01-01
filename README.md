# CausaLens

CausaLens is a standalone, typed Rust library for metric-based root cause analysis
 of incidents. Trying to match the capabilities of pyRCA. This is still at the
early stages of development. PRs, RFPs, RFCs welcome.
Use the crate directly in a Rust application. Consider giving it a star if you
find this useful.

## Use

Add the extracted folder as a path dependency in your application's Cargo.toml.

```toml
[dependencies]
causalens = { path = "../causalens" }
```

Rust 1.89 or newer is required. The library uses CPU-only numerical routines.
Run the included Rust example with `cargo run --release --example workflow`.
Use `cargo test` for the included tests.

## Examples

See the [capability examples](examples/README.md) for runnable programs covering
each analyzer, discovery method, graph tools, JSON input, simulation,
transformations and persistence. For example

```sh
cargo run --release --example random_walk
cargo run --release --example json_file
```

## Testing

Unit tests live alongside the implementation in each module under
`src/`. They cover frame validation and persistence, statistical detection,
graph traversal and evaluation, RCA analyzers, causal discovery, RCD,
simulation, transformations, and JSON parsing and analysis.

```sh
cargo test
cargo test --all-targets
cargo test --lib stats::tests
```

The `tests/` directory also contains integration tests that exercise the
public library interface. Tests use fixed seeds where randomness is involved.

```rust
use causalens::{Frame, stats::{StatsDetector, DetectorConfig}};

let normal = Frame {
    columns: vec!["latency".into()],
    rows: vec![vec![10.0], vec![11.0], vec![9.0], vec![10.0]],
};
let incident = Frame {
    columns: normal.columns.clone(),
    rows: vec![vec![80.0]; 5],
};
let detector = StatsDetector::train(&normal, DetectorConfig::default())?;
let result = detector.predict(&incident)?;
println!("{:?}", result.anomalous_metrics);
# Ok::<(), String>(())
```

Rows are samples in time order and columns are named metrics. Graph edges point
from cause to effect. Graph-based training requires graph nodes and frame columns
in the same order. Pass finite values and align timestamps before constructing
a frame. No implicit missing-value imputation is performed.

## JSON input

Use `causalens::json::analyze_str` to pass JSON text directly to the library.
The graph is optional. When supplied, the library also runs random-walk and
hypothesis-testing analysis.

```rust
use causalens::json;

let input = r#"{
  "normal": {
    "columns": ["cpu", "latency"],
    "rows": [[10, 20], [11, 22], [9, 18], [10, 21]]
  },
  "incident": {
    "columns": ["cpu", "latency"],
    "rows": [[90, 180], [92, 184], [95, 190]]
  },
  "graph": {
    "nodes": ["cpu", "latency"],
    "edges": [["cpu", "latency"]]
  }
}"#;
let result = json::analyze_str(input)?;
println!("{}", json::to_string(&result)?);
# Ok::<(), String>(())
```

Frames also accept arrays of metric records, such as
`[{"cpu":10,"latency":20},{"cpu":11,"latency":22}]`. Record keys are
sorted alphabetically, so graph nodes must use that order. Every record must
contain the same numeric keys. Use explicit columns and rows when ordering
matters. Normal and incident frames must have identical columns.

Optional `detector` and `walk` objects accept fields from
`DetectorConfig` and `WalkConfig`. Omitted fields use defaults. Invalid
JSON, inconsistent records, nonfinite values and invalid graphs return errors.
Use `json::frame_from_str` for a frame alone, or `json::from_str::<T>`
to deserialize another Serde-compatible type. JSON parsing does not require
running a command-line application.

## Feature coverage

| Capability | Rust interface | Status |
| --- | --- | --- |
| Statistical anomaly detection | `stats::StatsDetector` | Mean/median bounds, smoothing, per-metric settings, manual bounds, labels and row indices |
| Epsilon diagnosis | `analyzers::EpsilonDiagnosis` | Bootstrap thresholds and squared correlation; equal-length windows |
| Bayesian inference | `analyzers::BayesianNetwork` | Binary maximum likelihood, conditional tables, latent causes, posterior/likelihood, exact variable elimination |
| Random walk | `analyzers::RandomWalk` | Correlation or partial correlation, weighted walks, seeded sampling and paths |
| Hypothesis testing | `analyzers::HypothesisTesting` | Linear regression residuals, max/min/sum aggregation, optional descendant adjustment |
| Root cause discovery | `rcd::find_root_causes` | Localized conditional chi-square search with chunking |
| PC | `discovery::pc` | Stable skeleton, Gaussian conditional tests, collider orientation and DAG conversion |
| State interactions | `discovery::state_interactions` | State interactions capability |
| FCI | `causalens::fci` | Fast Causal Inference algorithm |
| Fault Tree Analysis | `causalens:fault_tree` | Fault tree analysis |
| mRMR | `causalens:mrmr` | mimimum Redundancy and Maximum Relevance |
| GES / FGES | `discovery::equivalence_search` | Bounded Gaussian BIC equivalence search, shared implementation |
| LiNGAM | `discovery::lingam` | Direct ordering with entropy contrast and linear coefficients |
| Domain knowledge | `discovery::Knowledge` | Root, leaf, forbidden and required links |
| Graph tools | `graph` | Adjacency conversion, roots, paths, cycle validation, precision/recall/F1/SHD |
| Simulation | `simulation` | Connected DAGs, structural models, four noise distributions, four functions, three fault types |
| Data preparation | `transform` | Scaling, discretization and outlier removal |
| Model persistence | `save` / `load` | Typed binary serialization |

See [coverage notes](docs/compatibility.md) for operational limits.

## License

BSD 3-Clause. See LICENSE.
