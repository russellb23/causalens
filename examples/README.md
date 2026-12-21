# Capability examples

Run each example from the library directory with `cargo run --release --example NAME`.
Examples are independent Rust programs using the public library API.

| NAME | Capability |
| --- | --- |
| `stats_detector` | Train, predict and update anomaly bounds |
| `statistics` | Mean, variance, quantiles and correlation |
| `epsilon` | Bootstrap-based epsilon diagnosis |
| `random_walk` | Rank graph roots from anomalous metrics |
| `hypothesis_testing` | Score regression residuals with descendant adjustment |
| `bayesian` | Train a binary network, add a latent cause and query its posterior |
| `discovery` | PC, GES, FGES and LiNGAM with domain constraints |
| `rcd` | Localized conditional-independence root cause discovery |
| `graph_tools` | Graph traversal, adjacency, evaluation and DAG extension |
| `simulation` | Generate synthetic metric data and inject a fault |
| `transforms` | Scaling, discretization and outlier filtering |
| `persistence` | Save and restore a trained detector |
| `json_file` | Analyze the bundled JSON input in `data/incident.json` |
| `json_input` | Analyze inline JSON and serialize results |
| `workflow` | End-to-end simulation, detection and RCA |
| `measure` | Time detector and regression operations |

The shared example data in `common/mod.rs` represents database → API → latency.
The persistence example creates and removes a model in a dedicated temporary
directory. An existing directory with the same name causes an error.
The timing example reports local elapsed times and is not a controlled benchmark.
