mod common;
use causalens::graph::{ evaluate, pdag_to_dag, Graph };

fn main() -> Result<(), String> {
    let graph = common::graph();
    println!("Roots: {:?}", graph.roots()?);
    println!("Path: {:?}", graph.shortest_path(0, 2)?);
    let copy = Graph::from_adjacency(graph.nodes.clone(), &graph.adjacency()?)?;
    println!("Evaluation: {:?}", evaluate(&graph, &copy)?);
    let partial = Graph {
        nodes: vec!["a".into(), "b".into()],
        edges: vec![("a".into(), "b".into()), ("b".into(), "a".into())],
    };
    println!("DAG extension: {:?}", pdag_to_dag(&partial)?);
    Ok(())
}
