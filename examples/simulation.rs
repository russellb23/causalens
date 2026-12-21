use causalens::simulation::{ generate_dag, StructuralModel, Noise, Function, Fault, FaultKind };

fn main() -> Result<(), String> {
    let graph = generate_dag(5, 6, 42)?;
    let model = StructuralModel::new(graph, Noise::Laplace, Function::Identity, 7)?;
    let normal = model.generate(100, 1, None)?;
    let fault = Fault { node: 2, magnitude: 8.0, kind: FaultKind::Shift };
    let incident = model.generate(100, 2, Some(&fault))?;
    println!("Generated {} normal and {} incident rows", normal.rows.len(), incident.rows.len());
    Ok(())
}
