//! Sonda de desarrollo: imprime la forma de entrada y salida del modelo de
//! reconocimiento. No forma parte del camino de conversión.

fn main() -> anyhow::Result<()> {
    let rec = rten::Model::load_static_slice(include_bytes!("../../models/text-recognition.onnx"))?;
    let out_id = rec.output_ids()[0];
    let info = rec.node_info(out_id).ok_or(anyhow::anyhow!("sin salida"))?;
    println!("output shape: {:?}", info.shape());
    let inp = rec.input_ids()[0];
    let shape = rec.node_info(inp).ok_or(anyhow::anyhow!("sin entrada"))?;
    println!("input shape: {:?}", shape.shape());
    Ok(())
}
