fn main() {
    let rec = rten::Model::load_static_slice(include_bytes!("../../models/text-recognition.onnx"))
        .unwrap();
    let out_id = rec.output_ids()[0];
    let info = rec.node_info(out_id).unwrap();
    println!("output shape: {:?}", info.shape());
    let inp = rec.input_ids()[0];
    println!("input shape: {:?}", rec.node_info(inp).unwrap().shape());
}
