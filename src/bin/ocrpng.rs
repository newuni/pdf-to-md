//! OCR de un PNG de pie de página, para construir el GT completo.
fn main() {
    let path = std::env::args().nth(1).expect("png");
    let img = image::open(&path).expect("abrir png").to_rgb8();
    let (w, h) = (img.width() as u32, img.height() as u32);
    let mut engine = pdf_to_md::ocrs::engine().expect("motor");
    let text = pdf_to_md::ocrs::recognize(&mut engine, img.as_raw(), w, h).expect("ocr");
    println!("{text}");
}
