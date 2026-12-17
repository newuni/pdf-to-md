//! Un stream `DCTDecode` debe llegar al IR, no perderse en silencio.
//!
//! `lopdf` no descodifica JPEG y su `decode_filters` devuelve `Unimplemented`,
//! así que `raw_image` fallaba y `engine.rs` hacía `continue`: la figura
//! desaparecía sin aviso. En sólo 4 de los 22 PDFs de `input/` hay 151
//! referencias `DCTDecode`.

use std::path::PathBuf;

use pdf_to_md::engine;

/// Un JPEG 4x4 en memoria, generado con el mismo `image` que descodifica.
fn jpeg() -> Vec<u8> {
    let img = image::DynamicImage::new_rgb8(4, 4);
    let mut cursor = std::io::Cursor::new(Vec::new());
    img.write_to(&mut cursor, image::ImageFormat::Jpeg)
        .expect("escribir el JPEG");
    cursor.into_inner()
}

fn pdf(jpeg: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(jpeg.len() + 512);
    out.extend_from_slice(b"%PDF-1.4\n");
    out.extend_from_slice(b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n");
    out.extend_from_slice(b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n");
    out.extend_from_slice(
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
          /Resources << /XObject << /Im1 100 0 R >> >> /Contents 4 0 R >> endobj\n",
    );
    out.extend_from_slice(
        b"4 0 obj << /Length 44 >>\nstream\nq 1 0 0 1 0 0 cm /Im1 Do Q\nendstream\nendobj\n",
    );
    out.extend_from_slice(
        format!(
            "100 0 obj << /Type /XObject /Subtype /Image /Width 4 /Height 4 \
             /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {} >>\nstream\n",
            jpeg.len()
        )
        .as_bytes(),
    );
    out.extend_from_slice(jpeg);
    out.extend_from_slice(b"endstream\nendobj\n");
    out.extend_from_slice(b"trailer << /Size 101 /Root 1 0 R >>\nstartxref\n0\n%%EOF\n");
    out
}

/// La figura aparece en el IR con sus dimensiones reales.
#[test]
fn a_dctdecode_image_reaches_the_ir() {
    let jpeg = jpeg();
    let dir = PathBuf::from("/tmp/pdf-to-md-dct");
    std::fs::create_dir_all(&dir).expect("crear el directorio");
    let path = dir.join("dct.pdf");
    std::fs::write(&path, pdf(&jpeg)).expect("escribir el PDF");

    let doc = engine::bind(&path).expect("abrir el PDF");
    let ir = engine::extract(&doc).expect("extract");
    let images = ir.images();

    assert_eq!(images.len(), 1, "el DCTDecode debe llegar al IR");
    let img = images[0].1;
    assert_eq!(img.raster.width, 4, "anchura del JPEG");
    assert_eq!(img.raster.height, 4, "altura del JPEG");
}
