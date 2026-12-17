//! Un espacio de color `/Separation` debe llegar al IR, no perderse en silencio.
//!
//! `/Separation` trae su propia transformación de tinte, y el valor de muestra es
//! cantidad de tinta (1.0 = tinta plena), lo contrario que la luminancia de
//! `/DeviceGray`. Por eso `color_space` devolvía `unsupported colour space array`
//! y la figura desaparecía: 8 imágenes del RISE bluepaper, repetidas en 5 páginas.

use std::path::PathBuf;

use pdf_to_md::engine;
use pdf_to_md::ir::Channel;

/// Dos muestras de `/FunctionType 0`: tinta 0 sale blanca, tinta plena sale negra.
fn function() -> Vec<u8> {
    vec![0xff, 0xff, 0xff, 0x00, 0x00, 0x00]
}

/// Un PDF de una página con una imagen 2x1 en `/Separation /Black /DeviceRGB`.
fn pdf() -> Vec<u8> {
    let fn_stream = function();
    let mut out = Vec::with_capacity(512);
    out.extend_from_slice(b"%PDF-1.4\n");
    out.extend_from_slice(b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n");
    out.extend_from_slice(b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n");
    out.extend_from_slice(
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
          /Resources << /XObject << /Im1 100 0 R >> >> /Contents 4 0 R >> endobj\n",
    );
    out.extend_from_slice(
        b"4 0 obj << /Length 26 >>\nstream\nq 1 0 0 1 0 0 cm /Im1 Do Q\nendstream\nendobj\n",
    );
    out.extend_from_slice(
        b"100 0 obj << /Type /XObject /Subtype /Image /Width 2 /Height 1 \
          /ColorSpace [/Separation /Black /DeviceRGB 200 0 R] /BitsPerComponent 8 \
          /Length 2 >>\nstream\n",
    );
    // Un byte de tinta por píxel: 0 (sin tinta) y 255 (tinta plena).
    out.extend_from_slice(&[0x00, 0xff]);
    out.extend_from_slice(b"\nendstream\nendobj\n");
    out.extend_from_slice(
        format!(
            "200 0 obj << /FunctionType 0 /Domain [0 1] /Range [0 1 0 1 0 1] \
             /Size [2] /BitsPerSample 8 /Length {} >>\nstream\n",
            fn_stream.len()
        )
        .as_bytes(),
    );
    out.extend_from_slice(&fn_stream);
    out.extend_from_slice(b"\nendstream\nendobj\n");
    out.extend_from_slice(b"trailer << /Size 101 /Root 1 0 R >>\nstartxref\n0\n%%EOF\n");
    out
}

/// La imagen llega al IR con los canales de la transformación de tinte.
#[test]
fn a_separation_image_reaches_the_ir() {
    let dir = PathBuf::from("/tmp/pdf-to-md-separation");
    std::fs::create_dir_all(&dir).expect("crear el directorio");
    let path = dir.join("separation.pdf");
    std::fs::write(&path, pdf()).expect("escribir el PDF");

    let doc = engine::bind(&path).expect("abrir el PDF");
    let ir = engine::extract(&doc).expect("extract");
    let images = ir.images();

    assert_eq!(images.len(), 1, "el /Separation debe llegar al IR");
    let img = images[0].1;
    assert_eq!(img.raster.width, 2, "anchura");
    assert_eq!(img.raster.height, 1, "altura");
    assert_eq!(
        img.raster.channel,
        Channel::Rgb,
        "la transformación sale en RGB"
    );
    assert_eq!(
        img.raster.data,
        vec![0xff, 0xff, 0xff, 0x00, 0x00, 0x00],
        "la tinta 0 sale blanca y la plena negra, sin invertir"
    );
}
