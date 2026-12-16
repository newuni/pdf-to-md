//! `CCITTFaxDecode` en `raw_image` (REQ-EXT-6).
//!
//! Ningún PDF de `input/` usa `CCITTFaxDecode`, así que un test que sólo
//! comprobara "no da pánico" no valdría. Aquí el fixture es un stream Group 4
//! real generado por `tools/make_ccitt_fixture.py` a partir de texto
//! renderizado en 1 bit, y la comprobación final es que `ocrs` recupera el
//! texto: si la inversión blanco/negro sale mal, el OCR no lo lee.

use std::path::PathBuf;

use anyhow::{Context, Result};
use lopdf::Document;
use pdf_to_md::extract::raw_image;

const WIDTH: usize = 1728;
const HEIGHT: usize = 256;
const TEXT: &str = "HOLA MUNDO 12345";

fn fixture() -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden/ccitt.g4");
    std::fs::read(&path).expect("fixture ccitt.g4")
}

/// Un PDF mínimo con un XObject de imagen `CCITTFaxDecode`.
///
/// `parms` permite forzar `BlackIs1` y `/Decode` para probar la inversión.
fn pdf(parms: &str, decode: &str) -> Vec<u8> {
    let data = fixture();
    let head = format!(
        r#"%%PDF-1.4
1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj
3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 {WIDTH} {HEIGHT}]
  /Resources << /XObject << /Im1 4 0 R >> >> /Contents 5 0 R >> endobj
4 0 obj << /Type /XObject /Subtype /Image /Width {WIDTH} /Height {HEIGHT}
  /ColorSpace /DeviceGray /BitsPerComponent 1
  /Filter /CCITTFaxDecode /DecodeParms << {parms} >> {decode}
  /Length {} >>
stream
"#,
        data.len(),
    );
    let tail = format!(
        r#"
endstream
endobj
5 0 obj << /Length 0 >>
stream
q {WIDTH} 0 0 {HEIGHT} 0 0 cm /Im1 Do Q
endstream
endobj
trailer << /Size 6 /Root 1 0 R >>
startxref
0
%%EOF
"#,
    );

    let mut out = head.into_bytes();
    out.extend_from_slice(&data);
    out.extend_from_slice(tail.as_bytes());
    out
}

fn image(bytes: &[u8]) -> Result<pdf_to_md::extract::RawImage> {
    let doc = Document::load_mem(bytes).context("abrir el PDF")?;
    let ids: Vec<lopdf::ObjectId> = doc.get_pages().values().copied().collect();
    let page = doc
        .get_object(*ids.first().context("al menos una página")?)
        .context("página")?
        .as_dict()
        .context("diccionario")?
        .clone();
    let height = pdf_to_md::extract::page_height(&page);
    let placements =
        pdf_to_md::extract::image_placements(&doc, &page, height).context("placements")?;
    raw_image(&doc, placements[0].xref).context("raw_image")
}

/// El mapa debe traer texto: píxeles negros sobre fondo blanco.
fn has_glyphs(img: &pdf_to_md::extract::RawImage) -> bool {
    img.data.iter().any(|v| *v == 0) && img.data.iter().any(|v| *v == 255)
}

#[test]
fn a_group4_stream_is_decoded_to_a_bitmap() {
    let img = image(&pdf("/K -1 /Columns 1728 /Rows 256", "")).expect("raw_image");

    assert_eq!(img.width, WIDTH);
    assert_eq!(img.height, HEIGHT);
    assert_eq!(img.channels, 1, "un mapa de 1 bit no tiene canales");
    assert!(img.gray, "1 bit es escala de grises");
    assert_eq!(img.data.len(), WIDTH * HEIGHT);
    assert!(has_glyphs(&img), "el mapa no trae ningún glifo");
}

/// `BlackIs1 = true` invierte el mapa: el texto queda blanco sobre negro.
#[test]
fn black_is_1_inverts_the_bitmap() {
    let plain = image(&pdf("/K -1 /Columns 1728 /Rows 256", "")).expect("sin parms");
    let inverted = image(&pdf("/K -1 /Columns 1728 /Rows 256 /BlackIs1 true", ""))
        .expect("con BlackIs1");

    let dark = plain.data.iter().filter(|v| **v == 0).count();
    let light = plain.data.iter().filter(|v| **v == 255).count();
    let inv_dark = inverted.data.iter().filter(|v| **v == 0).count();
    let inv_light = inverted.data.iter().filter(|v| **v == 255).count();

    assert_eq!(dark, inv_light, "BlackIs1 no invierte los negros");
    assert_eq!(light, inv_dark, "BlackIs1 no invierte los blancos");
}

/// `/Decode [1 0]` debe dar la misma inversión que `BlackIs1`.
#[test]
fn decode_array_inverts_like_black_is_1() {
    let black = image(&pdf("/K -1 /Columns 1728 /Rows 256 /BlackIs1 true", ""))
        .expect("BlackIs1");
    let array = image(&pdf("/K -1 /Columns 1728 /Rows 256", " /Decode [1 0]"))
        .expect("/Decode");

    let same = black.data.len() == array.data.len()
        && black.data.iter().zip(&array.data).all(|(a, b)| a == b);
    assert!(
        same,
        "/Decode [1 0] y BlackIs1 deben coincidir"
    );
}

/// La prueba que de verdad importa: `ocrs` lee el texto del stream.
#[test]
fn ocr_reads_the_text_of_a_group4_stream() {
    let img = image(&pdf("/K -1 /Columns 1728 /Rows 256", "")).expect("raw_image");
    let rgb = img.to_rgb().expect("rgb");

    let mut engine = pdf_to_md::ocrs::engine().expect("motor");
    let text = pdf_to_md::ocrs::recognize(&mut engine, &rgb, WIDTH as u32, HEIGHT as u32)
        .expect("ocr");

    let alnum: String = text
        .chars()
        .filter(|c| c.is_alphanumeric() || *c == ' ')
        .collect();
    assert!(
        alnum.contains("HOLA") || alnum.contains("MUNDO"),
        "el OCR no recuperó el texto: {text:?}"
    );
}

/// `JBIG2Decode` debe reportarse, no fallar en silencio.
#[test]
fn jbig2_is_reported_as_unsupported() {
    let mut bytes = String::from_utf8_lossy(&pdf("/K -1 /Columns 1728 /Rows 256", ""))
        .to_string();
    bytes = bytes.replace("/Filter /CCITTFaxDecode", "/Filter /JBIG2Decode");

    let err = image(&bytes.into_bytes()).expect_err("JBIG2 debe fallar");
    assert!(
        format!("{err:#}").contains("JBIG2Decode"),
        "el error no nombra el filtro: {err:#}"
    );
}