//! Un PDF cifrado sin clave debe fallar de forma explícita, no en silencio.
//!
//! `lopdf` abre el fichero y devuelve cero páginas cuando el diccionario de
//! documento está cifrado y no se aporta contraseña. Sin esta comprobación
//! `batch` informaba `converted=1` con un `.md` de 0 bytes y salida 0.

use std::path::PathBuf;

use pdf_to_md::engine;

/// Un PDF con `/Encrypt` en el trailer y sin páginas legibles.
fn encrypted() -> Vec<u8> {
    let bytes = format!(
        r#"%%PDF-1.7
 1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
 2 0 obj << /Type /Pages /Kids [ ] /Count 0 >> endobj
 3 0 obj << /Filter /AES256 /V 4 /R 4 /Length 32 >> endobj
trailer << /Size 4 /Root 1 0 R /Encrypt 3 0 R >>
startxref
0
%%EOF
"#
    );
    bytes.into_bytes()
}

/// `engine::bind` avisa de que el PDF está cifrado.
#[test]
fn an_encrypted_pdf_fails_loudly() {
    let dir = PathBuf::from("/tmp/pdf-to-md-encrypted");
    std::fs::create_dir_all(&dir).expect("crear el directorio");
    let path = dir.join("cifrado-test.pdf");
    std::fs::write(&path, encrypted()).expect("escribir el PDF");

    let err = engine::bind(&path).expect_err("un PDF cifrado sin clave debe fallar");
    let msg = format!("{err}");
    assert!(
        msg.contains("cifrado"),
        "el mensaje debe decir que está cifrado, dice: {msg}"
    );
}

/// Un PDF sin cifrado sigue cargando con normalidad.
#[test]
fn an_unencrypted_pdf_still_loads() {
    let dir = PathBuf::from("/tmp/pdf-to-md-encrypted");
    std::fs::create_dir_all(&dir).expect("crear el directorio");
    let path = dir.join("claro-test.pdf");
    std::fs::write(
        &path,
        r#"%%PDF-1.4
 1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
 2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj
 3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]
    /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj
 4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj
 5 0 obj << /Length 30 >>
stream
BT /F1 12 Tf 48 700 Td (texto) Tj ET
endstream
endobj
trailer << /Size 6 /Root 1 0 R >>
startxref
0
%%EOF
"#
        .as_bytes(),
    )
    .expect("escribir el PDF");

    let doc = engine::bind(&PathBuf::from(&path)).expect("un PDF claro debe cargar");
    assert!(!doc.get_pages().is_empty(), "el PDF claro tiene una página");
}
