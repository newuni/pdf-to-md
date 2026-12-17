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

/// Un PDF de sólo propietario (contraseña de usuario vacía) debe abrirse.
///
/// Es el caso habitual en pliegos y documentos firmados. Necesita `qpdf` para
/// generar el fichero; sin él el test se salta en vez de fallar, porque los
/// runners de Windows y macOS no lo traen.
#[test]
fn an_owner_only_pdf_still_opens() {
    let qpdf = match which_qpdf() {
        Some(p) => p,
        None => {
            eprintln!("qpdf no disponible; se salta el caso owner-only");
            return;
        }
    };

    let dir = PathBuf::from("/tmp/pdf-to-md-encrypted");
    std::fs::create_dir_all(&dir).expect("crear el directorio");
    let plain = dir.join("owner-claro.pdf");
    std::fs::write(&plain, plain_pdf()).expect("escribir el PDF claro");

    let encrypted = dir.join("owner-cifrado.pdf");
    let proc = std::process::Command::new(&qpdf)
        .args([
            "--encrypt",
            "ownerpass",
            "",
            "256",
            "--allow-insecure",
            "--",
            plain.to_str().unwrap(),
            encrypted.to_str().unwrap(),
        ])
        .output()
        .expect("lanzar qpdf");
    assert!(
        proc.status.success() || proc.status.code() == Some(3),
        "qpdf falló: {}",
        String::from_utf8_lossy(&proc.stderr)
    );

    let doc = engine::bind(&encrypted).expect("un PDF de sólo propietario debe abrirse");
    assert!(
        !doc.get_pages().is_empty(),
        "el PDF owner-only tiene una página"
    );
}

fn which_qpdf() -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join("qpdf"))
        .find(|p| p.is_file())
}

/// Un PDF de una página con su tabla `xref` correcta, porque `qpdf` rechaza el
/// que sólo tiene `startxref 0` y sin tabla.
fn plain_pdf() -> Vec<u8> {
    let bodies: Vec<&[u8]> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".as_slice(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".as_slice(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>".as_slice(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".as_slice(),
        b"<< /Length 30 >>\nstream\nBT /F1 12 Tf 48 700 Td (texto) Tj ET\nendstream".as_slice(),
    ];

    let mut out: Vec<u8> = Vec::with_capacity(512);
    out.extend_from_slice(b"%PDF-1.4\n");
    let mut offsets = Vec::with_capacity(bodies.len());
    for (i, body) in bodies.iter().enumerate() {
        offsets.push(out.len() as u32);
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }

    let xref_at = out.len() as u32;
    out.extend_from_slice(b"xref\n0 6\n");
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer << /Size 6 /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n").as_bytes(),
    );
    out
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
