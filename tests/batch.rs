//! `batch` debe convertir todos los PDFs que encuentra.
//!
//! El contador compartido arrancaba en `planned.len()`, y `fetch_add` devuelve
//! el valor *anterior*: el primer hilo veía de inmediato un índice fuera de
//! rango y abandonaba. El resultado era `converted=0` con un plan de 22.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Un PDF de una página, sólo texto.
fn pdf(text: &str) -> Vec<u8> {
    let content = format!("BT /F1 12 Tf 48 700 Td ({text}) Tj ET\n");
    format!(
        r#"%%PDF-1.4
 1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
 2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj
 3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]
   /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj
 4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj
 5 0 obj << /Length {} >>
stream
{}
endstream
endobj
trailer << /Size 6 /Root 1 0 R >>
startxref
0
%%EOF
"#,
        content.len(),
        content,
    )
    .into_bytes()
}

/// Tres PDFs en un directorio temporal, convertidos con `--workers N`.
fn batch(workers: usize) -> (usize, PathBuf) {
    let dir = std::env::temp_dir().join(format!("pdf-to-md-batch-{workers}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("in")).expect("crear el directorio");
    for (i, name) in ["a", "b", "c"].iter().enumerate() {
        std::fs::write(
            dir.join("in").join(format!("{name}.pdf")),
            pdf(&format!("documento {i}")),
        )
        .expect("escribir el PDF");
    }
    let out = dir.join("out");

    let run = Command::new(env!("CARGO_BIN_EXE_pdf-to-md"))
        .args([
            "batch",
            dir.join("in").to_str().unwrap(),
            "--output-dir",
            out.to_str().unwrap(),
            "--workers",
            &workers.to_string(),
        ])
        .output()
        .expect("ejecutar el binario");
    let stdout = String::from_utf8_lossy(&run.stdout).to_string();

    let converted = stdout
        .split("converted=")
        .nth(1)
        .and_then(|s| s.split(' ').next().unwrap_or("0").parse().ok())
        .unwrap_or(0);
    let _ = Path::new(&out);
    (converted, dir)
}

/// Cada worker debe encontrar trabajo: el contador no empieza fuera de rango.
#[test]
fn every_worker_picks_up_work() {
    for workers in [1, 2, 4] {
        let (converted, dir) = batch(workers);
        let md = std::fs::read_dir(dir.join("out"))
            .expect("el directorio de salida")
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|x| x == "md"))
            .count();
        assert_eq!(converted, 3, "--workers {workers}: {converted} convertidos");
        assert_eq!(md, 3, "--workers {workers}: {md} .md generados");
        std::fs::remove_dir_all(&dir).ok();
    }
}
