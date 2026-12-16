//! `DiskSerializer` sobre un PDF real de `samples/`: los PNG se escriben, las
//! imágenes repetidas no se duplican y todo enlace del Markdown apunta a un
//! fichero que existe.

use std::path::{Path, PathBuf};
use std::process::Command;

use pdf_to_md::{engine, md};

/// El crate vive en la raíz del repositorio.
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Cargo fija esta variable para los tests de integración, así que el test no
/// depende de que `cargo build --release` haya corrido antes: en CI el paso
/// `Build` va después del `Test`.
fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_pdf-to-md"))
}

fn convert(pdf: &str, out: &Path) -> String {
    let status = Command::new(bin())
        .args([
            "--images-dir",
            out.to_str().expect("ruta UTF-8"),
            "--no-image-ocr",
            "--force",
            "convert",
            pdf,
            "/tmp/image-serializer.md",
        ])
        .current_dir(root())
        .status()
        .expect("ejecutar el binario");
    assert!(status.success(), "el binario debe convertir {pdf}");
    std::fs::read_to_string("/tmp/image-serializer.md").expect("leer el Markdown")
}

/// `figures-back.pdf` trae figuras repetidas entre bloques, así que ejercita la
/// deduplicación sin necesidad de un fixture nuevo.
#[test]
fn every_link_points_at_a_png_that_exists() {
    let dir = std::env::temp_dir().join("image-serializer-links");
    let _ = std::fs::remove_dir_all(&dir);

    let md = convert("samples/figures-back.pdf", &dir);
    let links: Vec<String> = md
        .lines()
        .filter(|l| l.starts_with("![figura"))
        .filter_map(|l| {
            let start = l.rsplit_once("](")?.1;
            start.strip_suffix(')')?.to_string().into()
        })
        .collect();

    assert!(
        links.len() >= 8,
        "esperaba imágenes: {} enlaces",
        links.len()
    );

    for link in &links {
        let path = PathBuf::from(
            link.strip_prefix(dir.to_str().expect("dir"))
                .expect("prefijo"),
        );
        let bytes = std::fs::read(root().join(&dir).join(path.file_name().expect("nombre")))
            .unwrap_or_else(|e| panic!("{link}: {e}"));
        assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n", "{link} no es un PNG");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Un bloque repetido no se codifica dos veces.
///
/// `figures-back.pdf` repite 7 imágenes en 16 bloques. El nombre del PNG es
/// determinista (`fig-p{página}-{id}`), así que contar ficheros en disco no
/// detecta la duplicación: se mira cuántos PNG se codificaron.
#[test]
fn a_repeated_image_is_encoded_once() {
    let dir = std::env::temp_dir().join("image-serializer-dedup");
    let _ = std::fs::remove_dir_all(&dir);

    let doc = engine::bind(&root().join("samples/figures-back.pdf")).expect("abrir el PDF");
    // Sin OCR: el test mira la geometría del raster, no el texto, y OCR sobre
    // este PDF cuesta ~70 s.
    let ir = engine::extract_with_options(
        &doc,
        &engine::ExtractOptions {
            ocr_min_chars: 80,
            enable_ocr: false,
        },
    )
    .expect("extraer el IR");
    let blocks = ir.pages.iter().flat_map(|p| p.blocks.iter()).count();
    let unique = ir
        .pages
        .iter()
        .flat_map(|p| p.blocks.iter())
        .filter_map(|b| b.image.as_ref())
        .map(|i| i.id)
        .collect::<std::collections::HashSet<_>>()
        .len();

    let mut ser = md::DiskSerializer::new(&dir);
    let rendered = md::render_with(&ir, &mut ser).expect("render");

    assert_eq!(
        ser.encoded(),
        unique,
        "{}/{} bloques deberían codificar {} PNG",
        ser.encoded(),
        blocks,
        unique
    );
    assert!(unique < blocks, "el fixture debe repetir imágenes");
    assert!(rendered.contains("fig-p"), "sin enlaces a PNG");

    let _ = std::fs::remove_dir_all(&dir);
}
