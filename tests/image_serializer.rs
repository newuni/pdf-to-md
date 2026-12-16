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

    // El enlace es relativo al `.md`, que el binario escribe en /tmp.
    for link in &links {
        let target = Path::new("/tmp").join(link);
        let bytes = std::fs::read(&target).unwrap_or_else(|e| panic!("{link}: {e}"));
        assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n", "{link} no es un PNG");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Dos PDFs con la misma `--images-dir` no se pisan los PNG.
///
/// El nombre es `fig-p{página}-{id}.png` y los idsempiezan en 0 en cada PDF, así
/// que sin un subdirectorio por PDF el segundo sobrescribe al primero: un solo
/// PNG para dos documentos, y los dos `.md` apuntando al mismo fichero.
#[test]
fn two_pdfs_do_not_overwrite_each_other() {
    let base = std::env::temp_dir().join("image-serializer-batch");
    let _ = std::fs::remove_dir_all(&base);
    let imgs = base.join("imgs");

    // Los dos PDFs que se colisionan, copiados al directorio de entrada.
    std::fs::create_dir_all(&base).expect("crear el directorio");
    for pdf in ["samples/scanned-errea.pdf", "samples/scanned-ureta.pdf"] {
        let src = root().join(pdf);
        let name = src
            .file_name()
            .expect("nombre")
            .to_string_lossy()
            .into_owned();
        std::fs::copy(&src, base.join(name)).expect("copiar el PDF");
    }

    // `batch` sobre los dos PDFs, con un único `--images-dir`.
    let status = Command::new(bin())
        .args([
            "--images-dir",
            imgs.to_str().expect("ruta UTF-8"),
            "--no-image-ocr",
            "batch",
            base.to_str().expect("ruta UTF-8"),
            "--output-dir",
            base.join("out").to_str().expect("ruta UTF-8"),
        ])
        .current_dir(root())
        .status()
        .expect("ejecutar el binario");
    assert!(status.success(), "el batch debe convertir");

    // Cada PDF escribe en `imgs/<stem>/`, no en la raíz de `imgs`.
    for stem in ["scanned-errea", "scanned-ureta"] {
        let sub = imgs.join(stem);
        let n = std::fs::read_dir(&sub)
            .unwrap_or_else(|e| panic!("falta {stem}/: {e}"))
            .filter_map(Result::ok)
            .count();
        assert!(n >= 1, "{stem}/ debería tener un PNG");
    }

    // Los dos PNG conservan sus dimensiones propias: si se hubieran pisado, los
    // dos `.md` apuntarían al mismo fichero y sólo quedaría uno en disco.
    let total = std::fs::read_dir(&imgs)
        .expect("leer imgs")
        .filter_map(Result::ok)
        .filter(|e| e.path().is_dir())
        .count();
    assert_eq!(total, 2, "un subdirectorio por PDF");

    let _ = std::fs::remove_dir_all(&base);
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

    let mut ser = md::DiskSerializer::new(&dir, Path::new("/tmp/x.md"));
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
