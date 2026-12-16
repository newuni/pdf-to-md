//! Las tablas del IR (REQ-EXT-10 y REQ-EXT-11).
//!
//! `engine::extract` cablea la detección de tablas de `p4l` al IR. El bug
//! clásico de este cableo es emitir el texto de una celda dos veces: dentro de
//! `Block::Table` y otra vez como `Block::Text` suelto. Las pruebas de aquí
//! abajo lo vigilan.

use anyhow::{Context, Result};
use lopdf::Document;
use pdf_to_md::engine;
use pdf_to_md::ir::{BlockKind, Document as Ir};

/// Un pliego con tablas dibujadas: `pymupdf` detecta 11 y el IR también.
/// Un PDF versionado en `samples/`: `input/` está en `.gitignore`, así que un
/// test que lea de ahí sólo funciona en el directorio de trabajo y falla en CI.
const TABLES_PDF: &str = "samples/tables-bbdd.pdf";

/// El crate vive en la raíz del repositorio, así que el directorio del manifiesto
/// ya es la raíz.
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

use std::path::PathBuf;

fn extract(name: &str) -> Result<Ir> {
    let path = root().join(name);
    let doc = Document::load_mem(&std::fs::read(&path).context("leer el PDF")?)
        .context("abrir el PDF")?;
    engine::extract(&doc).context("extract")
}

/// Una celda que sea una **frase**, no una palabra suelta.
///
/// Un sustantivo corto como `Entrevista` puede aparecer legítimamente en la
/// prosa y en una celda a la vez: en
/// `mb-Análisis base de datos (completo).pdf` pág. 20 sale 6 veces en la capa
/// de texto, una en la lista con viñetas y el resto en las celdas. Exigir un
/// espacio deja fuera esa coincidencia y sólo compara frases.
fn phrases(ir: &Ir, page: usize) -> Vec<String> {
    let mut out = vec![];
    for b in ir.pages[page].blocks.iter() {
        if let Some(t) = &b.table {
            for row in &t.rows {
                for c in row {
                    let text = c.text.trim().to_string();
                    if text.chars().count() >= 12 && text.contains(' ') {
                        out.push(text);
                    }
                }
            }
        }
    }
    out
}

#[test]
fn a_table_is_detected_and_carries_its_cells() {
    let ir = extract(TABLES_PDF).expect("extract");
    let tables: Vec<_> = ir
        .pages
        .iter()
        .flat_map(|p| p.blocks.iter())
        .filter(|b| b.kind == BlockKind::Table)
        .collect();

    assert!(
        !tables.is_empty(),
        "sin bloques Table: la detección no está cableada"
    );
    assert!(
        tables
            .iter()
            .all(|b| b.table.as_ref().map(|t| !t.rows.is_empty()) == Some(true)),
        "alguna tabla no trae filas"
    );
    assert!(
        tables.iter().any(|b| b
            .table
            .as_ref()
            .map(|t| t
                .rows
                .iter()
                .any(|r| r.iter().any(|c| !c.text.trim().is_empty())))
            .unwrap_or(false)),
        "ninguna celda trae texto"
    );
}

/// La invariante que evita perder tokens: el texto de una celda vive sólo en
/// el bloque `Table`, nunca repetido como `Block::Text`.
#[test]
fn cell_text_is_not_duplicated_outside_its_table() {
    let ir = extract(TABLES_PDF).expect("extract");

    for (pi, page) in ir.pages.iter().enumerate() {
        let cells = phrases(&ir, pi);
        let prose: Vec<String> = page
            .blocks
            .iter()
            .filter(|b| b.kind == BlockKind::Text)
            .filter_map(|b| b.text.as_deref().map(str::to_string))
            .collect();

        for cell in &cells {
            for text in &prose {
                assert!(
                    !text.contains(cell),
                    "celda {cell:?} repetida como texto suelto en la página {pi}"
                );
            }
        }
    }
}

/// El orden de lectura (REQ-EXT-12): tablas y párrafos intercalados por `y`.
#[test]
fn blocks_are_interleaved_by_reading_order() {
    let ir = extract(TABLES_PDF).expect("extract");

    for page in &ir.pages {
        let mut last = f32::NEG_INFINITY;
        for b in &page.blocks {
            assert!(
                b.bbox.y0 >= last - 0.5,
                "bloques fuera de orden vertical: {:.1} tras {:.1}",
                b.bbox.y0,
                last
            );
            last = b.bbox.y0;
        }
        let zs: Vec<i32> = page.blocks.iter().map(|b| b.z).collect();
        let mut sorted = zs.clone();
        sorted.sort();
        assert_eq!(zs, sorted, "el z no coincide con el orden de lectura");
    }
}

/// El renderizador GFM consume `Block::Table` directamente desde el IR.
#[test]
fn the_markdown_stage_renders_a_table_from_the_ir() {
    let ir = extract(TABLES_PDF).expect("extract");
    let table = ir
        .pages
        .iter()
        .flat_map(|p| p.blocks.iter())
        .find(|b| b.kind == BlockKind::Table)
        .and_then(|b| b.table.as_ref())
        .expect("una tabla");

    let md = pdf_to_md::md::table_markdown(table);

    assert!(md.starts_with('|'), "la cabecera no es una fila GFM: {md}");
    assert!(md.contains("---"), "falta el separador GFM");
    assert!(md.ends_with("\n\n"), "la salida no termina en dos saltos");
    assert!(
        table
            .rows
            .iter()
            .any(|r| r.iter().any(|c| !c.text.trim().is_empty())),
        "la tabla no traía texto"
    );
}
