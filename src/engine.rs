//! Capa de extracción (ADR-0001: motor puro-Rust sobre `lopdf`).
//!
//! El motor es `lopdf` (parseo) + el intérprete propio de content streams
//! (`p4l::page::run_page`). Sin C, sin dylibs, sin binarios externos.

use std::path::Path;

use anyhow::{Context, Result};
use lopdf::{Dictionary, Document, ObjectId};

/// Carga el PDF. El motor es `lopdf` + el intérprete propio.
pub fn bind(path: &Path) -> Result<Document> {
    let bytes = std::fs::read(path).context("no se pudo leer el PDF")?;
    let doc = Document::load_mem(&bytes).context("no se pudo abrir el PDF")?;
    // Un PDF cifrado sin contraseña se abre y devuelve cero páginas: sin esta
    // comprobación `batch` informaba `converted=1` con un `.md` de 0 bytes.
    //
    // En pliegos y documentos firmados es habitual el cifrado de sólo propietario
    // con contraseña de usuario vacía, y esos sí deben abrirse. Por eso la rama
    // intermedia reintenta con "" antes de darse por vencido.
    if doc.trailer.get(b"Encrypt").is_ok() && doc.encryption_state.is_none() {
        let decrypted =
            Document::load_mem_with_options(&bytes, lopdf::LoadOptions::with_password(""))
                .context("el PDF está cifrado y no se pudo descifrar sin contraseña")?;
        // Un /Encrypt que no se descifra deja cero páginas; ése es el caso que
        // hay que reportar, no el de sólo propietario.
        if decrypted.get_pages().is_empty() {
            anyhow::bail!("el PDF está cifrado y no se pudo descifrar sin contraseña");
        }
        return Ok(decrypted);
    }
    Ok(doc)
}

/// El diccionario de página de un object id.
fn page_dict(doc: &Document, id: ObjectId) -> Result<Dictionary> {
    let obj = doc.get_object(id).context("objeto de página")?;
    Ok(obj.as_dict().context("diccionario de página")?.clone())
}

/// Texto de una página, en orden de aparición.
pub fn page_text(doc: &Document, index: usize) -> Result<String> {
    let ids: Vec<ObjectId> = doc.get_pages().values().copied().collect();
    let id = *ids.get(index).context("página inexistente")?;
    let page = page_dict(doc, id)?;
    let mut collector = crate::p4l::drawings::Collector::new(crate::p4l::page::page_rect(&page).y1);
    let (stext, _) = crate::p4l::page::run_page(doc, &page, &mut collector)?;

    let mut out = String::new();
    for block in crate::p4l::span::build(&stext) {
        for line in &block.lines {
            for span in &line.spans {
                out.push_str(&span.text);
            }
            out.push('\n');
        }
    }
    Ok(out)
}

/// ¿Cae el punto medio de un bbox dentro de alguna tabla? Es la misma regla
/// de contención que usa `p4l::table::char_in_bbox`, y la que garantiza la
/// invariante de no-duplicación: un carácter pertenece o a una celda o al
/// texto suelto, nunca a los dos.
fn in_table(mid: (f64, f64), tables: &[crate::p4l::rect::Rect]) -> bool {
    tables
        .iter()
        .any(|t| mid.0 >= t.0 && mid.0 < t.2 && mid.1 >= t.1 && mid.1 < t.3)
}

/// Las tablas de una página, con la misma selección que `p4l::rag`: al menos
/// dos filas y dos columnas (REQ-EXT-11 descarta las de una columna y las que
/// no traen texto, y `cells_to_tables` ya las quita).
fn page_tables(
    page_rect: crate::p4l::rect::Rect,
    pno: usize,
    drawings: &[crate::p4l::drawings::Drawing],
    chars: &[crate::p4l::table::CharInfo],
    text: &[crate::p4l::text::Char],
) -> Vec<crate::p4l::table::Table> {
    use crate::p4l::finder::{find_tables, Settings};
    use crate::p4l::table::{Table, TableHeader};

    let cells = find_tables(
        page_rect,
        page_rect,
        pno,
        drawings,
        chars,
        text,
        &Settings::default(),
    );
    let mut out = vec![];
    for cells in &cells {
        let table = Table::new(
            cells,
            TableHeader {
                bbox: crate::p4l::rect::join(cells).unwrap_or(page_rect),
                cells: cells.iter().copied().map(Some).collect(),
                names: vec![],
                external: false,
            },
        );
        if table.rows.len() < 2 || table.col_count() < 2 {
            continue;
        }
        out.push(table);
    }
    // Las coordenadas vienen del flujo de contenido y pueden ser NaN. `total_cmp`
    // da un orden estricto y total, sin `Option` y sin romper la transitividad.
    out.sort_by(|a, b| {
        a.bbox()
            .0
            .total_cmp(&b.bbox().0)
            .then(a.bbox().1.total_cmp(&b.bbox().1))
    });
    out
}

/// Convierte una tabla detectada por `p4l` al tipo del IR (spec 002).
fn ir_table(
    table: &crate::p4l::table::Table,
    blocks: &[crate::p4l::span::Block],
) -> crate::ir::Table {
    use crate::ir::*;

    let rows = table
        .rows
        .iter()
        .map(|row| {
            row.cells
                .iter()
                .map(|cell| {
                    let (rect, text) = match cell {
                        Some(c) => (*c, crate::p4l::table::extract_cells(blocks, *c, true, true)),
                        // Un hueco o un span: celda vacía en la misma posición.
                        None => (row.bbox, String::new()),
                    };
                    Cell {
                        text,
                        bbox: Rect {
                            x0: rect.0 as f32,
                            y0: rect.1 as f32,
                            x1: rect.2 as f32,
                            y1: rect.3 as f32,
                        },
                        colspan: 1,
                        rowspan: 1,
                    }
                })
                .collect()
        })
        .collect();

    Table {
        rows,
        // La cabecera es la primera fila cuando es interna del tabla.
        header: (!table.header.external).then_some(0),
    }
}

/// Las opciones con las que se construye el IR.
#[derive(Clone)]
pub struct ExtractOptions {
    /// Mínimo de caracteres alfanuméricos para adjuntar un bloque OCR a una
    /// imagen.
    pub ocr_min_chars: usize,
    /// Si la OCR de imágenes se ejecuta. Desactivarla debe cortocircuitar
    /// antes de instanciar el motor, no descartar el resultado después.
    pub enable_ocr: bool,
}

impl Default for ExtractOptions {
    fn default() -> Self {
        Self {
            ocr_min_chars: 80,
            enable_ocr: true,
        }
    }
}

/// Un span del IR con estilo y enlace. El nivel de encabezado se asigna al
/// final, cuando el histograma de tamaños está completo.
fn styled_span(
    span: &crate::p4l::span::Span,
    text: &str,
    links: &[crate::p4l::links::Link],
) -> crate::ir::Span {
    crate::ir::Span {
        text: text.to_string(),
        bbox: crate::ir::Rect {
            x0: span.bbox.0 as f32,
            y0: span.bbox.1 as f32,
            x1: span.bbox.2 as f32,
            y1: span.bbox.3 as f32,
        },
        font: span.font.clone(),
        flags: span.flags,
        char_flags: span.char_flags,
        size: span.size,
        header: None,
        line: 0,
        href: crate::p4l::links::uri_at(links, span.bbox),
    }
}

/// El nivel de encabezado de un prefijo `#`*n*, o `None` en texto de cuerpo.
fn header_level(prefix: &str) -> Option<u8> {
    let n = prefix.chars().filter(|c| *c == '#').count();
    (n > 0).then_some(n as u8)
}

/// REQ-MD-9: un bloque de texto que aparece más de una vez en el documento es
/// una cabecera o un pie, no contenido.
fn mark_repeated(pages: &mut [crate::ir::Page]) {
    use std::collections::HashMap;

    let mut counts: HashMap<String, usize> = HashMap::new();
    for page in pages.iter() {
        for block in page.blocks.iter() {
            if block.kind == crate::ir::BlockKind::Text {
                if let Some(t) = &block.text {
                    *counts
                        .entry(crate::cleanup::normalize_for_match(t))
                        .or_default() += 1;
                }
            }
        }
    }
    for page in pages.iter_mut() {
        for block in page.blocks.iter_mut() {
            if block.kind == crate::ir::BlockKind::Text {
                if let Some(t) = &block.text {
                    let sig = crate::cleanup::normalize_for_match(t);
                    block.repeated = counts.get(&sig).copied().unwrap_or(0) > 1;
                }
            }
        }
    }
}

/// Construye el IR completo de un PDF (spec 002) con las opciones por defecto.
pub fn extract(doc: &Document) -> Result<crate::ir::Document> {
    extract_with_options(doc, &ExtractOptions::default())
}

/// Construye el IR completo de un PDF (spec 002).
pub fn extract_with_options(doc: &Document, opts: &ExtractOptions) -> Result<crate::ir::Document> {
    use crate::ir::*;

    let ids: Vec<ObjectId> = doc.get_pages().values().copied().collect();
    let mut out_pages = vec![];
    // El motor se instancia la primera vez que hace falta, no al abrir el
    // documento: un PDF de texto puro no debe pagar los modelos incrustados.
    // Una vez creado, se reutiliza para todas las páginas.
    let mut ocr_engine: Option<ocrs::OcrEngine> = None;
    let mut ocr_loaded = false;
    let mut seen_ocr = std::collections::HashSet::new();
    // Un mismo XObject se dibuja en varias páginas; avisar una vez por objeto
    // evita que un logotipo repetido en 200 páginas tape el resto del stderr.
    let mut warned_images = std::collections::HashSet::new();
    // El histograma de tamaños de fuente se acumula de todas las páginas y
    // los niveles de encabezado se asignan al final, como hace la ruta `rag`.
    let mut sizes = crate::p4l::headers::FontSizes::new();

    for (i, id) in ids.iter().enumerate() {
        let page = page_dict(doc, *id)?;
        let height = crate::extract::page_height(&page);
        let box_ = crate::p4l::page::page_rect(&page);
        let mut collector = crate::p4l::drawings::Collector::new(box_.y1);
        let (stext, drawings) = crate::p4l::page::run_page(doc, &page, &mut collector)?;
        let area = crate::extract::page_area(&page);
        let links = crate::p4l::links::page_links(doc, &page, height);

        let blocks = crate::p4l::span::build(&stext);
        let chars = crate::p4l::words::make_chars(&blocks, 0.0);
        let text: Vec<crate::p4l::text::Char> = stext
            .blocks
            .iter()
            .flat_map(|b| b.lines.iter())
            .flat_map(|l| l.chars.iter())
            .cloned()
            .collect();
        let tables = page_tables(
            (box_.x0, box_.y0, box_.x1, box_.y1),
            i,
            &drawings,
            &chars,
            &text,
        );
        let table_rects: Vec<crate::p4l::rect::Rect> = tables.iter().map(|t| t.bbox()).collect();

        let mut text_out = String::new();
        let mut spans_out: Vec<crate::ir::Span> = vec![];
        let mut bbox = Rect::default();
        let mut line_no = 0;
        for block in &blocks {
            for line in &block.lines {
                let mut line_text = String::new();
                for span in &line.spans {
                    let kept: Vec<char> = span
                        .chars
                        .iter()
                        .filter(|c| {
                            !in_table(
                                ((c.bbox.0 + c.bbox.2) / 2.0, (c.bbox.1 + c.bbox.3) / 2.0),
                                &table_rects,
                            )
                        })
                        .map(|c| c.c)
                        .collect();
                    line_text.extend(kept.iter().copied());
                    for c in &span.chars {
                        if in_table(
                            ((c.bbox.0 + c.bbox.2) / 2.0, (c.bbox.1 + c.bbox.3) / 2.0),
                            &table_rects,
                        ) {
                            continue;
                        }
                        bbox.x0 = bbox.x0.min(c.bbox.0 as f32);
                        bbox.y0 = bbox.y0.min(c.bbox.1 as f32);
                        bbox.x1 = bbox.x1.max(c.bbox.2 as f32);
                        bbox.y1 = bbox.y1.max(c.bbox.3 as f32);
                    }
                    let text: String = kept.iter().collect();
                    if !text.trim().is_empty() {
                        spans_out.push(styled_span(span, &text, &links));
                        // La línea anterior acaba de hacer `push`.
                        spans_out.last_mut().expect("acabamos de hacer push").line = line_no;
                    }
                }
                for (size, n) in crate::p4l::headers::count_spans(&line.spans) {
                    *sizes.entry(size).or_default() += n;
                }
                if !line_text.trim().is_empty() {
                    text_out += &line_text;
                    text_out.push('\n');
                    line_no += 1;
                }
            }
        }

        let mut blocks_ir = vec![];
        if !text_out.trim().is_empty() {
            blocks_ir.push(Block {
                kind: BlockKind::Text,
                bbox,
                text: Some(text_out),
                spans: spans_out,
                repeated: false,
                image: None,
                table: None,
                z: 0,
            });
        }
        for t in &tables {
            let r = t.bbox();
            blocks_ir.push(Block {
                kind: BlockKind::Table,
                bbox: Rect {
                    x0: r.0 as f32,
                    y0: r.1 as f32,
                    x1: r.2 as f32,
                    y1: r.3 as f32,
                },
                text: None,
                spans: vec![],
                repeated: false,
                image: None,
                table: Some(ir_table(t, &blocks)),
                z: 0,
            });
        }

        for (n, p) in crate::extract::image_placements(doc, &page, height)?
            .iter()
            .enumerate()
        {
            let raw = match crate::extract::raw_image(doc, p.xref) {
                Ok(raw) => raw,
                // Un filtro sin soporte (JBIG2Decode, JPXDecode) o un stream roto
                // no debe desaparecer en silencio: se avisa en stderr.
                Err(e) => {
                    if warned_images.insert(p.xref) {
                        eprintln!(
                            "aviso: imagen sin decodificar en la página {} (objeto {} 0): {e}",
                            i + 1,
                            p.xref.0
                        );
                    }
                    continue;
                }
            };
            let Some(rgb) = raw.to_rgb() else { continue };
            // La misma política de descarte que la ruta `rag`: tamaño mínimo y
            // deduplicación global por firma (REQ-EXT-9).
            // La ruta `rag` sólo OCRiza las imágenes que ocupan un área
            // mínima de la página; el IR emite el bloque igual y deja `ocr`
            // vacío (REQ-MD-5).
            let ocr = if opts.enable_ocr && crate::extract::keep_placement(p, area) {
                if !ocr_loaded {
                    ocr_engine = Some(crate::ocrs::engine().context("motor OCR")?);
                    ocr_loaded = true;
                }
                match ocr_engine.as_mut() {
                    Some(e) => {
                        crate::extract::recognize_image(e, &raw, opts.ocr_min_chars, &mut seen_ocr)
                            .context("OCR de imagen en el IR")?
                    }
                    None => None,
                }
            } else {
                None
            };
            blocks_ir.push(Block {
                kind: BlockKind::Image,
                bbox: Rect {
                    x0: p.x0 as f32,
                    y0: p.y0 as f32,
                    x1: p.x1 as f32,
                    y1: p.y1 as f32,
                },
                text: None,
                spans: vec![],
                repeated: false,
                image: Some(Image {
                    id: n as u32,
                    bbox: Rect {
                        x0: p.x0 as f32,
                        y0: p.y0 as f32,
                        x1: p.x1 as f32,
                        y1: p.y1 as f32,
                    },
                    raster: Raster {
                        width: raw.width as u32,
                        height: raw.height as u32,
                        channel: Channel::Rgb,
                        data: rgb,
                    },
                    // REQ-MD-5: una imagen sin OCR aplicable también genera
                    // bloque; sólo cambia el texto.
                    ocr: ocr.as_ref().map(|o| crate::ir::OcrResult {
                        text: o.text.clone(),
                        words: o.words.clone(),
                        confidence: 1.0,
                        engine: "ocrs".to_string(),
                        model: "embedded".to_string(),
                    }),
                    duplicate: ocr.as_ref().map(|o| o.duplicate).unwrap_or(false),
                }),
                table: None,
                z: 0,
            });
        }

        // Orden de lectura (REQ-EXT-12): por `doctop` y, a igualdad, por `x0`.
        // El `z` se asigna al final, sobre el orden ya establecido, para que
        // `Document::blocks` no vuelva a agrupar por clase de bloque.
        blocks_ir.sort_by(|a, b| {
            (a.bbox.y0, a.bbox.x0)
                .partial_cmp(&(b.bbox.y0, b.bbox.x0))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for (n, b) in blocks_ir.iter_mut().enumerate() {
            b.z = n as i32;
        }

        out_pages.push(Page {
            index: i,
            size: Rect {
                x0: box_.x0 as f32,
                y0: box_.y0 as f32,
                x1: box_.x1 as f32,
                y1: box_.y1 as f32,
            },
            rotation: Rotation::Degrees0,
            blocks: blocks_ir,
        });
    }

    // Los niveles de encabezado necesitan el histograma completo del
    // documento, así que se asignan ya con todas las páginas leídas.
    let hdr = crate::p4l::headers::IdentifyHeaders::from_fontsizes(&sizes, 12.0, 6);
    for page in &mut out_pages {
        for block in &mut page.blocks {
            for span in &mut block.spans {
                span.header = header_level(hdr.get_header_id(span.size));
            }
        }
    }
    mark_repeated(&mut out_pages);

    Ok(crate::ir::Document {
        pages: out_pages,
        meta: crate::ir::Meta {
            title: String::new(),
            author: String::new(),
            pages: ids.len(),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Smoke test del motor: necesita `PDF_TO_MD_SMOKE_PDF` apuntando a un
    /// PDF con capa de texto.
    #[test]
    fn engine_extracts_text_from_a_page() {
        let Ok(pdf) = std::env::var("PDF_TO_MD_SMOKE_PDF") else {
            eprintln!("smoke test omitido: falta PDF_TO_MD_SMOKE_PDF");
            return;
        };
        let doc = bind(Path::new(&pdf)).expect("bind");
        let text = page_text(&doc, 0).expect("texto");

        assert!(!text.trim().is_empty(), "la página 0 sale vacía");
    }

    /// El IR debe poblar páginas y bloques de texto.
    #[test]
    fn extract_populates_the_document() {
        let Ok(pdf) = std::env::var("PDF_TO_MD_SMOKE_PDF") else {
            eprintln!("smoke test omitido: falta PDF_TO_MD_SMOKE_PDF");
            return;
        };
        let doc = bind(Path::new(&pdf)).expect("bind");
        let ir = extract(&doc).expect("extract");

        assert!(!ir.pages.is_empty(), "sin páginas");
        assert!(!ir.blocks(0).is_empty(), "la página 0 no tiene bloques");
    }

    /// Con un PDF que contenga figuras, el IR debe poblar imágenes.
    #[test]
    fn extract_populates_images() {
        let Ok(pdf) = std::env::var("PDF_TO_MD_SMOKE_IMG") else {
            eprintln!("smoke test omitido: falta PDF_TO_MD_SMOKE_IMG");
            return;
        };
        let doc = bind(Path::new(&pdf)).expect("bind");
        let ir = extract(&doc).expect("extract");

        assert!(!ir.images().is_empty(), "sin imágenes en el documento");
    }
}
