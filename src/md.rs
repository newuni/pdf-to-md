//! El Markdown de un IR (spec [005](../../../wiki/specs/005-markdown.md)).
//!
//! Es el camino que `convert` recorrerá tras la convergencia: consume
//! `ir::Document` tal cual lo emite `engine::extract`, sin volver a leer la
//! página. Hoy vive junto a `p4l::rag` para poder medir la paridad entre
//! ambos antes de cambiar el backend por defecto.

use crate::ir::{self, BlockKind, Document};
use crate::p4l::font::{
    TEXT_FONT_BOLD, TEXT_FONT_ITALIC, TEXT_FONT_MONOSPACED, TEXT_FONT_SUPERSCRIPT,
};

/// Renderiza el IR. El orden de los bloques es el del IR (REQ-MD-11).
pub fn render(doc: &Document) -> String {
    let mut out = String::new();
    for (i, page) in doc.pages.iter().enumerate() {
        for b in page.blocks.iter() {
            match b.kind {
                BlockKind::Text => {
                    // REQ-MD-9: una cabecera o un pie repetido no se emite.
                    if b.repeated {
                        continue;
                    }
                    out += &text_block(b);
                }
                BlockKind::Table => {
                    if let Some(t) = &b.table {
                        out += &table_markdown(t);
                        out.push('\n');
                    }
                }
                BlockKind::Image => {
                    if let Some(img) = &b.image {
                        out += &image_block(i, img);
                    }
                }
                BlockKind::Drawing => {}
            }
        }
        // REQ-MD-1 y REQ-MD-2: un comentario HTML por página, numerando desde
        // 1, incluso cuando la página no tenga bloques.
        out += &format!("<!-- page={} -->\n", i + 1);
    }
    // REQ-MD-10: colapsa los espacios múltiples y los saltos repetidos.
    out.replace(" \n", "\n")
        .replace("  ", " ")
        .replace("\n\n\n", "\n\n")
}

/// El texto de un bloque: una línea por salto blando (REQ-MD-8), con el
/// estilo y el enlace de cada trozo.
fn text_block(b: &ir::Block) -> String {
    let mut out = String::new();
    let mut prev_hdr: Option<u8> = None;

    // Los trozos de una misma línea forman una unidad: el nivel de encabezado
    // se emite una sola vez, con el más prominente (el menor), como hace
    // `max_header_id` en la ruta `rag`. Un título con estilos mixtos no se
    // parte así en varios encabezados.
    for line in group_lines(&b.spans) {
        let level = line.iter().filter_map(|s| s.header).min().unwrap_or(0);
        if prev_hdr.is_some() && prev_hdr != Some(level) {
            out.push('\n');
        }
        if level > 0 {
            // Una cabecera que sigue a otra del mismo nivel se une en una
            // sola línea, como hace la ruta `rag`.
            if prev_hdr == Some(level) {
                while out.ends_with('\n') {
                    out.pop();
                }
                out.push(' ');
            } else {
                for _ in 0..level {
                    out.push('#');
                }
                out.push(' ');
            }
            prev_hdr = Some(level);
        } else {
            prev_hdr = None;
        }
        for s in line {
            out += &inline(s);
        }
        out.push('\n');
    }

    if !out.ends_with('\n') {
        out.push('\n');
    }
    out.push('\n');
    out
}

/// Agrupa los trozos por línea, conservando el orden de aparición.
fn group_lines(spans: &[ir::Span]) -> Vec<Vec<&ir::Span>> {
    let mut out: Vec<Vec<&ir::Span>> = vec![];
    let mut prev: Option<u32> = None;
    for s in spans {
        if prev == Some(s.line) {
            if let Some(last) = out.last_mut() {
                last.push(s);
                continue;
            }
        }
        out.push(vec![s]);
        prev = Some(s.line);
    }
    out
}

/// El Markdown GitHub de una tabla del IR.
///
/// Consume `ir::Block::Table` tal cual lo emite `engine::extract`, sin volver
/// a leer la página: el texto de las celdas ya viene extraído. Reproduce las
/// reglas de `Table::to_markdown` — nombre vacío `Col{n}`, saltos de línea
/// como `<br>`, la primera fila omitida cuando la cabecera es interna y la
/// salida terminada en `\n\n`.
pub fn table_markdown(table: &crate::ir::Table) -> String {
    let cols = table.rows.iter().map(|r| r.len()).max().unwrap_or(0);
    if cols == 0 {
        return String::new();
    }
    let header = table.header.unwrap_or(0).min(table.rows.len());

    let mut out = String::from("|");
    for (i, cell) in table.rows[header].iter().enumerate() {
        out += &cell_name(cell, i);
        out += "|";
    }
    out += "\n|";
    out += &vec!["---"; cols].join("|");
    out += "|\n";

    for row in &table.rows[header + 1..] {
        let mut line = String::from("|");
        for (i, cell) in row.iter().enumerate() {
            line += &cell.text.replace('\n', "<br>");
            line += "|";
            let _ = i;
        }
        line += "\n";
        out += &line;
    }
    out + "\n"
}

/// El nombre de una celda de cabecera: vacío se convierte en `Col{n}`.
fn cell_name(cell: &crate::ir::Cell, i: usize) -> String {
    let name = if cell.text.trim().is_empty() {
        format!("Col{}", i + 1)
    } else {
        cell.text.clone()
    };
    name.replace('\n', "<br>")
}

/// Un trozo con su estilo y su enlace.
fn inline(s: &ir::Span) -> String {
    let mut prefix = String::new();
    let mut suffix: Vec<&str> = vec![];

    if s.flags & TEXT_FONT_SUPERSCRIPT != 0 {
        prefix.push_str("<sup>");
        suffix.push("</sup>");
    }
    if s.flags & TEXT_FONT_BOLD != 0 {
        prefix.push_str("**");
        suffix.push("**");
    }
    if s.flags & TEXT_FONT_ITALIC != 0 {
        prefix.push('_');
        suffix.push("_");
    }
    if s.flags & TEXT_FONT_MONOSPACED != 0 {
        prefix.push('`');
        suffix.push("`");
    }
    suffix.reverse();
    let suffix: String = suffix.concat();

    let body = match &s.href {
        Some(uri) => format!("[{}]({})", s.text.trim(), escape_uri(uri)),
        None => s.text.trim().to_string(),
    };
    let body = bullet(&body);
    format!("{prefix}{body}{suffix} ")
}

/// Una viñeta se emite como `- `, como hace la ruta `rag`.
fn bullet(text: &str) -> String {
    let trimmed = text.trim();
    if matches!(trimmed, "•" | "·" | "*" | "-" | "‹") {
        return "- ".to_string();
    }
    let Some((first, rest)) = text.chars().next().map(|f| (f, &text[f.len_utf8()..])) else {
        return text.to_string();
    };
    if !matches!(first, '•' | '·' | '*' | '-' | '‹') {
        return text.to_string();
    }
    if rest.starts_with(' ') {
        return format!("- {}", rest.trim_start());
    }
    text.to_string()
}

/// Escapa los caracteres que romperían el Markdown generado.
fn escape_uri(uri: &str) -> String {
    let mut out = uri.to_string();
    for (c, escaped) in [("(", "%0x28"), (")", "%0x29"), ("\n", "%0xa")] {
        out = out.replace(c, escaped);
    }
    out
}

/// El bloque de una imagen (REQ-MD-3 y REQ-MD-4).
fn image_block(page: usize, img: &ir::Image) -> String {
    let mut out = format!(
        "![figura p{}-{}](#img-{})\n",
        page + 1,
        img.id + 1,
        img.id + 1
    );
    if let Some(ocr) = &img.ocr {
        out += &format!("[OCR_IMAGE page={} index={}]\n", page + 1, img.id + 1);
        out += ocr.text.trim_end();
        out += "\n[/OCR_IMAGE]\n";
    }
    out.push('\n');
    out
}
#[cfg(test)]
mod tests {
    use super::*;

    fn span(text: &str, header: Option<u8>, line: u32) -> ir::Span {
        ir::Span {
            text: text.to_string(),
            bbox: ir::Rect::default(),
            font: String::new(),
            flags: 0,
            char_flags: 0,
            size: 12.0,
            header,
            line,
            href: None,
        }
    }

    fn block(spans: Vec<ir::Span>) -> ir::Block {
        ir::Block {
            kind: ir::BlockKind::Text,
            bbox: ir::Rect::default(),
            text: None,
            spans,
            repeated: false,
            image: None,
            table: None,
            z: 0,
        }
    }

    /// Renderiza un único bloque, con la normalización de `render` aplicada.
    fn rendered(b: ir::Block) -> String {
        let doc = ir::Document {
            pages: vec![ir::Page {
                index: 0,
                size: ir::Rect::default(),
                rotation: ir::Rotation::Degrees0,
                blocks: vec![b],
            }],
            meta: ir::Meta::default(),
        };
        render(&doc)
    }

    /// Un título mezclado emite un único `#` al inicio de la línea.
    #[test]
    fn a_mixed_style_header_gets_one_prefix() {
        let md = rendered(block(vec![
            span("Pliego", Some(1), 0),
            span(" de", Some(2), 0),
            span(" pruebas", Some(1), 0),
        ]));
        assert_eq!(md.matches('#').count(), 1, "un `#` por línea: {md}");
        assert!(md.starts_with("# Pliego de pruebas"), "{md}");
    }

    /// Dos líneas de encabezado del mismo nivel se unen en una sola.
    #[test]
    fn a_wrapped_header_joins_the_next_line() {
        let md = rendered(block(vec![
            span("Titulo", Some(1), 0),
            span(" seguido", Some(1), 1),
        ]));
        assert!(
            md.starts_with("# Titulo seguido\n\n"),
            "una sola línea de texto: {md}"
        );
    }

    /// El nivel más prominente gana, no el primero ni el último.
    #[test]
    fn the_most_prominent_level_wins() {
        let md = rendered(block(vec![
            span("cuerpo", None, 0),
            span("titulo", Some(3), 0),
            span("mayor", Some(1), 0),
        ]));
        assert!(md.starts_with("# cuerpo"), "nivel 1: {md}");
    }

    /// Un bloque marcado como repetido no se emite (REQ-MD-9).
    #[test]
    fn a_repeated_block_is_skipped() {
        let plain = rendered(block(vec![span("pie", None, 0)]));
        let mut repeated = block(vec![span("pie", None, 0)]);
        repeated.repeated = true;

        assert!(plain.contains("pie"), "sin marcar se emite: {plain}");
        let md = rendered(repeated);
        assert!(!md.contains("pie"), "marcado como repetido se emite: {md}");
    }
    #[cfg(test)]
    mod ir_table_tests {
        use super::table_markdown;
        use crate::ir::{Cell, Table};

        fn cell(text: &str) -> Cell {
            Cell {
                text: text.into(),
                bbox: crate::ir::Rect::default(),
                colspan: 1,
                rowspan: 1,
            }
        }

        #[test]
        fn an_empty_header_cell_is_named_by_its_position() {
            let table = Table {
                rows: vec![vec![cell("Nombre"), cell("")], vec![cell("a"), cell("b")]],
                header: Some(0),
            };
            assert_eq!(
                table_markdown(&table),
                "|Nombre|Col2|\n|---|---|\n|a|b|\n\n"
            );
        }

        #[test]
        fn an_internal_header_row_is_skipped() {
            let table = Table {
                rows: vec![
                    vec![cell("Cabecera"), cell("Otra")],
                    vec![cell("uno"), cell("dos")],
                ],
                header: Some(0),
            };
            // La primera fila es la cabecera: sólo sale la segunda.
            assert_eq!(
                table_markdown(&table),
                "|Cabecera|Otra|\n|---|---|\n|uno|dos|\n\n"
            );
        }

        #[test]
        fn a_line_break_inside_a_cell_becomes_a_br() {
            let table = Table {
                rows: vec![vec![cell("a"), cell("b")], vec![cell("x\ny"), cell("z")]],
                header: Some(0),
            };
            assert!(table_markdown(&table).contains("|x<br>y|z|"));
        }

        #[test]
        fn a_table_without_columns_renders_as_nothing() {
            let table = Table {
                rows: vec![],
                header: Some(0),
            };
            assert_eq!(table_markdown(&table), "");
        }
    }
}
