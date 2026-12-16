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
use crate::p4l::markdown::ir_table_markdown;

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
                        out += &ir_table_markdown(t);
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
        // La misma separación que emite `p4l::rag`, para que la comparación
        // de paridad sea apples-to-apples.
        out += &format!("--- end of page={i} ---\n");
    }
    // REQ-MD-10: colapsa los espacios múltiples y los saltos repetidos.
    out
        .replace(" \n", "\n")
        .replace("  ", " ")
        .replace("\n\n\n", "\n\n")
}

/// El texto de un bloque: una línea por salto blando (REQ-MD-8), con el
/// estilo y el enlace de cada trozo.
fn text_block(b: &ir::Block) -> String {
    let mut out = String::new();
    let mut prev_line: Option<u32> = None;
    let mut prev_hdr: Option<u8> = None;

    for span in &b.spans {
        if prev_line.is_some() && prev_line != Some(span.line) {
            out.push('\n');
        }
        prev_line = Some(span.line);

        let level = span.header.unwrap_or(0);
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
            out += &inline(span);
            out.push('\n');
            continue;
        }
        prev_hdr = None;
        out += &inline(span);
    }

    if !out.ends_with('\n') {
        out.push('\n');
    }
    out.push('\n');
    out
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
    let mut out = format!("![figura p{}-{}](#img-{})\n", page + 1, img.id + 1, img.id + 1);
    if let Some(ocr) = &img.ocr {
        out += &format!("[OCR_IMAGE page={} index={}]\n", page + 1, img.id + 1);
        out += ocr.text.trim_end();
        out += "\n[/OCR_IMAGE]\n";
    }
    out.push('\n');
    out
}