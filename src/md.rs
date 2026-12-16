//! El Markdown de un IR (spec [005](../../../wiki/specs/005-markdown.md)).
//!
//! Es el camino que `convert` recorrerá tras la convergencia: consume
//! `ir::Document` tal cual lo emite `engine::extract`, sin volver a leer la
//! página. Hoy vive junto a `p4l::rag` para poder medir la paridad entre
//! ambos antes de cambiar el backend por defecto.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::ir::{self, BlockKind, Document};
use crate::p4l::font::{
    TEXT_FONT_BOLD, TEXT_FONT_ITALIC, TEXT_FONT_MONOSPACED, TEXT_FONT_SUPERSCRIPT,
};

/// Convierte un [`ir::Image`] en el destino de un enlace Markdown.
///
/// Vive en el borde de la salida y no en `ir.rs`: el IR es un contrato puro de
/// datos sin I/O ([REQ-IR-5](../../../wiki/specs/002-ir.md)), así que quién
/// serializa los rasters y dónde los escribe es decisión del renderizador.
///
/// # Implementation
///
/// [`AnchorSerializer`] es la implementación sin I/O y la que usa `render`.
/// `DiskSerializer` escribe un PNG por imagen y devuelve su ruta relativa.
pub trait ImageSerializer {
    /// Devuelve el destino del enlace para `img` en la página `page` (0-based).
    ///
    /// Una implementación que no sepa serializar el raster devuelve el ancla
    /// `#img-{id+1}` en vez de fallar: un Markdown con un enlace muerto es
    /// preferible a un PDF que no convierte.
    fn serialize(&mut self, page: usize, img: &ir::Image) -> Result<String, String>;
}

/// Emite el ancla `#img-{id+1}` sin tocar el disco.
///
/// Es lo que `render` siempre hizo, así que los tests y los goldens de
/// `tools/harness.py` no dependen de esta implementación.
#[derive(Clone, Copy, Debug, Default)]
pub struct AnchorSerializer;

impl ImageSerializer for AnchorSerializer {
    fn serialize(&mut self, _page: usize, img: &ir::Image) -> Result<String, String> {
        Ok(format!("#img-{}", img.id + 1))
    }
}

/// La ruta `png` relativa al directorio del `.md` `base`, con `/` como
/// separador incluso en Windows.
fn relative_link(base: &Path, png: &Path) -> Result<String, String> {
    let dir = base.parent().unwrap_or(Path::new(""));
    let rest = png.strip_prefix(dir).map_err(|e| e.to_string())?;
    let mut out = String::new();
    for part in rest {
        out.push_str(&part.to_string_lossy());
        out.push('/');
    }
    // El último `/` no hace falta.
    out.pop();
    Ok(out)
}

/// Convierte un raster del IR a `DynamicImage`, o `None` si los datos no cuadran
/// con `width × height × canales`.
#[expect(
    clippy::many_single_char_names,
    reason = "`w`/`h` son ancho y alto, y `c`/`m`/`y`/`k` los canales CMYK"
)]
fn to_dynamic(raster: &ir::Raster) -> Option<image::DynamicImage> {
    let (w, h) = (raster.width as usize, raster.height as usize);
    let expect = match raster.channel {
        ir::Channel::Gray => w * h,
        ir::Channel::Rgb => w * h * 3,
        ir::Channel::Cmyk => w * h * 4,
    };
    if raster.data.len() != expect {
        return None;
    }
    let px = &raster.data[..expect];
    match raster.channel {
        ir::Channel::Gray => {
            let buf = image::GrayImage::from_raw(raster.width, raster.height, px.to_vec())?;
            Some(image::DynamicImage::ImageLuma8(buf))
        }
        ir::Channel::Rgb => {
            let buf = image::RgbImage::from_raw(raster.width, raster.height, px.to_vec())?;
            Some(image::DynamicImage::ImageRgb8(buf))
        }
        // `png` no admite CMYK, así que se pasa a RGB con la conversión directa.
        ir::Channel::Cmyk => {
            let mut rgb = Vec::with_capacity(w * h * 3);
            for chunk in px.chunks(4) {
                let (c, m, y, k) = (chunk[0], chunk[1], chunk[2], chunk[3]);
                rgb.extend_from_slice(&[
                    ((255 - k) as u16 * (255 - c) as u16 / 255) as u8,
                    ((255 - k) as u16 * (255 - m) as u16 / 255) as u8,
                    ((255 - k) as u16 * (255 - y) as u16 / 255) as u8,
                ]);
            }
            let buf = image::RgbImage::from_raw(raster.width, raster.height, rgb)?;
            Some(image::DynamicImage::ImageRgb8(buf))
        }
    }
}

impl ImageSerializer for DiskSerializer {
    fn serialize(&mut self, page: usize, img: &ir::Image) -> Result<String, String> {
        // Una imagen repetida ya tiene su PNG: se reutiliza la ruta.
        if let Some(path) = self.seen.get(&img.id) {
            return Ok(path.clone());
        }
        let Some(dynamic) = to_dynamic(&img.raster) else {
            // Sin raster usable cae al ancla, que al menos conserva el bloque.
            return Ok(format!("#img-{}", img.id + 1));
        };

        std::fs::create_dir_all(&self.dir)
            .map_err(|e| format!("crear {}: {e}", self.dir.display()))?;
        let name = format!("fig-p{}-{}.png", page + 1, img.id + 1);
        let path = self.dir.join(&name);
        dynamic
            .write_to(
                &mut std::io::BufWriter::new(
                    std::fs::File::create(&path)
                        .map_err(|e| format!("escribir {}: {e}", path.display()))?,
                ),
                image::ImageFormat::Png,
            )
            .map_err(|e| format!("codificar PNG de {name}: {e}"))?;

        // Sin base común se emite la ruta absoluta, que al menos funciona.
        let link = relative_link(&self.md, &path)
            .unwrap_or_else(|_| format!("{}/{}", self.dir.display(), name));
        self.seen.insert(img.id, link.clone());
        self.encoded += 1;
        Ok(link)
    }
}

/// Escribe un PNG por imagen y devuelve su ruta relativa al Markdown.
///
/// Las imágenes marcadas como `duplicate` ([REQ-EXT-9](003-extraction.md)) no
/// se escriben dos veces: reutilizan la ruta de la primera.
#[derive(Debug)]
pub struct DiskSerializer {
    dir: PathBuf,
    /// El `.md` que se está renderizando. El enlace se calcula relativo a su
    /// directorio, para que funcione aunque el Markdown y los PNG no cuelguen
    /// del mismo sitio.
    md: PathBuf,
    /// Imagen ya serializada, por `ir::Image::id`.
    seen: HashMap<u32, String>,
    /// PNG codificados de verdad. Sin deduplicación coincidiría con el número
    /// de bloques, así que sirve para comprobar que la dedup funciona.
    encoded: usize,
}

impl DiskSerializer {
    /// Crea el serializador sobre `dir`, sin escribir nada aún.
    ///
    /// `md` es el `.md` que se está renderizando; los enlaces se emiten
    /// relativos al directorio donde vive, no al actual.
    pub fn new(dir: impl Into<PathBuf>, md: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            md: md.into(),
            seen: HashMap::new(),
            encoded: 0,
        }
    }

    /// Cuántos PNG se han codificado. Coincide con el número de `ir::Image`
    /// distintos vistos; un bloque repetido no cuenta.
    pub fn encoded(&self) -> usize {
        self.encoded
    }
}

/// Renderiza el IR con el serializador sin I/O. El orden de los bloques es el
/// del IR (REQ-MD-11).
pub fn render(doc: &Document) -> String {
    let mut ser = AnchorSerializer;
    render_with(doc, &mut ser).unwrap_or_default()
}

/// Renderiza el IR delegando cada imagen en `serializer`.
pub fn render_with<S: ImageSerializer>(
    doc: &Document,
    serializer: &mut S,
) -> Result<String, String> {
    let mut out = String::new();
    for (i, page) in doc.pages.iter().enumerate() {
        for b in &page.blocks {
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
                        let target = serializer.serialize(i, img)?;
                        out += &image_block(i, img, &target);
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
    Ok(out
        .replace(" \n", "\n")
        .replace("  ", " ")
        .replace("\n\n\n", "\n\n"))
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
fn image_block(page: usize, img: &ir::Image, target: &str) -> String {
    let mut out = format!("![figura p{}-{}]({})\n", page + 1, img.id + 1, target);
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

    fn image_block_of(id: u32, ocr: Option<&str>) -> ir::Block {
        ir::Block {
            kind: ir::BlockKind::Image,
            bbox: ir::Rect::default(),
            text: None,
            spans: vec![],
            repeated: false,
            image: Some(ir::Image {
                id,
                bbox: ir::Rect::default(),
                raster: ir::Raster {
                    width: 2,
                    height: 2,
                    channel: ir::Channel::Rgb,
                    data: vec![0; 12],
                },
                ocr: ocr.map(|t| ir::OcrResult {
                    text: t.to_string(),
                    words: vec![],
                    confidence: 0.5,
                    engine: "ocrs".to_string(),
                    model: "test".to_string(),
                }),
                duplicate: false,
            }),
            table: None,
            z: 0,
        }
    }

    /// Un serializador que apunta cada imagen a un destino numerado y registra
    /// el orden de las llamadas.
    struct MockSerializer {
        calls: Vec<(usize, u32)>,
    }

    impl ImageSerializer for MockSerializer {
        fn serialize(&mut self, page: usize, img: &ir::Image) -> Result<String, String> {
            self.calls.push((page, img.id));
            Ok(format!("dest-{}", img.id))
        }
    }

    /// El serializador recibe página e id, y su destino llega al Markdown.
    #[test]
    fn the_serializer_receives_the_page_and_the_image_id() {
        let doc = ir::Document {
            pages: vec![ir::Page {
                index: 0,
                size: ir::Rect::default(),
                rotation: ir::Rotation::Degrees0,
                blocks: vec![image_block_of(3, Some("hola"))],
            }],
            meta: ir::Meta::default(),
        };
        let mut ser = MockSerializer { calls: vec![] };
        let md = render_with(&doc, &mut ser).expect("render");
        assert_eq!(ser.calls, vec![(0, 3)], "una llamada por imagen");
        assert!(md.contains("![figura p1-4](dest-3)"), "{md}");
        assert!(md.contains("[OCR_IMAGE page=1 index=4]"), "{md}");
    }

    /// Sin serializador a disco, `render` deja el ancla y no toca el disco.
    #[test]
    fn render_keeps_the_anchor_without_touching_the_disk() {
        let doc = ir::Document {
            pages: vec![ir::Page {
                index: 0,
                size: ir::Rect::default(),
                rotation: ir::Rotation::Degrees0,
                blocks: vec![image_block_of(0, None)],
            }],
            meta: ir::Meta::default(),
        };
        assert!(render(&doc).contains("](#img-1)"), "ancla por defecto");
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
