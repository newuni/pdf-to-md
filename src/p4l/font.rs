//! Font resources: code to Unicode, advances and metrics.
//!
//! Only what the pymupdf4llm "rag" path needs: the text each character code
//! stands for, its advance width, and the ascender/descender used to build
//! character bboxes. Font *programs* are never parsed; metrics come from the
//! FontDescriptor and, when it lacks them, from the FontBBox.

use lopdf::{Dictionary, Document, Object, ObjectId};

/// Style bits as pymupdf reports them in a span's `flags`.
///
/// `JM_char_font_flags` in pymupdf's `helper-stext.i` sums these, so they are
/// small bit values rather than MuPDF's own `fz_font` style bits.
pub const TEXT_FONT_SUPERSCRIPT: u32 = 1;
pub const TEXT_FONT_ITALIC: u32 = 2;
pub const TEXT_FONT_SERIFED: u32 = 4;
pub const TEXT_FONT_MONOSPACED: u32 = 8;
pub const TEXT_FONT_BOLD: u32 = 16;

/// MuPDF's `fz_stext_char` flag bits, as pymupdf exposes them in `char_flags`.
pub const FZ_STEXT_STRIKEOUT: u32 = 1;
pub const FZ_STEXT_UNDERLINE: u32 = 2;
pub const FZ_STEXT_SYNTHETIC: u32 = 4;
pub const FZ_STEXT_BOLD: u32 = 8;
pub const FZ_STEXT_FILLED: u32 = 16;
pub const FZ_STEXT_STROKED: u32 = 32;
pub const FZ_STEXT_SYNTHETIC_LARGE: u32 = 512;
pub const FZ_STEXT_HIGHLIGHT: u32 = 1024;

/// One resolved font resource.
pub struct Font<'d> {
    /// The name pymupdf reports in a span's `font` field.
    pub name: String,
    /// Ascender and descender in em fractions.
    pub ascender: f32,
    pub descender: f32,
    /// The font-level bits of a span's `flags`: serifed is always set, bold,
    /// italic and monospaced follow the name heuristics below.
    pub span_flags: u32,
    /// Whether `char_flags` carries `FZ_STEXT_BOLD` for this font's characters.
    pub char_bold: bool,
    /// Bytes per character code: 1 for simple fonts, 2 for Identity Type0.
    pub code_bytes: usize,
    /// Type3 fonts are named by their xref and are never invisible.
    pub type3: bool,
    /// Writing mode: 0 horizontal, 1 vertical (`/WMode` of a Type0 font).
    pub wmode: i32,
    /// Advance widths as `(first, last, width)` ranges, in em fractions.
    widths: Vec<(u32, u32, f64)>,
    /// Width used for codes outside every range.
    default_width: f64,
    encoding: lopdf::Encoding<'d>,
}

impl<'d> Font<'d> {
    /// Resolve the font resource `obj` under `doc`. `xref` is where `obj`
    /// lives, used for the Type3 name form.
    pub fn load(doc: &'d Document, obj: &'d Object, xref: ObjectId) -> Option<Font<'d>> {
        let dict = obj.as_dict().ok()?;
        let subtype = dict.get(b"Subtype").ok()?.as_name().ok()?;
        let type3 = subtype == b"Type3";

        // Type0 fonts delegate to a descendant CID font.
        let mut effective = dict.clone();
        if subtype == b"Type0" {
            let descendants = dict.get(b"DescendantFonts").ok()?.as_array().ok()?;
            let head = descendants.first()?;
            effective = match head {
                Object::Reference(id) => doc.get_object(*id).ok()?.as_dict().ok()?,
                Object::Dictionary(_) => head.as_dict().ok()?,
                _ => return None,
            }
            .clone();
        }

        let name = if type3 {
            format!("Type3 ({} 0 R)", xref.0)
        } else {
            String::from_utf8_lossy(dict.get(b"BaseFont").ok()?.as_name().ok()?).to_string()
        };
        let (ascender, descender) = metrics(doc, &effective, type3);
        let (span_flags, char_bold) = span_flags(&name);
        let encoding = font_encoding(doc, dict)?;
        let bytes_per_code = code_bytes(subtype == b"Type0");
        let (widths, default_width) = advance_widths(doc, &effective, type3);
        let wmode = scalar(&effective, b"WMode").unwrap_or(0.0) as i32;

        Some(Font {
            name,
            ascender,
            descender,
            span_flags,
            char_bold,
            code_bytes: bytes_per_code,
            type3,
            wmode,
            widths,
            default_width,
            encoding,
        })
    }

    /// The text one character code stands for.
    pub fn text(&self, code: &[u8]) -> Option<String> {
        self.encoding.bytes_to_string(code).ok()
    }

    /// Every character code of a string, with the text it stands for.
    ///
    /// `pdf_decode_cmap` in MuPDF splits a string into codes of the font's
    /// codespace width; a code the encoding leaves out maps to nothing, which
    /// mirrors `pdf_lookup_cmap` returning -1 and the glyph being skipped.
    pub fn codes(&self, bytes: &[u8]) -> Vec<(u32, String)> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            let end = (i + self.code_bytes).min(bytes.len());
            let chunk = &bytes[i..end];
            let code = chunk.iter().fold(0u32, |acc, b| (acc << 8) | *b as u32);
            let text = self
                .encoding
                .bytes_to_string(chunk)
                .ok()
                .unwrap_or_default();
            out.push((code, text));
            i = end;
        }
        out
    }

    /// Advance width for one character code, in em fractions.
    pub fn advance(&self, code: u32) -> f64 {
        for (first, last, w) in &self.widths {
            if code >= *first && code <= *last {
                return *w;
            }
        }
        self.default_width
    }
}

/// The font's encoding, patching in `/Type /Font` when the dictionary omits it.
///
/// `lopdf`'s resolver insists on that entry, and plenty of generators leave it
/// out. The patched dictionary is leaked so its borrow outlives this call.
fn font_encoding<'d>(doc: &'d Document, dict: &'d Dictionary) -> Option<lopdf::Encoding<'d>> {
    const LIMIT: usize = 4 << 20;
    if dict.get(b"Type").ok().and_then(|o| o.as_name().ok()) == Some(b"Font") {
        return dict.get_font_encoding_with_limit(doc, LIMIT).ok();
    }
    let mut patched = dict.clone();
    patched.set(b"Type", Object::Name(b"Font".to_vec()));
    let patched: &'static Dictionary = Box::leak(Box::new(patched));
    patched.get_font_encoding_with_limit(doc, LIMIT).ok()
}

/// Bytes per character code: the font's codespace width.
///
/// `pdf_load_font` in `source/fitz/font.c` builds a composite font's CMap with
/// `pdf_new_identity_cmap(ctx, 0, 2)` and a simple font's with
/// `pdf_new_identity_cmap(ctx, 0, 1)`. The subtype decides it, not the encoding
/// `lopdf` reports: a simple font with a `/ToUnicode` CMap also comes back as a
/// `UnicodeMapEncoding`, and reading it two bytes at a time split every code.
fn code_bytes(composite: bool) -> usize {
    if composite {
        2
    } else {
        1
    }
}

/// Ascender and descender in em fractions.
///
/// `fz_load_fallback_font` in `source/fitz/font.c` takes them from the font
/// program's `hhea` table divided by `head.unitsPerEM`; a Type3 font instead
/// uses its FontBBox transformed by the FontMatrix. The FontDescriptor values
/// are the last resort, standing in for the face metrics we cannot read.
fn metrics(doc: &Document, dict: &Dictionary, type3: bool) -> (f32, f32) {
    let descriptor = font_descriptor(doc, dict);
    if type3 {
        if let Some(b) = numbers(doc, dict, b"FontBBox").filter(|b| b.len() == 4) {
            let m = numbers(doc, dict, b"FontMatrix")
                .map(|m| [m[0], m[1], m[2], m[3], m[4], m[5]])
                .unwrap_or([1.0; 6]);
            // `fz_transform_rect` normalises, and plenty of producers write a
            // FontBBox whose y0 is above its y1.
            let y0 = m[2] * b[0] + m[3] * b[1] + m[5];
            let y1 = m[2] * b[2] + m[3] * b[3] + m[5];
            let (lo, hi) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
            return (hi as f32, lo as f32);
        }
        return (1.0, -0.2);
    }
    // `pdf_new_font_desc` starts from 800/-200, the TrueType face metrics
    // replace them, and the descriptor's own values win over both.
    let mut ascent = 0.8;
    let mut descent = -0.2;
    if let Some(m) = hhea_metrics(doc, descriptor) {
        ascent = m.0;
        descent = m.1;
    }
    if let Some(d) = descriptor.as_ref().and_then(|d| d.as_dict().ok()) {
        if let Some(a) = scalar(d, b"Ascent") {
            ascent = (a / 1000.0) as f32;
        }
        if let Some(desc) = scalar(d, b"Descent") {
            descent = (desc / 1000.0) as f32;
        }
    }
    // A producer that writes a positive descent means "below the baseline".
    if descent > 0.0 {
        descent = -descent;
    }
    // `FZ_MAX_TRUSTWORTHY_ASCENT`/`_DESCENT`: an implausible pair is replaced
    // by MuPDF's own defaults rather than used to squash every character box.
    if ascent <= 0.0 || ascent > 8.0 || descent < -3.0 {
        return (0.8, -0.2);
    }
    (ascent, descent)
}

/// The font's `/FontDescriptor`, resolved when present.
fn font_descriptor<'d>(doc: &'d Document, dict: &Dictionary) -> Option<&'d Object> {
    let id = dict.get(b"FontDescriptor").ok()?.as_reference().ok()?;
    doc.get_object(id).ok()
}

/// Ascender and descender from an embedded font program's `hhea`/`head` tables.
///
/// Only the two integers that decide the vertical extent of a character box are
/// read; glyph outlines are never parsed.
fn hhea_metrics(doc: &Document, descriptor: Option<&Object>) -> Option<(f32, f32)> {
    let d = descriptor?.as_dict().ok()?;
    let id = ["FontFile2", "FontFile3", "FontFile"]
        .iter()
        .filter_map(|k| d.get(k.as_bytes()).ok()?.as_reference().ok())
        .next()?;
    let stream = doc.get_object(id).ok()?.as_stream().ok()?;
    let raw = stream
        .decompressed_content_with_limit(16 * 1024 * 1024)
        .ok()?;
    let table = sfnt_table(&raw, b"hhea")?;
    let ascender = i16::from_be_bytes([table[4], table[5]]);
    let descender = i16::from_be_bytes([table[6], table[7]]);
    let head = sfnt_table(&raw, b"head")?;
    let units_per_em = u16::from_be_bytes([head[18], head[19]]);
    if units_per_em == 0 {
        return None;
    }
    Some((
        ascender as f32 / units_per_em as f32,
        -((descender.unsigned_abs()) as f32 / units_per_em as f32),
    ))
}

/// One table directory entry of an sfnt font, by tag.
fn sfnt_table<'a>(raw: &'a [u8], tag: &[u8; 4]) -> Option<&'a [u8]> {
    if raw.len() < 12 {
        return None;
    }
    let count = u16::from_be_bytes([raw[4], raw[5]]) as usize;
    let entries = raw.get(12..12 + count * 16)?;
    for entry in entries.chunks_exact(16) {
        if &entry[0..4] == tag {
            let offset = u32::from_be_bytes([entry[8], entry[9], entry[10], entry[11]]) as usize;
            if offset + 20 > raw.len() {
                return None;
            }
            return Some(&raw[offset..offset + 20]);
        }
    }
    None
}

/// Advance widths as `(first, last, width)` ranges plus the default width.
///
/// `pdf_load_simple_font` stores the raw `/Widths` values and `pdf_lookup_hmtx`
/// scales them by 0.001, while `pdf_load_type3_font` pre-scales each width by
/// the FontMatrix `a` (`w = t3matrix.a * w * 1000`, then `* 0.001`). A Type0
/// font reads its ranges from `/W` with `/DW` as the default.
fn advance_widths(doc: &Document, dict: &Dictionary, type3: bool) -> (Vec<(u32, u32, f64)>, f64) {
    // A Type0 font delegates to a CIDFont descendant, which is where MuPDF
    // reads `/DW` and `/W` from (`load_cid_font`).
    let cid = matches!(
        dict.get(b"Subtype").ok().and_then(|o| o.as_name().ok()),
        Some(b"CIDFontType0") | Some(b"CIDFontType2")
    );
    if cid {
        let default = scalar_ref(doc, dict, b"DW").unwrap_or(1000.0) * 0.001;
        let items = resolved(doc, dict, b"W")
            .map(numbers_list)
            .unwrap_or_default();
        let mut out = Vec::new();
        let mut i = 0;
        while i < items.len() {
            let Some(c0) = items[i].num() else {
                break;
            };
            let Some(next) = items.get(i + 1) else {
                break;
            };
            match next {
                // `c0 [w0 .. wn]`: one range per listed code.
                Item::List(ws) => {
                    for (k, w) in ws.iter().enumerate() {
                        out.push((c0 as u32 + k as u32, c0 as u32 + k as u32, w * 0.001));
                    }
                    i += 2;
                }
                // `c0 c1 w`: the same width for the whole range.
                Item::Num(c1) => match items.get(i + 2).and_then(|o| o.num()) {
                    Some(w) => {
                        out.push((c0 as u32, *c1 as u32, w * 0.001));
                        i += 3;
                    }
                    None => break,
                },
                Item::None => break,
            }
        }
        return (out, default);
    }

    let scale = if type3 {
        numbers(doc, dict, b"FontMatrix")
            .map(|m| m[0])
            .unwrap_or(1.0)
    } else {
        0.001
    };
    let first_char = scalar(dict, b"FirstChar").map(|n| n as u32).unwrap_or(0);
    let widths = numbers(doc, dict, b"Widths").unwrap_or_default();
    let default = font_descriptor(doc, dict)
        .and_then(|d| d.as_dict().ok())
        .and_then(|d| scalar(d, b"MissingWidth"))
        .unwrap_or(1000.0)
        * scale;
    let out = widths
        .iter()
        .enumerate()
        .map(|(i, w)| (first_char + i as u32, first_char + i as u32, w * scale))
        .collect();
    (out, default)
}

/// One entry of a `/W` array: a number, a list of numbers, or anything else.
#[derive(Clone)]
enum Item {
    Num(f64),
    List(Vec<f64>),
    None,
}

impl Item {
    fn num(&self) -> Option<f64> {
        match self {
            Item::Num(n) => Some(*n),
            _ => None,
        }
    }
}

/// A `/W` array read as numbers and nested number lists.
fn numbers_list(o: &Object) -> Vec<Item> {
    o.as_array()
        .map(|a| a.iter().map(number_or_list).collect())
        .unwrap_or_default()
}

fn number_or_list(o: &Object) -> Item {
    match number(o) {
        Some(n) => Item::Num(n),
        None => match array_of_numbers(o) {
            Some(ws) => Item::List(ws),
            None => Item::None,
        },
    }
}

/// One dictionary entry, following its reference when it is one.
fn resolved<'d>(doc: &'d Document, dict: &'d Dictionary, key: &[u8]) -> Option<&'d Object> {
    match dict.get(key).ok()? {
        Object::Reference(id) => doc.get_object(*id).ok(),
        other => Some(other),
    }
}

/// One dictionary entry read as a number.
fn scalar(dict: &Dictionary, key: &[u8]) -> Option<f64> {
    number(dict.get(key).ok()?)
}

/// One dictionary entry read as a number, reference followed.
fn scalar_ref(doc: &Document, dict: &Dictionary, key: &[u8]) -> Option<f64> {
    number(resolved(doc, dict, key)?)
}

/// One dictionary entry read as a list of numbers, reference followed.
fn numbers(doc: &Document, dict: &Dictionary, key: &[u8]) -> Option<Vec<f64>> {
    array_of_numbers(resolved(doc, dict, key)?)
}

/// One PDF number, as MuPDF reads it: a 32-bit float.
fn number(o: &Object) -> Option<f64> {
    match o {
        Object::Integer(n) => Some(f64::from(*n as f32)),
        Object::Real(n) => Some(f64::from(*n as f32)),
        _ => None,
    }
}

fn array_of_numbers(o: &Object) -> Option<Vec<f64>> {
    o.as_array().ok()?.iter().map(number).collect()
}

/// The font-level style bits, following `fz_load_fallback_font` in
/// `source/fitz/font.c`: `is_serif` defaults to 1 and FreeType's fixed-width
/// flag decides monospacing, while bold and italic come from case-sensitive
/// `strstr` checks on the font name.
fn span_flags(name: &str) -> (u32, bool) {
    let bold = name.contains("Semibold") || name.contains("Bold");
    let italic = name.contains("Italic") || name.contains("Oblique");
    let mono = {
        let lower = name.to_lowercase();
        lower.contains("mono") || lower.contains("courier") || lower.contains("typewriter")
    };
    let mut flags = TEXT_FONT_SERIFED;
    if italic {
        flags |= TEXT_FONT_ITALIC;
    }
    if mono {
        flags |= TEXT_FONT_MONOSPACED;
    }
    if bold {
        flags |= TEXT_FONT_BOLD;
    }
    (flags, bold)
}
#[cfg(test)]
mod tests {
    use super::*;
    use lopdf::Object;

    /// A Type3 font whose producer wrote an inverted FontBBox and a negative
    /// FontMatrix scale, the way `Back - Revisión de mensajes.pdf` does.
    fn type3_font() -> (Document, Dictionary) {
        let doc = Document::with_version("1.7");
        let mut dict = Dictionary::new();
        dict.set(
            b"FontBBox",
            Object::Array(vec![
                Object::Real(68.0),
                Object::Real(495.0),
                Object::Real(1949.0),
                Object::Real(-1951.0),
            ]),
        );
        dict.set(
            b"FontMatrix",
            Object::Array(vec![
                Object::Real(0.00048828127),
                Object::Real(0.0),
                Object::Real(0.0),
                Object::Real(-0.00048828127),
                Object::Real(0.0),
                Object::Real(0.0),
            ]),
        );
        (doc, dict)
    }

    #[test]
    fn an_inverted_type3_bbox_still_yields_an_upright_metric() {
        let (doc, dict) = type3_font();
        let (ascender, descender) = metrics(&doc, &dict, true);
        assert!((ascender - 0.9526).abs() < 1e-3, "ascender {ascender}");
        assert!((descender - -0.2417).abs() < 1e-3, "descender {descender}");
    }

    /// Build a font dictionary pointing at a `/FontDescriptor` with two numbers.
    fn descriptor_font(ascent: i64, descent: i64) -> (Document, Dictionary) {
        let mut doc = Document::with_version("1.7");
        let mut descriptor = Dictionary::new();
        descriptor.set(b"Ascent", Object::Integer(ascent));
        descriptor.set(b"Descent", Object::Integer(descent));
        let id = doc.add_object(descriptor);
        let mut dict = Dictionary::new();
        dict.set(b"FontDescriptor", Object::Reference(id));
        (doc, dict)
    }

    /// `RISE_2021_BLUEPAPER_EN_ES_FR_DE_IT.pdf` writes `/Ascent 0` on every one
    /// of its Tungsten subsets. `pdf_load_font_descriptor` rejects an ascent
    /// that is not positive and falls back to MuPDF's own 0.8/-0.2, which is
    /// what makes the character box a full em tall instead of a sliver.
    #[test]
    fn a_non_positive_ascent_falls_back_to_the_default_metric() {
        let (doc, dict) = descriptor_font(0, -112);
        let (ascender, descender) = metrics(&doc, &dict, false);
        assert!((ascender - 0.8).abs() < 1e-6, "ascender {ascender}");
        assert!((descender - -0.2).abs() < 1e-6, "descender {descender}");
    }

    /// A plausible descriptor still wins over the face metrics.
    #[test]
    fn a_trustworthy_descriptor_is_kept() {
        let (doc, dict) = descriptor_font(900, -150);
        let (ascender, descender) = metrics(&doc, &dict, false);
        assert!((ascender - 0.9).abs() < 1e-6, "ascender {ascender}");
        assert!((descender - -0.15).abs() < 1e-6, "descender {descender}");
    }
}

#[cfg(test)]
mod cid_tests {
    use super::*;
    use lopdf::Object;

    /// A Type0 font whose descendant carries the `/W` array.
    ///
    /// `arando-circulos-confianza.pdf` and most of `mb-0emails.pdf` draw their
    /// text that way. MuPDF reads `/W` and `/DW` off the *descendant*, so the
    /// port has to look there too: reading them off the Type0 wrapper found
    /// no range at all and advanced every glyph by the default width.
    fn cid_font() -> (Document, Dictionary) {
        let mut doc = Document::with_version("1.7");
        let mut descendant = Dictionary::new();
        descendant.set(b"Subtype", Object::Name(b"CIDFontType2".to_vec()));
        descendant.set(b"DW", Object::Real(1000.0));
        descendant.set(
            b"W",
            Object::Array(vec![
                Object::Real(6.0),
                Object::Array(vec![Object::Real(886.0)]),
                Object::Real(9.0),
                Object::Real(20.0),
                Object::Real(270.0),
            ]),
        );
        let id = doc.add_object(descendant);
        let mut dict = Dictionary::new();
        dict.set(b"Subtype", Object::Name(b"Type0".to_vec()));
        dict.set(
            b"DescendantFonts",
            Object::Array(vec![Object::Reference(id)]),
        );
        let id = doc.add_object(dict);
        let owned = doc
            .get_object(id)
            .expect("font object")
            .as_dict()
            .expect("font dict")
            .clone();
        (doc, owned)
    }

    /// A Type0 font whose `/DescendantFonts` holds an inline dictionary.
    ///
    /// `DocumentoPruebasEtxeticV4.pdf` writes all three of its CID fonts that
    /// way. Requiring a reference made `Font::load` give up, so no character at
    /// all reached the stext device and every page came out empty.
    fn inline_cid_font() -> (Document, Object) {
        let mut descendant = Dictionary::new();
        descendant.set(b"Subtype", Object::Name(b"CIDFontType2".to_vec()));
        descendant.set(b"BaseFont", Object::Name(b"CIDFont+F1".to_vec()));
        descendant.set(b"DW", Object::Real(1000.0));
        let mut dict = Dictionary::new();
        dict.set(b"Subtype", Object::Name(b"Type0".to_vec()));
        dict.set(b"BaseFont", Object::Name(b"CIDFont+F1".to_vec()));
        dict.set(
            b"DescendantFonts",
            Object::Array(vec![Object::Dictionary(descendant)]),
        );
        let mut doc = Document::with_version("1.7");
        let id = doc.add_object(dict);
        let obj = doc.get_object(id).expect("font object").clone();
        (doc, obj)
    }

    #[test]
    fn a_type0_font_with_an_inline_descendant_still_loads() {
        let (doc, obj) = inline_cid_font();
        let font = Font::load(&doc, &obj, (1, 0));
        assert!(font.is_some(), "the inline descendant must resolve");
        let font = font.expect("font");
        assert_eq!(font.name, "CIDFont+F1");
        assert_eq!(font.code_bytes, 2);
    }

    #[test]
    fn a_cid_font_reads_its_widths_from_the_descendant() {
        let (doc, dict) = cid_font();
        let descendant = dict.get(b"DescendantFonts").unwrap().as_array().unwrap();
        let id = match descendant.first().unwrap() {
            Object::Reference(id) => *id,
            _ => panic!("reference"),
        };
        let cid = doc.get_object(id).unwrap().as_dict().unwrap();
        let (widths, default) = advance_widths(&doc, cid, false);
        assert_eq!(default, 1.0);
        // `6 [886]` gives code 6 its width; `9 20 270` gives codes 9..20 one.
        assert_eq!(widths, vec![(6, 6, 0.886), (9, 20, 0.27)]);
    }
}

#[cfg(test)]
mod indirect_w_tests {
    use super::*;
    use lopdf::Object;

    /// A CID font whose `/W` array lives in another object.
    ///
    /// `arando-circulos-confianza.pdf` writes `/W 35 0 R`, so reading the entry
    /// without following the reference found no range and advanced every glyph
    /// by the default width.
    #[test]
    fn an_indirect_widths_array_is_followed() {
        let mut doc = Document::with_version("1.7");
        let widths = doc.add_object(Object::Array(vec![
            Object::Real(6.0),
            Object::Real(20.0),
            Object::Real(270.0),
        ]));
        let mut descendant = Dictionary::new();
        descendant.set(b"Subtype", Object::Name(b"CIDFontType2".to_vec()));
        descendant.set(b"W", Object::Reference(widths));
        descendant.set(b"DW", Object::Real(1000.0));
        let id = doc.add_object(descendant);

        let cid = doc.get_object(id).unwrap().as_dict().unwrap();
        let (widths, default) = advance_widths(&doc, cid, false);
        assert_eq!(default, 1.0);
        assert_eq!(widths, vec![(6, 20, 0.27)]);
    }
}

#[cfg(test)]
mod simple_encoding_tests {
    use super::*;
    use lopdf::Object;

    /// A simple font reads one byte per code, whatever its `/Encoding` name is.
    ///
    /// `RISE_2021_BLUEPAPER_EN_ES_FR_DE_IT.pdf` draws `(TECHNICAL MANUAL)` with
    /// an encoding name `lopdf` does not know, and pairing two bytes per code
    /// turned the whole line into eight unrelated characters.
    #[test]
    fn an_unknown_encoding_name_still_reads_one_byte_codes() {
        let mut doc = Document::with_version("1.7");
        let mut dict = Dictionary::new();
        dict.set(b"Type", Object::Name(b"Font".to_vec()));
        dict.set(b"Subtype", Object::Name(b"Type1".to_vec()));
        dict.set(b"BaseFont", Object::Name(b"Tungsten".to_vec()));
        dict.set(b"Encoding", Object::Name(b"CustomEncoding".to_vec()));
        let id = doc.add_object(dict);

        let obj = doc.get_object(id).expect("font object");
        let font = Font::load(&doc, obj, id).expect("font");
        assert!(matches!(font.encoding, lopdf::Encoding::SimpleEncoding(_)));
        assert_eq!(font.code_bytes, 1);
        assert_eq!(
            font.codes(b"TECH").len(),
            4,
            "one code per byte, not one per pair"
        );
    }

    /// A simple font whose only Unicode source is a `/ToUnicode` CMap still
    /// reads one byte per code.
    ///
    /// `platmusica-prestec.pdf` draws its page number with an Aptos subset that
    /// has no `/Encoding`; `lopdf` reports the ToUnicode CMap as a
    /// `UnicodeMapEncoding`, and pairing two bytes per code made the advance of
    /// every code fall back to the default width.
    #[test]
    fn a_tounicode_cmap_on_a_simple_font_reads_one_byte_codes() {
        use lopdf::Stream;

        let mut doc = Document::with_version("1.7");
        let cmap = "/CIDInit /ProcSet findresource begin\n\
                    12 dict begin\nbegincmap\n\
                    /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
                    1 begincodespacerange\n<00><FF>\nendcodespacerange\n\
                    1 beginbfrange\n<22><22><0031>\nendbfrange\n\
                    endcmap\nCMapName currentdict /CMap defineresource pop\n\
                    end\nend\n";
        let mut cmap_dict = Dictionary::new();
        cmap_dict.set(b"Length", Object::Integer(cmap.len() as i64));
        let cmap_id = doc.add_object(Object::Stream(Stream::new(
            cmap_dict,
            cmap.as_bytes().to_vec(),
        )));

        let mut dict = Dictionary::new();
        dict.set(b"Type", Object::Name(b"Font".to_vec()));
        dict.set(b"Subtype", Object::Name(b"TrueType".to_vec()));
        dict.set(b"BaseFont", Object::Name(b"AAAAAC+Aptos".to_vec()));
        dict.set(b"ToUnicode", Object::Reference(cmap_id));
        let id = doc.add_object(dict);

        let obj = doc.get_object(id).expect("font object");
        let font = Font::load(&doc, obj, id).expect("font");
        assert_eq!(font.code_bytes, 1);
        assert_eq!(font.codes(&[0x22, 0x22]).len(), 2);
    }

    /// Un `/Widths` que es una referencia debe leerse.
    ///
    /// Las fuentes de arXiv guardan el array en un objeto aparte
    /// (`/Widths 345 0 R`). `numbers` no seguía la referencia, así que la tabla
    /// quedaba vacía y **todo** glifo avanzaba 1,0 em: en el Transformer eso
    /// daba 9,7634 pt para `i`, `l`, `d` y `a` por igual, y descalibraba los
    /// umbrales de espacio de todo el documento.
    #[test]
    fn a_widths_reference_is_followed() {
        let mut doc = Document::with_version("1.7");
        let widths = doc.add_object(Object::Array(vec![
            Object::Integer(556),
            Object::Integer(278),
        ]));

        let mut dict = Dictionary::new();
        dict.set(b"Type", Object::Name(b"Font".to_vec()));
        dict.set(b"Subtype", Object::Name(b"Type1".to_vec()));
        dict.set(b"BaseFont", Object::Name(b"AAAAAC+NimbusRom".to_vec()));
        dict.set(b"FirstChar", Object::Integer(65));
        dict.set(b"Widths", Object::Reference(widths));
        let id = doc.add_object(dict);

        let obj = doc.get_object(id).expect("font object");
        let font = Font::load(&doc, obj, id).expect("font");

        assert_eq!(
            font.advance(65),
            0.556,
            "la anchura referenciada, no 1,0 em"
        );
        assert_eq!(font.advance(66), 0.278, "la segunda anchura de la tabla");
        assert_eq!(font.advance(200), 1.0, "fuera de la tabla cae al defecto");
    }
}
