//! Embedded-image extraction for OCR enrichment.
//!
//! Port of `_extract_image_ocr_blocks` from `pdf_to_md/cli.py`: walk each
//! page's content stream, collect the placement rect of every image
//! XObject, keep the ones large enough to hold text, rasterise them to
//! PNG and run tesseract over each candidate.
//!
//! Pure Rust on purpose (`lopdf` + `image`): no C dependencies, so the
//! binary stays statically linkable (phase 6).

use std::collections::HashMap;
use std::collections::HashSet;
use std::path::Path;

use anyhow::{Context, Result, bail};
use lopdf::content::Operation;
use lopdf::{Dictionary, Document, Object, ObjectId};

use crate::cleanup;
use crate::inject::ImageOcrBlock;
use crate::ocr;
use crate::util;

/// Placement of one embedded image on a page, in page coordinates
/// (points, origin top-left like pymupdf's `Rect`).
#[derive(Debug, Clone, PartialEq)]
pub struct Placement {
    pub xref: ObjectId,
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl Placement {
    fn width(&self) -> f64 {
        (self.x1 - self.x0).abs()
    }

    fn height(&self) -> f64 {
        (self.y1 - self.y0).abs()
    }

    fn area(&self) -> f64 {
        self.width() * self.height()
    }
}

/// Port of the size filters applied to `page.get_image_rects` results.
pub fn keep_placement(p: &Placement, page_area: f64) -> bool {
    if p.width() < 120.0 || p.height() < 80.0 {
        return false;
    }
    p.area() / page_area >= 0.02
}

/// Port of `_normalize_for_match(text)[:1200]` signature bookkeeping.
pub fn is_duplicate(sig: &str, seen: &HashSet<String>) -> bool {
    seen.contains(sig)
}

/// One PDF number, as MuPDF's `pdf_to_real` reads it: a 32-bit float.
fn as_f64(o: &Object) -> Option<f64> {
    match o {
        Object::Real(v) => Some(f64::from(*v as f32)),
        Object::Integer(v) => Some(f64::from(*v as f32)),
        _ => None,
    }
}

/// PDF matrix `[a b c d e f]`: `x' = a*x + c*y + e`, `y' = b*x + d*y + f`.
/// Operators receive their arguments as a flat operand list, so this reads
/// the six leading numbers of `operands` rather than a nested array.
fn as_matrix(operands: &[Object]) -> Option<[f64; 6]> {
    let mut vals = operands.iter().map(as_f64);
    let mut m = [0.0; 6];
    for slot in m.iter_mut() {
        *slot = vals.next().flatten()?;
    }
    Some(m)
}

/// `M1 * M2` with the row-vector convention (`M2` applies first).
#[doc(hidden)]
pub fn multiply_pub(m1: [f64; 6], m2: [f64; 6]) -> [f64; 6] {
    multiply(m1, m2)
}

/// Expose the operand scanner for debugging.
#[doc(hidden)]
pub fn as_matrix_pub(operands: &[Object]) -> Option<[f64; 6]> {
    as_matrix(operands)
}

fn multiply(m1: [f64; 6], m2: [f64; 6]) -> [f64; 6] {
    let [a1, b1, c1, d1, e1, f1] = m1;
    let [a2, b2, c2, d2, e2, f2] = m2;
    [
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    ]
}

/// Resolve a possibly indirect object reference.
fn resolve<'d>(doc: &'d Document, o: &'d Object) -> Option<&'d Object> {
    match o {
        Object::Reference(id) => doc.get_object(*id).ok(),
        other => Some(other),
    }
}

fn dict_of<'d>(doc: &'d Document, o: &'d Object) -> Option<&'d Dictionary> {
    resolve(doc, o)?.as_dict().ok()
}

/// `/Resources <key>` entries of a dictionary: `(name, object id)`.
fn resource_names(
    doc: &Document,
    dict: &Dictionary,
    key: &[u8],
) -> Vec<(String, ObjectId)> {
    let Some(res) = dict.get(b"Resources").ok().and_then(|r| dict_of(doc, r)) else {
        return Vec::new();
    };
    let Some(entries) = res.get(key).ok().and_then(|r| dict_of(doc, r)) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (name, val) in entries.iter() {
        let id = match val {
            Object::Reference(id) => *id,
            _ => continue,
        };
        out.push((String::from_utf8_lossy(name).to_string(), id));
    }
    out
}

/// Page `/Resources /XObject` entries: `(name, object id)`.
pub fn xobject_names(doc: &Document, page: &Dictionary) -> Vec<(String, ObjectId)> {
    resource_names(doc, page, b"XObject")
}

/// Page `/Resources /Font` entries: `(name, object id)`.
pub fn font_names(doc: &Document, page: &Dictionary) -> Vec<(String, ObjectId)> {
    resource_names(doc, page, b"Font")
}

/// Page `/Resources /ColorSpace` entries: `(name, object id)`.
pub fn colorspace_names(doc: &Document, page: &Dictionary) -> Vec<(String, ObjectId)> {
    resource_names(doc, page, b"ColorSpace")
}

/// Page `/Resources /ExtGState` entries: `(name, object id)`.
pub fn extgstate_names(doc: &Document, page: &Dictionary) -> Vec<(String, ObjectId)> {
    resource_names(doc, page, b"ExtGState")
}

/// Decode the page content stream into operations.
pub fn page_operations(doc: &Document, page: &Dictionary) -> Result<Vec<Operation>> {
    let contents = page.get(b"Contents").context("page /Contents")?;
    let mut ops = Vec::new();
    match contents {
        Object::Array(items) => {
            for item in items {
                let Object::Reference(id) = item else {
                    continue;
                };
                push_stream_ops(doc, *id, &mut ops)?;
            }
        }
        Object::Reference(id) => push_stream_ops(doc, *id, &mut ops)?,
        _ => {}
    }
    Ok(ops)
}

/// Decode one stream object into operations.
pub fn push_stream_ops(
    doc: &Document,
    id: ObjectId,
    ops: &mut Vec<Operation>,
) -> Result<()> {
    let obj = doc.get_object(id).context("content stream object")?;
    let stream = obj.as_stream().context("content stream")?;
    let raw = stream
        .decompressed_content_with_limit(64 * 1024 * 1024)
        .context("decompressing content stream")?;
    ops.extend(tokenize_content(&raw));
    Ok(())
}

/// One parsed content-stream token.
#[derive(Debug, Clone, PartialEq)]
enum Token {
    Number(f64),
    Name(String),
    /// A string operand, already unescaped and hex-decoded.
    String(Vec<u8>),
    /// `[`, `]`, `<<`, `>>`, `{`, `}`: structural delimiters.
    Delim(&'static [u8]),
    Operator(String),
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\n' | b'\r' | 0x0c | 0)
}

fn is_delim(b: u8) -> bool {
    is_ws(b) || matches!(b, b'{' | b'}' | b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'%' | b'/')
}

/// Classify a raw token: numbers first, then names, strings, delimiters and
/// finally operators. `lopdf`'s own parser misreads Tagged PDF streams (it
/// collapses them into a single `x` operator), hence this hand-rolled scan.
fn classify(raw: &[u8]) -> Token {
    if raw.starts_with(b"/") {
        return Token::Name(String::from_utf8_lossy(&raw[1..]).to_string());
    }
        if matches!(raw, b"[" | b"]" | b"<<" | b">>" | b"{" | b"}" | b"<" | b">") {
            let first = &raw[..1];
            let static_slice: &'static [u8] = match first {
                b"[" => b"[",
                b"]" => b"]",
                b"<<" => b"<<",
                b">>" => b">>",
                b"{" => b"{",
                b"}" => b"}",
                b"<" => b"<",
                b">" => b">",
                _ => b"",
            };
            return Token::Delim(static_slice);
        }
    if let Some(rest) = raw.strip_prefix(b"(") {
        return Token::String(unescape_literal(rest));
    }
    if let Some(rest) = raw.strip_prefix(b"<") {
        return Token::String(decode_hex(rest));
    }
    let numeric = raw.iter().any(|b| b.is_ascii_digit())
        && raw
            .iter()
            .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'+' | b'-'));
    if numeric {
        if let Ok(text) = std::str::from_utf8(raw) {
            // MuPDF reads every PDF number as a 32-bit float.
            if let Ok(n) = text.parse::<f32>() {
                return Token::Number(f64::from(n));
            }
        }
    }
    Token::Operator(String::from_utf8_lossy(raw).to_string())
}

/// A literal string's bytes with PDF escapes resolved.
///
/// The scanner hands over the token including its closing paren, so a
/// trailing `)` is dropped here.
fn unescape_literal(raw: &[u8]) -> Vec<u8> {
    let raw = if raw.last() == Some(&b')') {
        &raw[..raw.len() - 1]
    } else {
        raw
    };
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        let b = raw[i];
        if b != b'\\' {
            out.push(b);
            i += 1;
            continue;
        }
        i += 1;
        if i >= raw.len() {
            break;
        }
        let esc = raw[i];
        let ch = match esc {
            b'n' => Some(b'\n'),
            b'r' => Some(b'\r'),
            b't' => Some(b'\t'),
            b'b' => Some(0x08),
            b'f' => Some(0x0c),
            b'(' => Some(b'('),
            b')' => Some(b')'),
            b'\\' => Some(b'\\'),
            b'<' | b'>' => Some(esc),
            // A line continuation removes both the backslash and the newline.
            b'\n' => {
                i += 1;
                continue;
            }
            _ if esc.is_ascii_digit() => {
                let mut value = 0u32;
                let mut n = 0;
                while n < 3 && i + n < raw.len() && raw[i + n].is_ascii_digit() && value < 256 {
                    value = value * 8 + (raw[i + n] - b'0') as u32;
                    n += 1;
                }
                i += n - 1;
                Some(value as u8)
            }
            _ => None,
        };
        if let Some(c) = ch {
            out.push(c);
        }
        i += 1;
    }
    out
}

/// A hex string's bytes: pairs of hex digits, an odd tail padded with a zero.
fn decode_hex(raw: &[u8]) -> Vec<u8> {
    let digits: Vec<u8> = raw
        .iter()
        .filter(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f' | b'A'..=b'F'))
        .copied()
        .collect();
    let mut out = Vec::with_capacity(digits.len().div_ceil(2));
    for pair in digits.chunks(2) {
        let hi = nibble(pair[0]);
        let lo = pair.get(1).map(|b| nibble(*b)).unwrap_or(0);
        out.push((hi << 4) | lo);
    }
    out
}

fn nibble(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        _ => b - b'A' + 10,
    }
}

/// Tokenize a PDF content stream into the operators this port needs.
pub fn tokenize_content(raw: &[u8]) -> Vec<Operation> {
    let mut tokens: Vec<Token> = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        let b = raw[i];
        if is_ws(b) {
            if !cur.is_empty() {
                tokens.push(classify(&cur));
                cur.clear();
            }
            i += 1;
            continue;
        }
        if b == b'/' {
            if !cur.is_empty() {
                tokens.push(classify(&cur));
                cur.clear();
            }
            let mut j = i + 1;
            while j < raw.len() && !is_delim(raw[j]) {
                j += 1;
            }
            tokens.push(classify(&raw[i..j]));
            i = j;
            continue;
        }
        if b == b'(' {
            if !cur.is_empty() {
                tokens.push(classify(&cur));
                cur.clear();
            }
            let mut j = i + 1;
            let mut depth = 1;
            while j < raw.len() && depth > 0 {
                match raw[j] {
                    // An escape pairs with the byte it follows, escaped parens
                    // included, so `\(` does not close the string.
                    b'\\' => j += 1,
                    b'(' => depth += 1,
                    b')' => depth -= 1,
                    _ => {}
                }
                j += 1;
            }
            tokens.push(classify(&raw[i..j]));
            i = j;
            continue;
        }
        if b == b'<' && raw.get(i + 1) == Some(&b'<') {
            // `<<` opens a dictionary; the token after it is not a hex string.
            if !cur.is_empty() {
                tokens.push(classify(&cur));
                cur.clear();
            }
            tokens.push(Token::Delim(b"<<"));
            i += 2;
            continue;
        }
        if b == b'>' && raw.get(i + 1) == Some(&b'>') {
            if !cur.is_empty() {
                tokens.push(classify(&cur));
                cur.clear();
            }
            tokens.push(Token::Delim(b">>"));
            i += 2;
            continue;
        }
        if b == b'<' && raw.get(i + 1) != Some(&b'<') {
            if !cur.is_empty() {
                tokens.push(classify(&cur));
                cur.clear();
            }
            let mut j = i + 1;
            while j < raw.len() && raw[j] != b'>' {
                j += 1;
            }
            let end = j.min(raw.len());
            tokens.push(classify(&raw[i..end]));
            i = if end < raw.len() { end + 1 } else { end };
            continue;
        }
        if b == b'%' {
            let mut j = i;
            while j < raw.len() && raw[j] != b'\n' {
                j += 1;
            }
            i = j;
            continue;
        }
        if is_delim(b) {
            if !cur.is_empty() {
                tokens.push(classify(&cur));
                cur.clear();
            }
            tokens.push(classify(std::slice::from_ref(&b)));
            i += 1;
            continue;
        }
        cur.push(b);
        i += 1;
    }
    if !cur.is_empty() {
        tokens.push(classify(&cur));
    }

    let mut ops: Vec<Operation> = Vec::new();
    let mut operands: Vec<Object> = Vec::new();
    let mut it = tokens.into_iter().peekable();
    while let Some(t) = it.next() {
        match t {
            Token::Number(n) => operands.push(Object::Real(n)),
            Token::Name(name) => operands.push(Object::Name(name.into_bytes())),
            Token::String(s) => operands.push(Object::String(
                s,
                lopdf::StringFormat::Literal,
            )),
            Token::Delim(b"<<") => {
                // An inline dictionary becomes one operand.
                let mut dict = Dictionary::new();
                let mut key: Option<Vec<u8>> = None;
                for t in &mut it {
                    match t {
                        Token::Name(name) => key = Some(name.into_bytes()),
                        Token::Number(n) => {
                            if let Some(k) = key.take() {
                                dict.set(k, Object::Real(n));
                            }
                        }
                        Token::String(s) => {
                            if let Some(k) = key.take() {
                                dict.set(
                                    k,
                                    Object::String(s, lopdf::StringFormat::Literal),
                                );
                            }
                        }
                        Token::Delim(b">>") => break,
                        Token::Delim(b"[") => { /* arrays are not needed here */ }
                        Token::Delim(_) => {}
                        _ => {}
                    }
                }
                operands.push(Object::Dictionary(dict));
            }
            Token::Delim(_) => {}
            Token::Operator(op) => {
                ops.push(Operation::new(&op, operands.clone()));
                operands.clear();
            }
        }
    }
    ops
}

/// Walk the content stream and collect image placement rects, in the same
/// order pymupdf reports them (top-left origin, then `y0, x0, xref`).
pub fn image_placements(
    doc: &Document,
    page: &Dictionary,
    page_height: f64,
) -> Result<Vec<Placement>> {
    let names = xobject_names(doc, page);
    let by_name: HashMap<String, ObjectId> = names.into_iter().collect();
    let ops = page_operations(doc, page)?;
    if std::env::var_os("PDF_TO_MD_OCR_DEBUG").is_some() {
        eprintln!("  ops={} xobjects={}", ops.len(), by_name.len());
    }

    let mut ctm = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let mut stack: Vec<[f64; 6]> = vec![ctm];
    let mut placements = Vec::new();
    let mut seen_rects: HashSet<(ObjectId, i64, i64, i64, i64)> = HashSet::new();

    for op in &ops {
        match op.operator.as_str() {
            "q" => stack.push(ctm),
            "Q" => {
                if stack.len() > 1 {
                    ctm = stack.pop().expect("stack length > 1");
                }
            }
            "cm" => {
                // `cm` concatenates on the right: the new matrix maps the
                // current user space, so it applies before the accumulated CTM.
                if let Some(m) = as_matrix(&op.operands) {
                    ctm = multiply(ctm, m);
                }
            }
            "Do" => {
                let Some(Object::Name(name)) = op.operands.first() else {
                    continue;
                };
                let key = String::from_utf8_lossy(name).to_string();
                let Some(xref) = by_name.get(&key).copied() else {
                    if std::env::var_os("PDF_TO_MD_OCR_DEBUG").is_some() {
                        eprintln!("  Do {key} not in resources {:?}", by_name.keys().collect::<Vec<_>>());
                    }
                    continue;
                };
                let obj = doc.get_object(xref).context("image xobject")?;
                let dict = &obj.as_stream().context("image stream")?.dict;
                let subtype = dict.get(b"Subtype").ok();
                if !matches!(subtype, Some(Object::Name(s)) if s == b"Image") {
                    if std::env::var_os("PDF_TO_MD_OCR_DEBUG").is_some() {
                        eprintln!("  Do {key} subtype {subtype:?}");
                    }
                    continue;
                }
                if std::env::var_os("PDF_TO_MD_OCR_DEBUG").is_some() {
                    eprintln!("  Do {key} ctm={ctm:?} stack={}", stack.len());
                }
                let bbox = unit_square_bbox(ctm);
                let rounded = (
                    xref,
                    (bbox.0 * 10.0).round() as i64,
                    (bbox.1 * 10.0).round() as i64,
                    (bbox.2 * 10.0).round() as i64,
                    (bbox.3 * 10.0).round() as i64,
                );
                if seen_rects.insert(rounded) {
                    placements.push(Placement {
                        xref,
                        x0: bbox.0.min(bbox.2),
                        y0: page_height - bbox.1.max(bbox.3),
                        x1: bbox.0.max(bbox.2),
                        y1: page_height - bbox.1.min(bbox.3),
                    });
                }
            }
            _ => {}
        }
    }

    placements.sort_by(|a, b| {
        (a.y0, a.x0, a.xref)
            .partial_cmp(&(b.y0, b.x0, b.xref))
            .unwrap()
    });
    Ok(placements)
}

/// Bounding box of the unit square `[0,1]x[0,1]` pushed through a CTM.
fn unit_square_bbox(ctm: [f64; 6]) -> (f64, f64, f64, f64) {
    let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
    let pts: Vec<(f64, f64)> = corners
        .iter()
        .map(|(x, y)| {
            (
                ctm[0] * x + ctm[2] * y + ctm[4],
                ctm[1] * x + ctm[3] * y + ctm[5],
            )
        })
        .collect();
    let xs: Vec<f64> = pts.iter().map(|p| p.0).collect();
    let ys: Vec<f64> = pts.iter().map(|p| p.1).collect();
    (
        xs.iter().cloned().fold(f64::INFINITY, f64::min),
        ys.iter().cloned().fold(f64::INFINITY, f64::min),
        xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
    )
}

/// Page area from `/MediaBox`, in points (never below 1.0).
pub fn page_area(page: &Dictionary) -> f64 {
    let Some(mb) = page.get(b"MediaBox").ok() else {
        return 1.0;
    };
    let arr = match resolve_dict_array(mb) {
        Some(a) if a.len() >= 4 => a,
        _ => return 1.0,
    };
    let w = (arr[2] - arr[0]).abs();
    let h = (arr[3] - arr[1]).abs();
    (w * h).max(1.0)
}

/// Page height from `/MediaBox`, used to flip PDF user space to the
/// top-left origin pymupdf reports.
pub fn page_height(page: &Dictionary) -> f64 {
    let mb = page.get(b"MediaBox").ok();
    let arr = mb.and_then(resolve_dict_array);
    let arr = arr.unwrap_or_default();
    if arr.len() >= 4 {
        (arr[3] - arr[1]).abs()
    } else {
        0.0
    }
}

fn resolve_dict_array(o: &Object) -> Option<Vec<f64>> {
    match o {
        Object::Array(a) => a.iter().map(as_f64).collect(),
        _ => None,
    }
}

/// Raw pixels of one image XObject.
pub struct RawImage {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub data: Vec<u8>,
    pub palette: Option<Vec<u8>>,
    pub gray: bool,
    pub cmyk: bool,
}

impl RawImage {
    /// Port of pymupdf's `pix.n - pix.alpha > 3` RGB normalisation, plus
    /// alpha drop: always emit three bytes per pixel.
    pub fn to_rgb(&self) -> Option<Vec<u8>> {
        let n = self.width * self.height;
        let mut out: Vec<u8> = Vec::with_capacity(n * 3);
        if self.gray {
            for px in self.data.chunks(self.channels) {
                let v = px[0];
                out.extend_from_slice(&[v, v, v]);
            }
        } else if self.cmyk {
            for px in self.data.chunks(self.channels) {
                let c = px[0] as f64 / 255.0;
                let m = px[1] as f64 / 255.0;
                let y = px[2] as f64 / 255.0;
                let k = px[3] as f64 / 255.0;
                out.extend_from_slice(&[
                    ((1.0 - c) * (1.0 - k) * 255.0) as u8,
                    ((1.0 - m) * (1.0 - k) * 255.0) as u8,
                    ((1.0 - y) * (1.0 - k) * 255.0) as u8,
                ]);
            }
        } else if let Some(pal) = &self.palette {
            for px in self.data.chunks(self.channels) {
                let idx = px[0] as usize * 3;
                out.extend_from_slice(&[
                    *pal.get(idx).unwrap_or(&0),
                    *pal.get(idx + 1).unwrap_or(&0),
                    *pal.get(idx + 2).unwrap_or(&0),
                ]);
            }
        } else {
            out.extend_from_slice(&self.data);
        }
        if out.len() != n * 3 {
            return None;
        }
        Some(out)
    }
}

/// Read one image XObject into [`RawImage`].
pub fn raw_image(doc: &Document, xref: ObjectId) -> Result<RawImage> {
    let obj = doc.get_object(xref).context("image xobject")?;
    let stream = obj.as_stream().context("image stream")?;
    let dict = &stream.dict;
    let width = dict.get(b"Width").context("/Width")?;
    let height = dict.get(b"Height").context("/Height")?;
    let width = as_f64(width).unwrap_or(0.0) as usize;
    let height = as_f64(height).unwrap_or(0.0) as usize;
    if width == 0 || height == 0 {
        bail!("degenerate image size {width}x{height}");
    }

    let bits = dict
        .get(b"BitsPerComponent")
        .ok()
        .and_then(as_f64)
        .unwrap_or(8.0) as usize;
    if bits != 8 {
        bail!("unsupported bit depth {bits}");
    }

    let cs = dict.get(b"ColorSpace").context("/ColorSpace")?;
    let (channels, gray, cmyk, palette) = color_space(doc, cs)?;

    let data = stream
        .decompressed_content_with_limit(64 * 1024 * 1024)
        .context("decompressing image stream")?;
    let expected = width * height * channels;
    if data.len() < expected {
        bail!(
            "image data too small: {} bytes for {width}x{height}x{channels}",
            data.len()
        );
    }

    Ok(RawImage {
        width,
        height,
        channels,
        data: data[..expected].to_vec(),
        palette,
        gray,
        cmyk,
    })
}

fn color_space(
    doc: &Document,
    cs: &Object,
) -> Result<(usize, bool, bool, Option<Vec<u8>>)> {
    let resolved = resolve(doc, cs).context("colour space")?;
    match resolved {
        Object::Name(n) if n == b"DeviceGray" => Ok((1, true, false, None)),
        Object::Name(n) if n == b"DeviceRGB" => Ok((3, false, false, None)),
        Object::Name(n) if n == b"DeviceCMYK" => Ok((4, false, true, None)),
        Object::Name(n) if n == b"Indexed" => Ok((1, false, false, None)),
        Object::Array(_) => {
            let arr = match resolved {
                Object::Array(a) => a,
                _ => unreachable!("array colour space"),
            };
            let name = arr.first().and_then(|o| match o {
                Object::Name(n) => Some(n.clone()),
                _ => None,
            });
            match name.as_deref() {
                Some(b"Indexed") => indexed_color_space(doc, arr),
                Some(b"ICCBased") => icc_based_color_space(doc, arr),
                _ => bail!("unsupported colour space array"),
            }
        }
        _ => bail!("unsupported colour space"),
    }
}

fn indexed_color_space(
    doc: &Document,
    arr: &[Object],
) -> Result<(usize, bool, bool, Option<Vec<u8>>)> {
    let _ = doc;
    let pal = arr.get(2).and_then(|o| match o {
        Object::Array(a) => {
            let bytes: Vec<u8> = a.iter().filter_map(as_f64).map(|v| v as u8).collect();
            Some(bytes)
        }
        _ => None,
    });
    Ok((1, false, false, pal))
}

fn icc_based_color_space(doc: &Document, arr: &[Object]) -> Result<(usize, bool, bool, Option<Vec<u8>>)> {
    let alt = arr.get(1).and_then(|o| match o {
        Object::Reference(id) => Some(*id),
        _ => None,
    });
    let channels = match alt {
        Some(id) => match doc.get_object(id) {
            Ok(o) => match resolve(doc, o) {
                Some(Object::Name(n)) if n == b"DeviceGray" => 1,
                Some(Object::Name(n)) if n == b"DeviceCMYK" => 4,
                _ => 3,
            },
            _ => 3,
        },
        None => 3,
    };
    Ok((channels, false, false, None))
}

/// Write RGB8 pixels to a PNG file (tesseract reads it back).
pub fn save_png(path: &Path, rgb: &[u8], width: usize, height: usize) -> Result<()> {
    let img = image::ImageBuffer::<image::Rgb<u8>, Vec<u8>>::from_raw(
        width as u32,
        height as u32,
        rgb.to_vec(),
    )
    .context("building RGB image")?;
    image::DynamicImage::ImageRgb8(img)
        .save(path)
        .context("writing PNG")?;
    Ok(())
}

/// Port of `_extract_image_ocr_blocks`.
pub fn extract_image_ocr_blocks(
    input_pdf: &str,
    lang: &str,
    min_chars: usize,
) -> Result<Vec<ImageOcrBlock>> {
    if util::which("tesseract").is_none() {
        util::warn("image OCR skipped: missing command 'tesseract'");
        return Ok(Vec::new());
    }

    let doc = Document::load(input_pdf).context("loading PDF for image OCR")?;
    let pages = doc.get_pages();
    let mut blocks: Vec<ImageOcrBlock> = Vec::new();
    let mut seen_global: HashSet<String> = HashSet::new();
    let mut png_seq: usize = 0;

    for (page_idx, (_, page_id)) in pages.iter().enumerate() {
        let page = doc
            .get_object(*page_id)
            .context("page object")?
            .as_dict()
            .context("page dictionary")?;
        let area = page_area(page);
        let height = page_height(page);
        let placements = image_placements(&doc, page, height)?;
        let candidates: Vec<Placement> = placements
            .iter()
            .filter(|p| keep_placement(p, area))
            .cloned()
            .collect();

        for (order, cand) in candidates.iter().enumerate() {
            let img = match raw_image(&doc, cand.xref) {
                Ok(img) => img,
                Err(e) => {
                    util::warn(&format!("image OCR: skipping xobject: {e}"));
                    continue;
                }
            };
            let Some(rgb) = img.to_rgb() else {
                util::warn("image OCR: unsupported pixel layout");
                continue;
            };

            let png = std::env::temp_dir().join(format!(
                "pdf-to-md-ocr-{}-{png_seq}.png",
                std::process::id()
            ));
            png_seq += 1;
            save_png(&png, &rgb, img.width, img.height).context("writing temp PNG")?;

            let text =
                ocr::ocr_pixmap_with_tesseract(&png.to_string_lossy(), lang, min_chars);
            std::fs::remove_file(&png).ok();

            if cleanup::alnum_count(&text) < min_chars {
                continue;
            }
            let sig = cleanup::normalize_for_match(&text);
            let sig: String = sig.chars().take(1200).collect();
            if sig.len() < min_chars {
                continue;
            }
            if is_duplicate(&sig, &seen_global) {
                continue;
            }
            seen_global.insert(sig);
            blocks.push(ImageOcrBlock {
                page: page_idx,
                order: order + 1,
                text,
            });
        }
    }

    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_escaped_paren_does_not_end_a_literal_string() {
        // `(a\()` is the string `a(`, so the `Tj` after it is still an operator.
        let ops = tokenize_content(b"(a\\() 12 Tj");
        assert_eq!(ops.len(), 1, "one operator: {:?}", ops.iter().map(|o| &o.operator).collect::<Vec<_>>());
        assert_eq!(ops[0].operator, "Tj");
        assert_eq!(ops[0].operands[0], Object::String(b"a(".to_vec(), lopdf::StringFormat::Literal));
    }

    /// A `TJ` array is flattened: `[` and `]` are delimiters, the strings and
    /// the kerning numbers become operands of one operator.
    #[test]
    fn a_tj_array_is_flattened_into_operands() {
        let ops = tokenize_content(b"[(BL)7(UE P)]TJ");
        assert_eq!(ops.len(), 1, "one operator: {:?}", ops.iter().map(|o| &o.operator).collect::<Vec<_>>());
        assert_eq!(ops[0].operator, "TJ");
        assert_eq!(ops[0].operands.len(), 3);
    }

    #[test]
    fn matrix_multiply_composes_in_order() {
        // `multiply(m1, m2)` applies m2 first: scale after translate maps
        // (0,0) -> (10,20) -> (20,40); translate after scale keeps the origin.
        let scale = [2.0, 0.0, 0.0, 2.0, 0.0, 0.0];
        let translate = [1.0, 0.0, 0.0, 1.0, 10.0, 20.0];
        assert_eq!(multiply(scale, translate), [2.0, 0.0, 0.0, 2.0, 20.0, 40.0]);
        assert_eq!(multiply(translate, scale), [2.0, 0.0, 0.0, 2.0, 10.0, 20.0]);
    }

    #[test]
    fn cm_concatenates_on_the_right_of_the_ctm() {
        // Page wrapper that flips y, then an inner matrix in user space. The
        // walk must compose `CTM * M`, not `M * CTM`, or the translation lands
        // in the wrong space. Numbers cross-checked against pymupdf, which
        // reports x0=169.1 and top-left y0=169.84 for this image.
        let wrapper = [0.24, 0.0, 0.0, -0.24, 0.0, 841.92];
        let inner = [54.99, 0.0, 0.0, -58.04, 704.6, 765.7];
        let bbox = unit_square_bbox(multiply(wrapper, inner));
        assert!((bbox.0 - 169.1).abs() < 0.1, "x0={:?}", bbox.0);
        assert!((841.92 - bbox.3 - 169.84).abs() < 0.1, "y0={:?}", bbox);
    }

    #[test]
    fn unit_square_bbox_covers_scaled_translation() {
        let ctm = [100.0, 0.0, 0.0, 80.0, 10.0, 20.0];
        assert_eq!(unit_square_bbox(ctm), (10.0, 20.0, 110.0, 100.0));
    }

    #[test]
    fn unit_square_bbox_handles_rotation() {
        // 90 degrees about (5,5): the unit square lands one unit left/up.
        let ctm = [0.0, 1.0, -1.0, 0.0, 5.0, 5.0];
        let bbox = unit_square_bbox(ctm);
        assert_eq!(bbox, (4.0, 5.0, 5.0, 6.0));
    }

    #[test]
    fn keep_placement_applies_python_thresholds() {
        let big = Placement { xref: (1, 1), x0: 0.0, y0: 0.0, x1: 200.0, y1: 200.0 };
        let tiny = Placement { xref: (1, 1), x0: 0.0, y0: 0.0, x1: 10.0, y1: 10.0 };
        assert!(keep_placement(&big, 400.0 * 400.0));
        assert!(!keep_placement(&tiny, 400.0 * 400.0));
        // 40x40 = 1600 against 0.02 * 100000 = 2000: below the 2% floor.
        let small = Placement { xref: (1, 1), x0: 0.0, y0: 0.0, x1: 40.0, y1: 40.0 };
        assert!(!keep_placement(&small, 100.0 * 100.0));
    }

    #[test]
    fn gray_to_rgb_replicates_channels() {
        let img = RawImage {
            width: 2,
            height: 1,
            channels: 1,
            data: vec![10, 200],
            palette: None,
            gray: true,
            cmyk: false,
        };
        assert_eq!(img.to_rgb().unwrap(), vec![10, 10, 10, 200, 200, 200]);
    }

    #[test]
    fn indexed_palette_lookup_uses_three_bytes() {
        let img = RawImage {
            width: 2,
            height: 1,
            channels: 1,
            data: vec![0, 1],
            palette: Some(vec![255, 0, 0, 0, 255, 0]),
            gray: false,
            cmyk: false,
        };
        assert_eq!(
            img.to_rgb().unwrap(),
            vec![255, 0, 0, 0, 255, 0]
        );
    }

    #[test]
    fn duplicate_signature_detection() {
        let mut seen = HashSet::new();
        seen.insert("abc".to_string());
        assert!(is_duplicate("abc", &seen));
        assert!(!is_duplicate("abd", &seen));
    }
}