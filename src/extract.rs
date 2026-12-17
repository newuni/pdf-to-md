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

use anyhow::{bail, Context, Result};
use lopdf::content::Operation;
use lopdf::{Dictionary, Document, Object, ObjectId};

/// Reconstruye el stream con sólo los `filters[..at]`, para que `lopdf`
/// aplique los filtros envolventes y deje el resto al decodificador propio.
fn prefix_stream(dict: &Dictionary, filters: &[&[u8]], at: usize, content: &[u8]) -> lopdf::Stream {
    let mut d = dict.clone();
    d.set(
        b"Filter",
        Object::Array(
            filters[..at]
                .iter()
                .map(|f| Object::Name((*f).to_vec()))
                .collect(),
        ),
    );
    lopdf::Stream {
        dict: d,
        content: content.to_vec(),
        allows_compression: true,
        start_position: None,
    }
}

use crate::cleanup;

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
/// Orden total de dos claves de `Placement`.
///
/// Las coordenadas vienen del flujo de contenido y pueden ser NaN. `total_cmp`
/// da un orden estricto sin `Option`, y a diferencia de
/// `partial_cmp().unwrap_or(Equal)` no rompe la transitividad cuando un NaN cae
/// entre dos flotantes finitos.
fn cmp_placement(a: &Placement, b: &Placement) -> std::cmp::Ordering {
    a.y0.total_cmp(&b.y0)
        .then(a.x0.total_cmp(&b.x0))
        .then(a.xref.cmp(&b.xref))
}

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
fn resource_names(doc: &Document, dict: &Dictionary, key: &[u8]) -> Vec<(String, ObjectId)> {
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
pub fn push_stream_ops(doc: &Document, id: ObjectId, ops: &mut Vec<Operation>) -> Result<()> {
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
    is_ws(b)
        || matches!(
            b,
            b'{' | b'}' | b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'%' | b'/'
        )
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
            Token::String(s) => operands.push(Object::String(s, lopdf::StringFormat::Literal)),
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
                                dict.set(k, Object::String(s, lopdf::StringFormat::Literal));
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
                        eprintln!(
                            "  Do {key} not in resources {:?}",
                            by_name.keys().collect::<Vec<_>>()
                        );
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

    placements.sort_by(cmp_placement);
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

/// Los números de una entrada del diccionario, sin resolver referencias.
fn numbers(dict: &Dictionary, key: &[u8]) -> Option<Vec<f64>> {
    resolve_dict_array(dict.get(key).ok()?)
}

fn resolve_dict_array(o: &Object) -> Option<Vec<f64>> {
    match o {
        Object::Array(a) => a.iter().map(as_f64).collect(),
        _ => None,
    }
}

/// Raw pixels of one image XObject.
#[derive(Debug)]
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

    // `CCITTFaxDecode` lo descodifica este módulo, no `lopdf`: su
    // `decode_filters` devuelve `Unimplemented` para él. Los filtros previos
    // en la cadena (normalmente `FlateDecode`) sí los aplica `lopdf`.
    let filters = stream.filters().unwrap_or_default();
    let is_fax = |f: &[u8]| matches!(f, b"CCITTFaxDecode" | b"CCF");
    let fax_at = filters.iter().position(|f| is_fax(f));
    if filters
        .iter()
        .any(|f| matches!(*f, b"JBIG2Decode" | b"JBIG2"))
    {
        bail!("unsupported filter: JBIG2Decode");
    }

    // `DCTDecode` (JPEG): `lopdf` no lo descodifica y su `decode_filters`
    // devuelve `Unimplemented`, así que sin esta rama la figura se perdía en
    // silencio. `image` ya está en las dependencias con la feature `jpeg`.
    let is_dct = |f: &[u8]| matches!(f, b"DCTDecode" | b"DCT");
    if let Some(at) = filters.iter().position(|f| is_dct(f)) {
        // Sin filtros envolventes el stream ya son los bytes del JPEG; `/Filter []`
        // vacío no lo aceptaría `lopdf`.
        let jpeg = if at == 0 {
            stream.content.clone()
        } else {
            prefix_stream(&stream.dict, &filters, at, &stream.content)
                .decompressed_content_with_limit(64 * 1024 * 1024)
                .context("descomprimando los filtros previos a DCTDecode")?
        };
        let img = image::load_from_memory(&jpeg).context("decodificando el JPEG")?;
        let gray = img.color() == image::ColorType::L8;
        let data = img.to_rgb8().into_raw();
        return Ok(RawImage {
            width: img.width() as usize,
            height: img.height() as usize,
            // El JPEG ya llega como píxeles: ni `bits` ni `/ColorSpace` aplican.
            channels: 3,
            data,
            palette: None,
            gray,
            cmyk: false,
        });
    }

    let bits = dict
        .get(b"BitsPerComponent")
        .ok()
        .and_then(as_f64)
        .unwrap_or(8.0) as usize;
    if bits != 8 && bits != 1 {
        bail!("unsupported bit depth {bits}");
    }

    let cs = dict.get(b"ColorSpace").context("/ColorSpace")?;
    let (channels, gray, cmyk, palette, tint) = color_space(doc, cs)?;

    let data = match fax_at {
        Some(at) if at > 0 => {
            // Los filtros previos a `CCITTFaxDecode` los descomprime `lopdf`.
            let prefix = lopdf::Stream {
                dict: {
                    let mut d = stream.dict.clone();
                    d.set(
                        b"Filter",
                        lopdf::Object::Array(
                            filters[..at]
                                .iter()
                                .map(|f| lopdf::Object::Name(f.to_vec()))
                                .collect(),
                        ),
                    );
                    d
                },
                content: stream.content.clone(),
                allows_compression: stream.allows_compression,
                start_position: stream.start_position,
            };
            let input = prefix
                .decompressed_content_with_limit(64 * 1024 * 1024)
                .context("decompressing image stream")?;
            decode_ccitt(dict, width, height, &input)?
        }
        Some(_) => decode_ccitt(dict, width, height, &stream.content)?,
        None => stream
            .decompressed_content_with_limit(64 * 1024 * 1024)
            .context("decompressing image stream")?,
    };

    // Un `/Separation` deja un byte de tinta por píxel; la transformación de
    // tinte es la que produce los canales de dispositivo.
    let (expected, data) = match &tint {
        Some(t) => {
            let n = width * height;
            if data.len() < n {
                bail!(
                    "image data too small: {} bytes for {width}x{height}",
                    data.len()
                );
            }
            let mut out = Vec::with_capacity(n * t.outs());
            for px in data[..n].chunks(1) {
                out.extend_from_slice(&t.apply(px));
            }
            (n * t.outs(), out)
        }
        None => {
            let n = if bits == 1 {
                // Un bit por píxel: el desempaquetado ya deja un byte por píxel.
                width * height
            } else {
                width * height * channels
            };
            if data.len() < n {
                bail!(
                    "image data too small: {} bytes for {width}x{height}x{channels}",
                    data.len()
                );
            }
            (n, data.clone())
        }
    };

    Ok(RawImage {
        width,
        height,
        channels: if bits == 1 { 1 } else { channels },
        data: data[..expected].to_vec(),
        palette,
        gray: gray || bits == 1,
        cmyk,
    })
}

/// Desempaqueta un stream `CCITTFaxDecode` a un mapa de bits de un byte por
/// píxel (0 = blanco, 255 = negro), honrando `/DecodeParms` y `/Decode`.
///
/// `/DecodeParms` y `/Decode` son la fuente habitual de imágenes invertidas:
/// `BlackIs1` y el array `/Decode [1 0]` dan la misma inversión, y sin
/// tratarlos el texto blanco sobre fondo negro llega a `ocrs` ilegible.
fn decode_ccitt(
    dict: &lopdf::Dictionary,
    width: usize,
    height: usize,
    input: &[u8],
) -> Result<Vec<u8>> {
    let parms = dict.get(b"DecodeParms").ok().and_then(|p| {
        p.as_dict().map(ToOwned::to_owned).ok().or_else(|| {
            p.as_array().ok().and_then(|a| {
                a.first()
                    .and_then(|o| o.as_dict().ok().map(ToOwned::to_owned))
            })
        })
    });
    let parm = parms.as_ref();
    let get = |key: &str| {
        parm.and_then(|d| d.get(key.as_bytes()).ok())
            .and_then(as_f64)
    };

    // `/BlackIs1` es un booleano, no un número.
    let black_is_1 = parm
        .and_then(|d| d.get(b"BlackIs1").ok())
        .and_then(|o| o.as_bool().ok())
        .unwrap_or(false);
    // Un `/K` negativo indica Group 4; el defecto del PDF es `K = 0`, Group 3.
    let group4 = get("K").map(|k| k < 0.0).unwrap_or(false);

    let columns = get("Columns").unwrap_or(width as f64) as usize;
    if columns == 0 {
        bail!("CCITTFax /Columns es cero");
    }

    let mut lines: Vec<Vec<u8>> = vec![];
    let mut decode = |transitions: &[u32]| {
        // Las transiciones empiezan en blanco y alternan. En la convención de
        // `RawImage`, 255 es blanco y 0 es negro.
        let mut row = vec![0u8; columns];
        let mut color = 255u8;
        let mut at = 0usize;
        let mut prev = 0u32;
        for t in transitions {
            let n = (*t).saturating_sub(prev) as usize;
            prev = *t;
            for slot in row.iter_mut().skip(at).take(n) {
                *slot = color;
            }
            at += n;
            color = if color == 255 { 0 } else { 255 };
        }
        lines.push(row);
    };

    if group4 {
        fax::decoder::decode_g4(
            input.iter().copied(),
            columns as u32,
            Some(height as u32),
            &mut decode,
        )
        .ok_or_else(|| anyhow::anyhow!("CCITTFax Group 4 no decodificado"))?;
    } else {
        fax::decoder::decode_g3(input.iter().copied(), &mut decode);
    }

    if lines.is_empty() {
        bail!("CCITTFax sin líneas decodificadas");
    }

    // `/Decode [1 0]` invierte el mapa de bits, igual que `BlackIs1`.
    let invert = dict
        .get(b"Decode")
        .ok()
        .and_then(|d| d.as_array().ok().map(ToOwned::to_owned))
        .map(|a| a.len() == 2 && as_f64(&a[0]) == Some(1.0) && as_f64(&a[1]) == Some(0.0))
        .unwrap_or(false);

    let mut out: Vec<u8> = Vec::with_capacity(width * height);
    for row in lines.iter().take(height) {
        let mut line = row.clone();
        if black_is_1 || invert {
            for v in &mut line {
                *v = if *v == 0 { 255 } else { 0 };
            }
        }
        // Rellena hasta `width` si el último mapa quedó corto.
        line.resize(width, 0);
        out.extend_from_slice(&line);
    }
    Ok(out)
}

/// Transformación de tinte de un espacio `/Separation`: de un canal de tinta a
/// N canales de dispositivo.
///
/// La muestra es cantidad de tinta, `1.0` = tinta plena, que es lo contrario de
/// la luminancia de `/DeviceGray`. Por eso hay que evaluar la transformación y no
/// tratar los bytes crudos como grises: sin ello la figura sale en negativo.
#[derive(Clone)]
enum Tint {
    /// `/FunctionType 0`: `size` muestras de `outs` bytes cada una.
    Sampled {
        size: usize,
        outs: usize,
        table: Vec<u8>,
    },
    /// `/FunctionType 2` con `N = 1`: interpolación lineal entre `c0` y `c1`.
    Linear { c0: Vec<f64>, c1: Vec<f64> },
}

impl Tint {
    /// Convierte un píxel de tinta en un píxel de dispositivo.
    fn apply(&self, ink: &[u8]) -> Vec<u8> {
        let x = (ink.first().copied().unwrap_or(0) as f64 / 255.0).clamp(0.0, 1.0);
        match self {
            Self::Sampled { size, outs, table } => {
                let idx = (x * (*size - 1) as f64).round() as usize;
                let start = idx.min(*size - 1) * *outs;
                (0..*outs)
                    .map(|i| table.get(start + i).copied().unwrap_or(0))
                    .collect()
            }
            Self::Linear { c0, c1 } => (0..c0.len().min(c1.len()))
                .map(|i| ((c0[i] + x * (c1[i] - c0[i])).clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect(),
        }
    }

    /// Cuántos canales de dispositivo produce.
    fn outs(&self) -> usize {
        match self {
            Self::Sampled { outs, .. } => *outs,
            Self::Linear { c0, .. } => c0.len(),
        }
    }
}

/// Lee la transformación de tinte de un `/Separation`.
///
/// `/FunctionType 0` (muestreada) y el `2` con `N = 1` son los dos casos que
/// aparecen en pliegos reales; el resto cae al aviso de stderr en vez de adivinar
/// una inversión y emitir un PNG erróneo en silencio.
fn tint_transform(obj: &Object) -> Result<Tint> {
    let stream = obj.as_stream().context("tint transform")?;
    let dict = &stream.dict;
    let ftype = dict.get(b"FunctionType").context("/FunctionType")?;
    let ftype = as_f64(ftype).unwrap_or(0.0) as usize;
    let range = numbers(dict, b"Range").unwrap_or_else(|| vec![0.0; 2 * 3]);
    let outs = range.len() / 2;
    let content = stream
        .decompressed_content_with_limit(1 << 20)
        .context("decoding the tint transform")?;

    match ftype {
        0 => {
            let size = numbers(dict, b"Size")
                .and_then(|mut s| s.drain(..).next())
                .filter(|n| *n >= 1.0)
                .unwrap_or(1.0) as usize;
            Ok(Tint::Sampled {
                size,
                outs,
                table: content.clone(),
            })
        }
        2 => {
            let c0 = numbers(dict, b"C0").unwrap_or_default();
            let c1 = numbers(dict, b"C1").unwrap_or_default();
            if c0.is_empty() || c1.is_empty() {
                bail!("FunctionType 2 sin /C0 ni /C1");
            }
            Ok(Tint::Linear { c0, c1 })
        }
        _ => bail!("unsupported tint transform: FunctionType {ftype}"),
    }
}

fn color_space(
    doc: &Document,
    cs: &Object,
) -> Result<(usize, bool, bool, Option<Vec<u8>>, Option<Tint>)> {
    let resolved = resolve(doc, cs).context("colour space")?;
    match resolved {
        Object::Name(n) if n == b"DeviceGray" => Ok((1, true, false, None, None)),
        Object::Name(n) if n == b"DeviceRGB" => Ok((3, false, false, None, None)),
        Object::Name(n) if n == b"DeviceCMYK" => Ok((4, false, true, None, None)),
        Object::Name(n) if n == b"Indexed" => Ok((1, false, false, None, None)),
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
                Some(b"Separation") => separation_color_space(doc, arr),
                _ => bail!("unsupported colour space array"),
            }
        }
        _ => bail!("unsupported colour space"),
    }
}

/// `/Separation name alternateSpace tintTransform`.
///
/// El píxel de entrada es un único canal de tinta; los canales de salida los
/// decide la transformación, no el espacio alternativo. Éste sólo se resuelve
/// para descartar una referencia rota.
fn separation_color_space(
    doc: &Document,
    arr: &[Object],
) -> Result<(usize, bool, bool, Option<Vec<u8>>, Option<Tint>)> {
    // El nombre del separador ocupa `arr[0]`, así que el alternativo es `arr[2]`
    // y la transformación `arr[3]`.
    let alt = arr.get(2).context("/alternateSpace")?;
    color_space(doc, alt)?.0;
    let transform =
        resolve(doc, arr.get(3).context("/tintTransform")?).context("/tintTransform")?;
    let tint = tint_transform(transform)?;
    let outs = tint.outs();
    Ok((outs, false, false, None, Some(tint)))
}

fn indexed_color_space(
    doc: &Document,
    arr: &[Object],
) -> Result<(usize, bool, bool, Option<Vec<u8>>, Option<Tint>)> {
    let _ = doc;
    let pal = arr.get(2).and_then(|o| match o {
        Object::Array(a) => {
            let bytes: Vec<u8> = a.iter().filter_map(as_f64).map(|v| v as u8).collect();
            Some(bytes)
        }
        _ => None,
    });
    Ok((1, false, false, pal, None))
}

fn icc_based_color_space(
    doc: &Document,
    arr: &[Object],
) -> Result<(usize, bool, bool, Option<Vec<u8>>, Option<Tint>)> {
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
    Ok((channels, false, false, None, None))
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

/// El OCR de una imagen, con la marca de duplicado (REQ-EXT-9).
pub struct ImageOcr {
    pub text: String,
    pub words: Vec<crate::ir::Word>,
    /// Verdadero si la imagen ya había aparecido en otra página.
    pub duplicate: bool,
}

/// OCR de una imagen ya decodificada, con la política de descarte que
/// comparten la ruta `rag` y el IR: mínimo de caracteres y deduplicación
/// global por firma.
///
/// Devuelve `None` cuando la imagen no rinde texto suficiente; el llamante
/// decide si eso la descarta (ruta `rag`) o la deja sin bloque OCR (IR).
pub fn recognize_image(
    engine: &mut ocrs::OcrEngine,
    img: &RawImage,
    min_chars: usize,
    seen: &mut HashSet<String>,
) -> Result<Option<ImageOcr>> {
    let Some(rgb) = img.to_rgb() else {
        util::warn("image OCR: unsupported pixel layout");
        return Ok(None);
    };

    let ocr = crate::ocrs::recognize_rich(engine, &rgb, img.width as u32, img.height as u32)
        .context("OCR de la imagen")?;

    if cleanup::alnum_count(&ocr.text) < min_chars {
        return Ok(None);
    }
    let sig = cleanup::normalize_for_match(&ocr.text);
    let sig: String = sig.chars().take(1200).collect();
    if sig.len() < min_chars {
        return Ok(None);
    }
    let duplicate = is_duplicate(&sig, seen);
    seen.insert(sig);

    Ok(Some(ImageOcr {
        text: ocr.text,
        words: ocr.words,
        duplicate,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_escaped_paren_does_not_end_a_literal_string() {
        // `(a\()` is the string `a(`, so the `Tj` after it is still an operator.
        let ops = tokenize_content(b"(a\\() 12 Tj");
        assert_eq!(
            ops.len(),
            1,
            "one operator: {:?}",
            ops.iter().map(|o| &o.operator).collect::<Vec<_>>()
        );
        assert_eq!(ops[0].operator, "Tj");
        assert_eq!(
            ops[0].operands[0],
            Object::String(b"a(".to_vec(), lopdf::StringFormat::Literal)
        );
    }

    /// A `TJ` array is flattened: `[` and `]` are delimiters, the strings and
    /// the kerning numbers become operands of one operator.
    #[test]
    fn a_tj_array_is_flattened_into_operands() {
        let ops = tokenize_content(b"[(BL)7(UE P)]TJ");
        assert_eq!(
            ops.len(),
            1,
            "one operator: {:?}",
            ops.iter().map(|o| &o.operator).collect::<Vec<_>>()
        );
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

    fn placement(y0: f64, xref: u16) -> Placement {
        Placement {
            xref: (1, xref),
            x0: 0.0,
            y0,
            x1: 10.0,
            y1: 10.0,
        }
    }

    /// Un NaN en `y0` no puede hacer panificar el orden.
    ///
    /// Las coordenadas salen del flujo de contenido, así que NaN es alcanzable;
    /// `partial_cmp` devuelve `None` con él y el `unwrap()` que había panificaba.
    #[test]
    fn a_nan_coordinate_does_not_panic_the_sort() {
        let nan = placement(f64::NAN, 1);
        let normal = placement(10.0, 2);
        let mut sorted = vec![normal.clone(), nan.clone()];
        sorted.sort_by(cmp_placement);
        // Con NaN el orden sigue siendo total y antisimétrico, que es lo que
        // exige `driftsort`: `partial_cmp().unwrap_or(Equal)` rompía la
        // transitividad y `unwrap()` panificaba.
        assert_ne!(cmp_placement(&nan, &normal), cmp_placement(&normal, &nan));
        assert_eq!(cmp_placement(&nan, &nan), std::cmp::Ordering::Equal);
        // Sin NaN el orden se conserva.
        assert_eq!(
            cmp_placement(&normal, &placement(20.0, 3)),
            std::cmp::Ordering::Less
        );
    }

    #[test]
    fn keep_placement_applies_python_thresholds() {
        let big = Placement {
            xref: (1, 1),
            x0: 0.0,
            y0: 0.0,
            x1: 200.0,
            y1: 200.0,
        };
        let tiny = Placement {
            xref: (1, 1),
            x0: 0.0,
            y0: 0.0,
            x1: 10.0,
            y1: 10.0,
        };
        assert!(keep_placement(&big, 400.0 * 400.0));
        assert!(!keep_placement(&tiny, 400.0 * 400.0));
        // 40x40 = 1600 against 0.02 * 100000 = 2000: below the 2% floor.
        let small = Placement {
            xref: (1, 1),
            x0: 0.0,
            y0: 0.0,
            x1: 40.0,
            y1: 40.0,
        };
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
        assert_eq!(img.to_rgb().unwrap(), vec![255, 0, 0, 0, 255, 0]);
    }

    #[test]
    fn duplicate_signature_detection() {
        let mut seen = HashSet::new();
        seen.insert("abc".to_string());
        assert!(is_duplicate("abc", &seen));
        assert!(!is_duplicate("abd", &seen));
    }
}
