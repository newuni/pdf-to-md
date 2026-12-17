//! Content-stream text extraction: the PDF text-state machine.
//!
//! MuPDF interprets a page's content stream twice over: `pdf-op-run.c` keeps
//! the text state (`Tf`, `Td`, `Tm`, ...), buffers each text object, and hands
//! it to the stext device, which decides per character whether it joins the
//! current line. This module ports the first half; `super::text` ports the
//! second.
//!
//! Text objects are buffered before emission so the fill and stroke passes of
//! one object stay consecutive, the way `pdf_flush_text_imp` orders them.

use std::collections::HashMap;
use std::rc::Rc;

use anyhow::Result;
use lopdf::content::Operation;
use lopdf::{Dictionary, Document, Object, ObjectId};

use super::drawings::{Collector, Drawing, Kind};
use super::font::Font;
use super::text::{expansion, pre_translate, Stext};
use crate::extract::{
    colorspace_names, extgstate_names, font_names, multiply_pub, page_operations, push_stream_ops,
    xobject_names,
};

/// Form XObject nesting limit, mirroring MuPDF's own guard.
const MAX_DEPTH: usize = 32;

/// One buffered character of a text object.
#[derive(Clone)]
struct Item<'d> {
    c: char,
    /// The text matrix with the pen position and the page CTM applied.
    trm: [f64; 6],
    adv: f64,
    wmode: i32,
    bidi: i32,
    font: Rc<Font<'d>>,
    /// MuPDF's `fz_stext_char` flags for this pass.
    char_flags: u32,
    color: u32,
    /// MuPDF's `glyph == -1`: a filler for a one-to-many ToUnicode mapping.
    filler: bool,
}

/// `pdf_text_state` plus `pdf_text_object_state`.
struct Tos<'d> {
    font: Option<Rc<Font<'d>>>,
    size: f64,
    char_space: f64,
    word_space: f64,
    scale: f64,
    rise: f64,
    leading: f64,
    tm: [f64; 6],
    tlm: [f64; 6],
    char_tx: f64,
    char_ty: f64,
    bidi: i32,
    /// The text object being buffered.
    items: Vec<Item<'d>>,
    /// `tos.clip_text`: the same glyphs, buffered for the clip pass.
    items_clip: Vec<Item<'d>>,
    /// Where each buffered string starts, so `flush` can group the characters
    /// into the spans MuPDF extracts one by one.
    span_starts: Vec<usize>,
    /// `tdev->metatext`: the marked-content metadata in force, outermost first.
    metatext: Vec<super::actualtext::ActualText>,
    /// `tdev->last`: the char the metadata flush resumes from, in page
    /// coordinates. `None` stands for `tdev->last.valid == 0`.
    last: Option<Item<'d>>,
    /// `Tr`: which of fill, stroke and clip the pending object uses.
    render: i32,
}

impl<'d> Tos<'d> {
    fn new() -> Self {
        Self {
            font: None,
            size: 1.0,
            char_space: 0.0,
            word_space: 0.0,
            scale: 1.0,
            rise: 0.0,
            leading: 0.0,
            tm: IDENTITY,
            tlm: IDENTITY,
            char_tx: 0.0,
            char_ty: 0.0,
            bidi: 0,
            items: Vec::new(),
            items_clip: Vec::new(),
            span_starts: Vec::new(),
            metatext: Vec::new(),
            last: None,
            render: 0,
        }
    }

    /// `pdf_tos_reset`: a fresh text object at the origin.
    fn reset(&mut self) {
        self.tm = IDENTITY;
        self.tlm = IDENTITY;
        self.char_tx = 0.0;
        self.char_ty = 0.0;
        self.items.clear();
    }

    /// `pdf_tos_translate`.
    fn translate(&mut self, tx: f64, ty: f64) {
        self.tlm = pre_translate(self.tlm, tx, ty);
        self.tm = self.tlm;
    }

    /// `pdf_tos_newline`.
    fn newline(&mut self, leading: f64) {
        self.tlm = pre_translate(self.tlm, 0.0, -leading);
        self.tm = self.tlm;
    }

    /// `pdf_tos_set_matrix`.
    fn set_matrix(&mut self, m: [f64; 6]) {
        self.tm = m;
        self.tlm = m;
    }

    /// `pdf_tos_move_after_char`.
    fn move_after_char(&mut self) {
        self.tm = pre_translate(self.tm, self.char_tx, self.char_ty);
    }

    /// Buffer one character code, plus the clip copy when `Tr` clips.
    fn push(&mut self, c: char, trm: [f64; 6], adv: f64, filler: bool) {
        let Some(font) = self.font.clone() else {
            return;
        };
        let item = Item {
            c,
            trm,
            adv,
            wmode: font.wmode,
            bidi: self.bidi,
            font: font.clone(),
            char_flags: 0,
            color: 0,
            filler,
        };
        self.items.push(item.clone());
        // `pdf_show_char`: the clip accumulator mirrors the text buffer when
        // `text_mode & 4`.
        if self.render & 4 != 0 {
            self.items_clip.push(item);
        }
    }
}

const IDENTITY: [f64; 6] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

/// The graphics state the text passes need: where we are and what we paint with.
struct GState {
    ctm: [f64; 6],
    fill: u32,
    alpha: f64,
    /// The current fill colorspace, by name.
    cs: Cs,
    /// `pathdict["fill"]`: the fill colour as floats, which is what the table
    /// stages compare against.
    fill_rgb: Option<[f64; 3]>,
    /// `pathdict["color"]`: the stroke colour as floats.
    stroke_rgb: Option<[f64; 3]>,
    /// `CA`: the stroke opacity.
    stroke_alpha: f64,
    /// The line width set by `W`.
    line_width: f64,
}

impl GState {
    fn new() -> Self {
        Self {
            ctm: IDENTITY,
            fill: 0xFF000000,
            alpha: 1.0,
            cs: Cs::Gray,
            fill_rgb: Some([0.0, 0.0, 0.0]),
            stroke_rgb: Some([0.0, 0.0, 0.0]),
            stroke_alpha: 1.0,
            line_width: 0.0,
        }
    }
}

impl super::drawings::Paint for GState {
    fn fill(&self) -> Option<[f64; 3]> {
        self.fill_rgb
    }
    fn stroke(&self) -> Option<[f64; 3]> {
        self.stroke_rgb
    }
    fn fill_opacity(&self) -> f64 {
        self.alpha
    }
    fn stroke_opacity(&self) -> f64 {
        self.stroke_alpha
    }
    fn line_width(&self) -> f64 {
        // `pathfactor * stroke.linewidth`: the CTM scales the pen.
        expansion(self.ctm) * self.line_width
    }
    fn ctm(&self) -> [f64; 6] {
        self.ctm
    }
}

/// Extract every character of one page, in MuPDF's stext-device order.
pub fn extract_text<'d>(doc: &'d Document, page: &Dictionary) -> Result<Stext> {
    let mut collector = Collector::new(page_rect(page).y1);
    let (stext, _) = run_page(doc, page, &mut collector)?;
    Ok(stext)
}

/// `page.get_drawings()`: every painted path of one page, Form XObjects
/// included.
pub fn extract_drawings<'d>(doc: &'d Document, page: &Dictionary) -> Result<Vec<Drawing>> {
    let mut collector = Collector::new(page_rect(page).y1);
    let (_, drawings) = run_page(doc, page, &mut collector)?;
    Ok(drawings)
}

/// Run one page's content stream, returning its text and its vector graphics.
pub fn run_page<'d>(
    doc: &'d Document,
    page: &Dictionary,
    collector: &mut Collector,
) -> Result<(Stext, Vec<Drawing>)> {
    let mediabox = page_rect(page);
    let mut stext = Stext::new();
    let mut fonts: HashMap<ObjectId, Rc<Font<'d>>> = HashMap::new();
    let mut gs = GState::new();
    let mut tos = Tos::new();
    let xobj: HashMap<String, ObjectId> = xobject_names(doc, page).into_iter().collect();
    let font_res: HashMap<String, ObjectId> = font_names(doc, page).into_iter().collect();
    let cs_res: HashMap<String, ObjectId> = colorspace_names(doc, page).into_iter().collect();
    let eg_res: HashMap<String, ObjectId> = extgstate_names(doc, page).into_iter().collect();
    let ops = page_operations(doc, page)?;
    run(
        doc, &ops, &mut gs, &mut tos, &mut stext, &mut fonts, &font_res, &cs_res, &eg_res, &xobj,
        collector, mediabox, 0,
    );
    let drawings = collector.take();
    // `fz_stext_close_device`: the underlines and strikeouts are strokes drawn
    // underneath the glyphs, so they are only recognised once the page is done.
    let rects = super::styles::collect_rects(&drawings);
    if std::env::var_os("PDF_TO_MD_RAG_RECTS").is_some() {
        eprintln!("  drawings={} rects={}", drawings.len(), rects.len());
        for r in &rects {
            eprintln!(
                "    rect={:?} from={:?} to={:?} t={}",
                r.rect, r.from, r.to, r.thickness
            );
        }
    }
    super::styles::check_rects_for_strikeout(&mut stext.blocks, &rects);
    if std::env::var_os("PDF_TO_MD_RAG_STYLES").is_some() {
        let n = stext
            .blocks
            .iter()
            .flat_map(|b| b.lines.iter())
            .flat_map(|l| l.chars.iter())
            .filter(|c| c.char_flags & 2 != 0)
            .count();
        eprintln!("  underline_chars={}", n);
    }
    Ok((stext, drawings))
}

/// Walk one content stream, recursing into Form XObjects.
#[allow(clippy::too_many_arguments)]
fn run<'d>(
    doc: &'d Document,
    ops: &[Operation],
    gs: &mut GState,
    tos: &mut Tos<'d>,
    stext: &mut Stext,
    fonts: &mut HashMap<ObjectId, Rc<Font<'d>>>,
    font_res: &HashMap<String, ObjectId>,
    cs_res: &HashMap<String, ObjectId>,
    eg_res: &HashMap<String, ObjectId>,
    xobj: &HashMap<String, ObjectId>,
    paths: &mut Collector,
    mediabox: Rect,
    depth: usize,
) {
    let mut paths = paths;
    let mut stack: Vec<[f64; 6]> = vec![gs.ctm];

    for op in ops {
        let operands = &op.operands;
        match op.operator.as_str() {
            "q" => stack.push(gs.ctm),
            "Q" => {
                if stack.len() > 1 {
                    gs.ctm = stack.pop().expect("stack length > 1");
                }
            }
            "cm" => {
                if let Some(m) = matrix(operands) {
                    gs.ctm = multiply_pub(gs.ctm, m);
                }
            }
            "BT" => tos.reset(),
            "ET" => {
                flush(doc, gs.ctm, tos, stext, mediabox);
                flush_clip(doc, gs.ctm, tos, stext, mediabox);
            }
            "Tf" => {
                let Some(Object::Name(name)) = operands.first() else {
                    continue;
                };
                let Some(id) = font_res.get(&String::from_utf8_lossy(name).to_string()) else {
                    continue;
                };
                if let Some(font) = fonts.get(id) {
                    tos.font = Some(font.clone());
                } else if let Ok(obj) = doc.get_object(*id) {
                    let font = Font::load(doc, obj, *id).map(Rc::new);
                    if std::env::var_os("PDF_TO_MD_RAG_FONTS").is_some() {
                        eprintln!(
                            "    Tf {:?} -> {:?} code_bytes={:?}",
                            String::from_utf8_lossy(name),
                            font.as_ref()
                                .map(|f| (&f.name, f.code_bytes, f.ascender, f.descender)),
                            font.as_ref().map(|f| f.code_bytes)
                        );
                    }
                    if let Some(font) = font.as_ref() {
                        fonts.insert(*id, font.clone());
                    }
                    tos.font = font;
                }
                tos.size = number(operands.get(1)).unwrap_or(tos.size);
            }
            "Ts" => tos.rise = number(operands.first()).unwrap_or(tos.rise),
            "TL" => tos.leading = number(operands.first()).unwrap_or(tos.leading),
            "Tz" => {
                let t = number(operands.first()).unwrap_or(100.0);
                if t != 0.0 {
                    tos.scale /= t / 100.0;
                }
            }
            "Tc" => tos.char_space = number(operands.first()).unwrap_or(tos.char_space),
            "Tw" => tos.word_space = number(operands.first()).unwrap_or(tos.word_space),
            "Td" => {
                let (tx, ty) = pair(operands);
                tos.translate(tx, ty);
            }
            "TD" => {
                let (tx, ty) = pair(operands);
                tos.leading = -ty;
                tos.translate(tx, ty);
            }
            "Tm" => {
                if let Some(m) = matrix(operands) {
                    tos.set_matrix(m);
                }
            }
            "T*" => tos.newline(tos.leading),
            "Tj" => {
                if std::env::var_os("PDF_TO_MD_RAG_OPS").is_some() {
                    eprintln!("    Tj {:?}", string_bytes(operands.first()));
                }
                show_string(tos, string_bytes(operands.first()))
            }
            "TJ" => {
                if std::env::var_os("PDF_TO_MD_RAG_OPS").is_some() {
                    eprintln!("    TJ n={}", operands.len());
                }
                show_text(tos, operands)
            }
            "'" => {
                tos.newline(tos.leading);
                show_string(tos, string_bytes(operands.first()));
            }
            "\"" => {
                tos.word_space = number(operands.first()).unwrap_or(tos.word_space);
                tos.char_space = number(operands.get(1)).unwrap_or(tos.char_space);
                tos.newline(tos.leading);
                show_string(tos, string_bytes(operands.get(2)));
            }
            "Tr" => {
                flush(doc, gs.ctm, tos, stext, mediabox);
                tos.render = number(operands.first()).unwrap_or(0.0) as i32;
            }
            // Colour and alpha.
            "g" => set_gray(gs, number(operands.first())),
            "G" => set_gray(gs, number(operands.first())),
            "rg" => set_rgb(gs, operands),
            "k" => set_cmyk(gs, operands),
            "cs" | "scs" => set_colorspace(gs, doc, cs_res, operands.first()),
            "sc" | "SCN" | "scn" => set_color(gs, operands, true, tos),
            "SC" | "rgn" => set_color(gs, operands, false, tos),
            "ca" => gs.alpha = clamp01(number(operands.first()).unwrap_or(1.0)),
            "CA" => gs.stroke_alpha = clamp01(number(operands.first()).unwrap_or(1.0)),
            "gs" => apply_extgstate(gs, doc, eg_res, operands.first()),
            "W" | "W*" => paths.clip(),
            "w" => gs.line_width = number(operands.first()).unwrap_or(0.0),
            // Path operators: buffered until a paint operator fires.
            "re" => {
                if let (Some(x), Some(y), Some(w), Some(h)) = (
                    number(operands.first()),
                    number(operands.get(1)),
                    number(operands.get(2)),
                    number(operands.get(3)),
                ) {
                    paths.rect(x, y, w, h, gs.ctm);
                }
            }
            "m" => {
                if let Some(p) = pair_of(operands, 0) {
                    paths.move_to(p, gs.ctm);
                }
            }
            "l" => {
                if let Some(p) = pair_of(operands, 0) {
                    paths.line(p, gs.ctm);
                }
            }
            "c" => {
                if let Some(pts) = triple_of(operands) {
                    paths.curve(pts, gs.ctm);
                }
            }
            "h" => paths.close(),
            "f" | "F" => paint(&mut paths, &*gs, Kind::Fill),
            "S" | "s" => paint(&mut paths, &*gs, Kind::Stroke),
            "B" | "B*" | "b" | "b*" => paint(&mut paths, &*gs, Kind::Both),
            "BDC" | "BMC" | "SP" | "MP" | "DP" => {
                flush(doc, gs.ctm, tos, stext, mediabox);
                // `fz_stext_begin_metatext`: the previous metadata's leftover
                // runes go out at the last position, not at the pen.
                flush_leftovers(tos, stext, mediabox, false);
                if let Some(bytes) = actualtext_of(doc, operands) {
                    if std::env::var_os("PDF_TO_MD_RAG_TEXT").is_some() {
                        eprintln!("    ActualText {:?}", super::actualtext::decode(&bytes));
                    }
                    tos.metatext.push(super::actualtext::ActualText::new(
                        super::actualtext::decode(&bytes),
                    ));
                }
            }
            "EMC" => {
                flush(doc, gs.ctm, tos, stext, mediabox);
                // `fz_stext_end_metatext`: the leftover runes go out at the pen.
                flush_leftovers(tos, stext, mediabox, true);
                tos.metatext.pop();
            }
            "sh" | "i" | "BI" => flush(doc, gs.ctm, tos, stext, mediabox),
            "Do" => {
                flush(doc, gs.ctm, tos, stext, mediabox);
                let Some(Object::Name(name)) = operands.first() else {
                    continue;
                };
                let key = String::from_utf8_lossy(name).to_string();
                let Some(id) = xobj.get(&key) else {
                    continue;
                };
                let Some(obj) = doc.get_object(*id).ok() else {
                    continue;
                };
                // Un Form XObject se escribe como stream: el dict del stream *es* su
                // diccionario. `as_dict` sólo casa `Object::Dictionary`, así que sin
                // esta rama todo Form XObject se saltaba y su texto desaparecía.
                let dict = match obj {
                    Object::Stream(s) => &s.dict,
                    Object::Dictionary(d) => d,
                    _ => continue,
                };
                if dict.get(b"Subtype").and_then(|o| o.as_name()).ok() != Some(b"Form") {
                    continue;
                }
                if depth >= MAX_DEPTH {
                    continue;
                }
                let form_ctm = matrix_of(dict, b"Matrix").unwrap_or(IDENTITY);
                gs.ctm = multiply_pub(gs.ctm, form_ctm);
                let nested_x: HashMap<String, ObjectId> =
                    xobject_names(doc, dict).into_iter().collect();
                let nested_f: HashMap<String, ObjectId> =
                    font_names(doc, dict).into_iter().collect();
                let nested_cs: HashMap<String, ObjectId> =
                    colorspace_names(doc, dict).into_iter().collect();
                let nested_eg: HashMap<String, ObjectId> =
                    extgstate_names(doc, dict).into_iter().collect();
                // Un Form XObject es casi siempre un stream, y `stream_ops` sólo leía la
                // forma con `/Contents` en el dict. Los 74 Form XObjects de los 22 PDFs
                // reales son streams, así que sin esta rama ninguno se recorría.
                let mut ops: Vec<Operation> = Vec::new();
                let readable = match obj {
                    Object::Stream(_) => push_stream_ops(doc, *id, &mut ops).is_ok(),
                    Object::Dictionary(_) => match stream_ops(doc, dict) {
                        Ok(o) => {
                            ops = o;
                            true
                        }
                        Err(_) => false,
                    },
                    _ => false,
                };
                if readable {
                    run(
                        doc,
                        &ops,
                        gs,
                        tos,
                        stext,
                        fonts,
                        &nested_f,
                        &nested_cs,
                        &nested_eg,
                        &nested_x,
                        paths,
                        mediabox,
                        depth + 1,
                    );
                }
                gs.ctm = stack.last().copied().unwrap_or(IDENTITY);
            }
            _ => {}
        }
    }
}

/// `pdf_flush_text_imp` with `flush_clip = 0`: emit the buffered object.
///
/// `tos.render` is the raw `Tr` mode (0..7), matched by the switch in
/// `pdf_flush_text_imp`; fill runs before stroke, invisible before both.
fn flush(doc: &Document, ctm: [f64; 6], tos: &mut Tos, stext: &mut Stext, mediabox: Rect) {
    let _ = doc;
    let items = std::mem::take(&mut tos.items);
    let span_starts = std::mem::take(&mut tos.span_starts);
    let render = tos.render;
    let (filled, stroked, invisible) = match render {
        0 => (true, false, false),
        1 => (false, true, false),
        2 => (true, true, false),
        3 => (false, false, true),
        4 => (true, false, false),
        5 => (false, true, false),
        6 => (true, true, false),
        7 => (false, false, false),
        _ => (false, false, false),
    };
    // pymupdf reports page coordinates with y growing downwards, while the
    // content stream's CTM leaves y growing upwards: flip about the mediabox.
    let page_ctm = [
        ctm[0],
        -ctm[1],
        ctm[2],
        -ctm[3],
        ctm[4],
        mediabox.y1 - ctm[5],
    ];
    if std::env::var_os("PDF_TO_MD_RAG_DEBUG").is_some() && !items.is_empty() {
        eprintln!("  flush size={} n={}", tos.size, items.len());
        for it in &items {
            let page_trm = multiply_pub(page_ctm, it.trm);
            eprintln!(
                "    {:?} adv={} origin=({:.4}, {:.4}) size={:.4}",
                it.c,
                it.adv,
                page_trm[4],
                page_trm[5],
                crate::p4l::text::expansion(page_trm)
            );
            if std::env::var_os("PDF_TO_MD_RAG_METRICS").is_some() {
                eprintln!(
                    "      asc={:.4} desc={:.4} font={}",
                    it.font.ascender, it.font.descender, it.font.name
                );
            }
        }
    }
    let mut replaced: Vec<Option<char>> = vec![None; items.len()];
    if let Some(at) = tos.metatext.iter_mut().rev().find(|m| !m.is_empty()) {
        for (k, start) in span_starts.iter().enumerate() {
            let end = span_starts.get(k + 1).copied().unwrap_or(items.len());
            let span: Vec<char> = items[*start..end].iter().map(|i| i.c).collect();
            let out = at.extract(&span);
            for (j, c) in out.iter().enumerate() {
                if *start + j < items.len() {
                    replaced[*start + j] = Some(*c);
                }
            }
        }
    }
    for (n, item) in items.iter().enumerate() {
        // `fz_fill_text` applies the CTM to every buffered glyph.
        let mut item = Item {
            trm: multiply_pub(page_ctm, item.trm),
            ..item.clone()
        };
        if let Some(c) = replaced[n] {
            item.c = c;
        }
        if invisible {
            emit(stext, &item, 0, mediabox);
        } else {
            if filled {
                emit(stext, &item, 16, mediabox);
            }
            if stroked {
                emit(stext, &item, 32, mediabox);
            }
        }
        // `dev->last.valid = 1` in `do_extract`: this char is where the
        // metadata flush resumes from.
        tos.last = Some(item);
    }
}

/// `flush_actualtext`: the metadata runes a span did not consume, emitted at
/// the position the text left them. `at_pen` mirrors `fz_stext_end_metatext`,
/// which moves `tdev->last.trm` onto the pen before flushing.
fn flush_leftovers(tos: &mut Tos, stext: &mut Stext, mediabox: Rect, at_pen: bool) {
    let Some(mut item) = tos.last.take() else {
        return;
    };
    let Some(at) = tos.metatext.last_mut() else {
        return;
    };
    if at.is_empty() {
        return;
    }
    let runes: Vec<char> = at.rest().to_vec();
    let (px, py) = stext.pen();
    for (n, c) in runes.iter().enumerate() {
        item.c = *c;
        // `glyph = -2` for the first rune of a flush run, `-1` for the rest.
        item.filler = n > 0;
        item.adv = 0.0;
        if at_pen {
            item.trm[4] = px;
            item.trm[5] = py;
        }
        emit(stext, &item, 16, mediabox);
    }
}

/// `pdf_flush_text_imp` with `flush_clip = 1`, called at `ET`: the clip pass
/// of the accumulated clip buffer, `FZ_STEXT_FILLED | FZ_STEXT_CLIPPED`.
fn flush_clip(doc: &Document, ctm: [f64; 6], tos: &mut Tos, stext: &mut Stext, mediabox: Rect) {
    let _ = doc;
    let items = std::mem::take(&mut tos.items_clip);
    let page_ctm = [
        ctm[0],
        -ctm[1],
        ctm[2],
        -ctm[3],
        ctm[4],
        mediabox.y1 - ctm[5],
    ];
    // flush_clip zeroes dofill and dostroke; only doclip survives, set for
    // modes 4..7.
    if matches!(tos.render, 4..=7) {
        for item in &items {
            let item = Item {
                trm: multiply_pub(page_ctm, item.trm),
                ..item.clone()
            };
            emit(stext, &item, 16 | 64, mediabox);
        }
    }
}

/// One character into the device, with the pass flags applied.
/// `fz_add_stext_char`'s whitespace switch: without `FZ_STEXT_PRESERVE_WHITESPACE`
/// every space-like code point becomes a plain space, and the rag pipeline
/// never sets that flag.
fn normalize_ws(c: char) -> char {
    let n = c as u32;
    if matches!(
        n,
        0x09 | 0x20 | 0xA0 | 0x1680 | 0x180E | 0x202F | 0x205F | 0x3000
    ) || (0x2000..=0x200A).contains(&n)
    {
        ' '
    } else {
        c
    }
}

fn emit(stext: &mut Stext, item: &Item, pass: u32, mediabox: Rect) {
    let _ = mediabox;
    let char_flags = item.char_flags | pass;
    let size = expansion(item.trm);
    stext.add_char(
        normalize_ws(item.c),
        item.filler,
        item.trm,
        item.adv,
        size,
        &item.font.name,
        item.font.span_flags,
        char_flags,
        item.color,
        item.font.ascender,
        item.font.descender,
        item.wmode,
        item.bidi,
        false,
    );
}

/// The `/ActualText` of a marked-content point.
///
/// The tokenizer turns an inline dictionary into one operand, so the entry is
/// looked up there; a dictionary behind a reference is resolved to look inside.
fn actualtext_of(doc: &Document, operands: &[Object]) -> Option<Vec<u8>> {
    for o in operands {
        let dict = match o {
            Object::Dictionary(d) => Some(d.clone()),
            Object::Reference(id) => doc
                .get_object(*id)
                .ok()
                .and_then(|obj| obj.as_dict().ok().cloned()),
            _ => continue,
        };
        let Some(dict) = dict else {
            continue;
        };
        if let Some(Object::String(bytes, _)) = dict.get(b"ActualText").ok() {
            return Some(bytes.clone());
        }
    }
    None
}

/// `pdf_show_string`: decode codes, then show each one.
fn show_string(tos: &mut Tos, bytes: &[u8]) {
    let Some(font) = tos.font.clone() else {
        return;
    };
    tos.span_starts.push(tos.items.len());
    if std::env::var_os("PDF_TO_MD_RAG_TEXT").is_some() {
        eprintln!("    string {:?} code_bytes={}", bytes, font.code_bytes);
    }
    let mut joined = String::new();
    for (code, text) in font.codes(bytes) {
        joined.push_str(&text);
        if std::env::var_os("PDF_TO_MD_RAG_TEXT").is_some() {
            eprintln!("    code={:04x} text={:?}", code, text);
        }
        show_char(tos, &font, code, &text);
        if code == 32 && font.code_bytes == 1 {
            tos.tm = pre_translate(tos.tm, tos.word_space * tos.scale, 0.0);
        }
    }
    if std::env::var_os("PDF_TO_MD_RAG_TEXT").is_some() {
        eprintln!("    => {:?}", &joined[..joined.len().min(24)]);
    }
}

/// `pdf_show_text` (TJ): strings and kerning numbers.
fn show_text(tos: &mut Tos, operands: &[Object]) {
    let Some(font) = tos.font.clone() else {
        return;
    };
    // The tokenizer flattens a `TJ` array into the operand list, so the
    // operands already are the array's items.
    for item in operands {
        match item {
            Object::String(bytes, _) => show_string(tos, bytes),
            Object::Real(n) => {
                let tadj = f64::from(*n as f32) * tos.size * 0.001;
                tos.tm = pre_translate(tos.tm, -tadj * tos.scale, 0.0);
            }
            Object::Integer(n) => {
                let tadj = f64::from(*n as f32) * tos.size * 0.001;
                tos.tm = pre_translate(tos.tm, -tadj * tos.scale, 0.0);
            }
            _ => {}
        }
    }
    let _ = &font;
}

/// `pdf_show_char`: one code, its advance and its unicode.
fn show_char(tos: &mut Tos, font: &Font, code: u32, text: &str) {
    let Some(char) = text.chars().next() else {
        return;
    };
    let mut c = char;
    // ASCII whitespace control characters become spaces.
    if (8..=13).contains(&(c as u32)) {
        c = ' ';
    }
    // Obviously bad ToUnicode values fall back to the encoding table.
    if (c as u32) < 32 || (127..160).contains(&(c as u32)) {
        c = '\u{fffd}';
    }

    let tsm = [tos.size * tos.scale, 0.0, 0.0, tos.size, 0.0, tos.rise];
    let adv = font.advance(code);
    tos.char_tx = (adv * tos.size + tos.char_space) * tos.scale;
    tos.char_ty = 0.0;
    let trm = multiply_pub(tos.tm, tsm);

    if std::env::var_os("PDF_TO_MD_RAG_TEXT").is_some() {
        eprintln!(
            "    show size={} scale={} char_tx={} tm={:?} trm={:?}",
            tos.size, tos.scale, tos.char_tx, tos.tm, trm
        );
    }
    tos.push(c, trm, adv, false);
    // One-to-many mappings add filler glyphs with no advance.
    for extra in text.chars().skip(1) {
        tos.push(extra, trm, 0.0, true);
    }
    tos.move_after_char();
    let _ = tsm;
}

/// A string operand's raw bytes.
fn string_bytes(o: Option<&Object>) -> &[u8] {
    match o {
        Some(Object::String(bytes, _)) => bytes,
        _ => &[],
    }
}

/// One PDF number, as MuPDF reads it: a 32-bit float.
fn number(o: Option<&Object>) -> Option<f64> {
    match o {
        Some(Object::Real(n)) => Some(f64::from(*n as f32)),
        Some(Object::Integer(n)) => Some(f64::from(*n as f32)),
        _ => None,
    }
}

/// Two operands at `i` and `i + 1`, the `l` operator's point pair.
fn pair_of(operands: &[Object], i: usize) -> Option<(f64, f64)> {
    Some((number(operands.get(i))?, number(operands.get(i + 1))?))
}

/// The six numbers of the `c` operator: three points, the fourth being the
/// path's current point.
fn triple_of(operands: &[Object]) -> Option<[(f64, f64); 3]> {
    let a = pair_of(operands, 0)?;
    let b = pair_of(operands, 2)?;
    let c = pair_of(operands, 4)?;
    Some([a, b, c])
}

/// Hand the buffered path to the collector when one operator paints it.
fn paint(paths: &mut Collector, gs: &GState, kind: Kind) {
    paths.paint(kind, gs);
}

fn pair(operands: &[Object]) -> (f64, f64) {
    (
        number(operands.first()).unwrap_or(0.0),
        number(operands.get(1)).unwrap_or(0.0),
    )
}

fn matrix(operands: &[Object]) -> Option<[f64; 6]> {
    let mut out = [0.0; 6];
    for (slot, o) in out.iter_mut().zip(operands.iter()) {
        *slot = number(Some(o))?;
    }
    Some(out)
}

fn matrix_of(dict: &Dictionary, key: &[u8]) -> Option<[f64; 6]> {
    let items = dict.get(key).ok()?.as_array().ok()?;
    let nums: Option<Vec<f64>> = items.iter().map(|o| number(Some(o))).collect();
    let nums = nums?;
    if nums.len() < 6 {
        return None;
    }
    Some([nums[0], nums[1], nums[2], nums[3], nums[4], nums[5]])
}

/// The page's mediabox, in page coordinates.
/// The page's mediabox, in page coordinates.
pub fn page_rect(page: &Dictionary) -> Rect {
    let items = page
        .get(b"MediaBox")
        .ok()
        .and_then(|o| o.as_array().ok())
        .map(|a| {
            a.iter()
                .filter_map(|o| number(Some(o)))
                .collect::<Vec<f64>>()
        });
    let n = items.unwrap_or_default();
    if n.len() >= 4 {
        Rect {
            x0: n[0],
            y0: n[1],
            x1: n[2],
            y1: n[3],
        }
    } else {
        Rect {
            x0: 0.0,
            y0: 0.0,
            x1: 612.0,
            y1: 792.0,
        }
    }
}

/// A rectangle, top-left origin like pymupdf's `Rect`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

fn set_gray(gs: &mut GState, v: Option<f64>) {
    let g = v.unwrap_or(0.0) as u32;
    let rgb = (g * 255 + g / 15) * 0x0001_0101;
    gs.fill = (gs.fill & 0xFF00_0000) | rgb;
    let f = v.unwrap_or(0.0);
    gs.fill_rgb = Some([f, f, f]);
    gs.stroke_rgb = Some([f, f, f]);
}

fn set_rgb(gs: &mut GState, operands: &[Object]) {
    let r = clamp_byte(number(operands.first()).unwrap_or(0.0));
    let g = clamp_byte(number(operands.get(1)).unwrap_or(0.0));
    let b = clamp_byte(number(operands.get(2)).unwrap_or(0.0));
    gs.fill = (gs.fill & 0xFF00_0000) | (r << 16) | (g << 8) | b;
    gs.fill_rgb = Some([
        number(operands.first()).unwrap_or(0.0),
        number(operands.get(1)).unwrap_or(0.0),
        number(operands.get(2)).unwrap_or(0.0),
    ]);
    gs.stroke_rgb = gs.fill_rgb;
}

fn set_cmyk(gs: &mut GState, operands: &[Object]) {
    let c = number(operands.first()).unwrap_or(0.0);
    let m = number(operands.get(1)).unwrap_or(0.0);
    let y = number(operands.get(2)).unwrap_or(0.0);
    let k = number(operands.get(3)).unwrap_or(0.0);
    let r = clamp_byte(1.0 - c.min(1.0));
    let g = clamp_byte(1.0 - m.min(1.0));
    let b = clamp_byte(1.0 - y.min(1.0));
    gs.fill = (gs.fill & 0xFF00_0000) | (r << 16) | (g << 8) | b;
    gs.fill_rgb = Some([
        (1.0 - c.min(1.0)) * (1.0 - k),
        (1.0 - m.min(1.0)) * (1.0 - k),
        (1.0 - y.min(1.0)) * (1.0 - k),
    ]);
    gs.stroke_rgb = gs.fill_rgb;
}

/// The colourspace a `sc`/`SC` colour is expressed in.
enum Cs {
    Gray,
    Rgb,
    Cmyk,
    /// An indexed palette, whose entries are RGB.
    #[allow(dead_code)]
    Indexed(Vec<[f64; 3]>),
    /// A tint applied to an alternate colourspace.
    Sep(Box<Cs>),
    /// Anything else, which is treated as black.
    Other,
}

/// Resolve a `/ColorSpace` resource entry into a `Cs`.
fn cs_of(doc: &Document, cs_res: &HashMap<String, ObjectId>, o: &Object) -> Cs {
    let named = |n: &[u8]| match n {
        b"DeviceGray" | b"Gray" => Cs::Gray,
        b"DeviceRGB" | b"RGB" => Cs::Rgb,
        b"DeviceCMYK" | b"CMYK" => Cs::Cmyk,
        _ => Cs::Other,
    };
    match o {
        // A bare name is either a standard space or a key of `/ColorSpace`.
        Object::Name(n) => match cs_target(doc, cs_res, o) {
            Some(target) => cs_of(doc, cs_res, target),
            None => named(n),
        },
        Object::Array(items) => {
            let Some(Object::Name(head)) = items.first() else {
                return Cs::Other;
            };
            let params = &items[1..];
            match head.as_slice() {
                b"Separation" | b"Extractor" => {
                    // `[/Separation name alternate]`: the tint lands on the
                    // alternate space, so only its shape matters here.
                    let rest = params.get(1..).unwrap_or(&[]);
                    let inner = rest.first().map(|o| cs_of(doc, cs_res, o));
                    match inner {
                        Some(Cs::Other) | None => Cs::Other,
                        Some(c) => Cs::Sep(Box::new(c)),
                    }
                }
                b"ICCBased" => params
                    .first()
                    .and_then(|o| resolve(doc, cs_res, o))
                    .and_then(|d| d.get(b"Alternate").ok())
                    .map(|o| cs_of(doc, cs_res, o))
                    .unwrap_or(Cs::Other),
                _ => named(head),
            }
        }
        _ => Cs::Other,
    }
}

/// Follow a `/ColorSpace` entry that names an object, to the object itself.
fn cs_target<'d>(
    doc: &'d Document,
    cs_res: &'d HashMap<String, ObjectId>,
    o: &'d Object,
) -> Option<&'d Object> {
    let id = match o {
        Object::Reference(id) => *id,
        Object::Name(n) => *cs_res.get(&String::from_utf8_lossy(n).to_string())?,
        _ => return None,
    };
    doc.get_object(id).ok()
}

/// Follow a `/ColorSpace` array entry, which is either a name in the
/// resources or a direct object.
fn resolve<'d>(
    doc: &'d Document,
    cs_res: &'d HashMap<String, ObjectId>,
    o: &'d Object,
) -> Option<&'d Dictionary> {
    let id = match o {
        Object::Reference(id) => *id,
        Object::Name(n) => *cs_res.get(&String::from_utf8_lossy(n).to_string())?,
        _ => return None,
    };
    let obj = doc.get_object(id).ok()?;
    obj.as_dict()
        .ok()
        .or_else(|| obj.as_stream().ok().map(|s| &s.dict))
}

fn set_colorspace(
    gs: &mut GState,
    doc: &Document,
    cs_res: &HashMap<String, ObjectId>,
    o: Option<&Object>,
) {
    if let Some(o) = o {
        gs.cs = cs_of(doc, cs_res, o);
    }
}

/// `gs name`: apply an `/ExtGState` dictionary's graphics parameters.
fn apply_extgstate(
    gs: &mut GState,
    doc: &Document,
    eg_res: &HashMap<String, ObjectId>,
    o: Option<&Object>,
) {
    let Some(Object::Name(name)) = o else {
        return;
    };
    let Some(id) = eg_res.get(&String::from_utf8_lossy(name).to_string()) else {
        return;
    };
    let Ok(obj) = doc.get_object(*id) else {
        return;
    };
    let Ok(dict) = obj.as_dict() else {
        return;
    };
    if let Some(lw) = dict.get(b"LW").ok().and_then(|o| number(Some(o))) {
        gs.line_width = lw;
    }
    if let Some(ca) = dict.get(b"ca").ok().and_then(|o| number(Some(o))) {
        gs.alpha = clamp01(ca);
    }
    if let Some(ca) = dict.get(b"CA").ok().and_then(|o| number(Some(o))) {
        gs.stroke_alpha = clamp01(ca);
    }
}

/// `sc`/`SCN` (fill) and `SC`/`rgn` (stroke): convert one colour through
/// the current colorspace, mirroring MuPDF's `pdf_set_color`.
fn set_color(gs: &mut GState, operands: &[Object], mark: bool, _tos: &mut Tos) {
    let v: Vec<f64> = operands.iter().filter_map(|o| number(Some(o))).collect();
    let rgb = match &gs.cs {
        Cs::Gray => {
            let g = v.first().copied().unwrap_or(0.0);
            [g, g, g]
        }
        Cs::Rgb => [
            v.first().copied().unwrap_or(0.0),
            v.get(1).copied().unwrap_or(0.0),
            v.get(2).copied().unwrap_or(0.0),
        ],
        Cs::Cmyk => {
            let c = v.first().copied().unwrap_or(0.0);
            let m = v.get(1).copied().unwrap_or(0.0);
            let y = v.get(2).copied().unwrap_or(0.0);
            let k = v.get(3).copied().unwrap_or(0.0);
            [
                (1.0 - c.min(1.0)) * (1.0 - k),
                (1.0 - m.min(1.0)) * (1.0 - k),
                (1.0 - y.min(1.0)) * (1.0 - k),
            ]
        }
        Cs::Sep(inner) => {
            let t = v.first().copied().unwrap_or(0.0);
            set_color_rgb(inner, &v[1..])
                .map(|c| [c[0] * t, c[1] * t, c[2] * t])
                .unwrap_or([0.0, 0.0, 0.0])
        }
        Cs::Indexed(_) | Cs::Other => [0.0, 0.0, 0.0],
    };
    if mark {
        gs.fill_rgb = Some(rgb);
    } else {
        gs.stroke_rgb = Some(rgb);
    }
}

/// The RGB of a colorspace seen as a list of components.
fn set_color_rgb(cs: &Cs, v: &[f64]) -> Option<[f64; 3]> {
    match cs {
        Cs::Gray => {
            let g = v.first()?;
            Some([*g, *g, *g])
        }
        Cs::Rgb => Some([*v.first()?, *v.get(1)?, *v.get(2)?]),
        Cs::Cmyk => {
            let k = v.get(3)?.min(1.0);
            Some([
                (1.0 - v.first()?.min(1.0)) * (1.0 - k),
                (1.0 - v.get(1)?.min(1.0)) * (1.0 - k),
                (1.0 - v.get(2)?.min(1.0)) * (1.0 - k),
            ])
        }
        _ => None,
    }
}

fn clamp_byte(v: f64) -> u32 {
    (v * 255.0 + 0.5).clamp(0.0, 255.0) as u32
}

fn clamp01(v: f64) -> f64 {
    v.clamp(0.0, 1.0)
}

/// The operations of a stream object.
fn stream_ops(doc: &Document, dict: &Dictionary) -> Result<Vec<Operation>> {
    let id = dict.get(b"Contents")?.as_reference()?;
    let obj = doc.get_object(id)?.clone();
    page_operations(doc, &Dictionary::from_iter([(b"Contents".to_vec(), obj)]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use lopdf::Stream;

    /// Un documento de una página cuyo texto vive dentro de un Form XObject.
    ///
    /// El Form es un **stream**, que es como lo escriben los productores reales: los 74
    /// Form XObjects de los 22 PDFs de `input/` son streams y ninguno lleva `/Contents`
    /// en el dict.
    fn form_xobject(content: &str, form: &str) -> Stext {
        let mut doc = Document::new();
        let stream = Stream::new(Dictionary::new(), content.as_bytes().to_vec());
        let content_id = doc.add_object(stream);
        let form_stream = Stream::new(
            Dictionary::from_iter([(b"Subtype".to_vec(), Object::Name(b"Form".to_vec()))]),
            form.as_bytes().to_vec(),
        );
        let form_id = doc.add_object(form_stream);
        let mut font = Dictionary::new();
        font.set(b"Type", Object::Name(b"Font".to_vec()));
        font.set(b"Subtype", Object::Name(b"Type1".to_vec()));
        font.set(b"BaseFont", Object::Name(b"Helvetica".to_vec()));
        let font_id = doc.add_object(font);
        let mut form_res = Dictionary::new();
        form_res.set(
            b"Font",
            Dictionary::from_iter([(b"F1".to_vec(), Object::Reference(font_id))]),
        );
        let form_res_id = doc.add_object(form_res);
        // El dict del stream del Form lleva los recursos, como hace un productor real.
        if let Object::Stream(s) = doc.get_object_mut(form_id).expect("form object") {
            s.dict.set(b"Resources", Object::Reference(form_res_id));
        }
        let mut resources = Dictionary::new();
        resources.set(
            b"XObject",
            Dictionary::from_iter([(b"Seal".to_vec(), Object::Reference(form_id))]),
        );
        let resources_id = doc.add_object(resources);
        let mut page = Dictionary::new();
        page.set(
            b"MediaBox",
            Object::Array(vec![
                Object::Integer(0),
                Object::Integer(0),
                Object::Integer(612),
                Object::Integer(792),
            ]),
        );
        page.set(b"Contents", Object::Reference(content_id));
        page.set(b"Resources", Object::Reference(resources_id));
        let page_id = doc.add_object(page);
        let obj = doc.get_object(page_id).expect("page object");
        let page = obj.as_dict().expect("page dict");
        extract_text(&doc, page).expect("extract")
    }

    /// A minimal one-page document with a Type1 font and no `/Encoding`.
    fn extract(content: &str) -> Stext {
        let mut doc = Document::new();
        let stream = Stream::new(Dictionary::new(), content.as_bytes().to_vec());
        let content_id = doc.add_object(stream);
        let mut font = Dictionary::new();
        font.set(b"Type", Object::Name(b"Font".to_vec()));
        font.set(b"Subtype", Object::Name(b"Type1".to_vec()));
        font.set(b"BaseFont", Object::Name(b"Helvetica".to_vec()));
        let font_id = doc.add_object(font);
        let mut resources = Dictionary::new();
        resources.set(
            b"Font",
            Dictionary::from_iter([(b"F1".to_vec(), Object::Reference(font_id))]),
        );
        let resources_id = doc.add_object(resources);
        let mut page = Dictionary::new();
        page.set(
            b"MediaBox",
            Object::Array(vec![
                Object::Integer(0),
                Object::Integer(0),
                Object::Integer(612),
                Object::Integer(792),
            ]),
        );
        page.set(b"Contents", Object::Reference(content_id));
        page.set(b"Resources", Object::Reference(resources_id));
        let page_id = doc.add_object(page);
        let obj = doc.get_object(page_id).expect("page object");
        let page = obj.as_dict().expect("page dict");
        extract_text(&doc, page).expect("extract")
    }

    fn chars(stext: &Stext) -> Vec<(char, u32)> {
        stext
            .lines()
            .flat_map(|l| l.chars.iter())
            .map(|c| (c.c, c.char_flags))
            .collect()
    }

    /// A document with two Type1 fonts, `F1` and `F2`.
    fn two_fonts(content: &str) -> Stext {
        let mut doc = Document::new();
        let stream = Stream::new(Dictionary::new(), content.as_bytes().to_vec());
        let content_id = doc.add_object(stream);
        let mut fonts = Dictionary::new();
        for name in [b"F1", b"F2"] {
            let mut font = Dictionary::new();
            font.set(b"Type", Object::Name(b"Font".to_vec()));
            font.set(b"Subtype", Object::Name(b"Type1".to_vec()));
            font.set(b"BaseFont", Object::Name(b"Helvetica".to_vec()));
            let id = doc.add_object(font);
            fonts.set(name, Object::Reference(id));
        }
        let mut resources = Dictionary::new();
        resources.set(b"Font", Object::Dictionary(fonts));
        let resources_id = doc.add_object(resources);
        let mut page = Dictionary::new();
        page.set(
            b"MediaBox",
            Object::Array(vec![
                Object::Integer(0),
                Object::Integer(0),
                Object::Integer(612),
                Object::Integer(792),
            ]),
        );
        page.set(b"Contents", Object::Reference(content_id));
        page.set(b"Resources", Object::Reference(resources_id));
        let page_id = doc.add_object(page);
        let obj = doc.get_object(page_id).expect("page object");
        let page = obj.as_dict().expect("page dict");
        extract_text(&doc, page).expect("extract")
    }

    /// `Tf` only swaps the font: `pdf_run_Tf` never flushes, so the characters
    /// buffered before it survive.
    ///
    /// `Back - Revisión de mensajes.pdf` switches font on nearly every glyph,
    /// and clearing the buffer at `Tf` dropped 4430 of its 4430 characters.
    #[test]
    fn a_font_switch_keeps_the_buffered_characters() {
        let stext = two_fonts("BT /F1 12 Tf 72 720 Td (He) Tj /F2 12 Tf 100 720 Td (llo) Tj ET");
        let text: String = chars(&stext).iter().map(|(c, _)| *c).collect();
        assert_eq!(text, "Hello");
    }

    /// A `TJ` whose array the tokenizer flattened into the operand list must
    /// still show every string: `arando-circulos-confianza.pdf` draws all its
    /// text that way, and reading only `operands[0]` lost it.
    #[test]
    fn a_flattened_show_text_array_still_shows_every_string() {
        let stext = extract("BT /F1 12 Tf 72 720 Td [(He) -12 (llo)] TJ ET");
        let chars = chars(&stext);
        let text: String = chars.iter().map(|(c, _)| *c).collect();
        assert_eq!(text, "Hello");
    }

    #[test]
    fn mode_zero_text_is_filled() {
        let stext = extract("BT /F1 12 Tf 72 720 Td (Hello) Tj ET");
        let chars = chars(&stext);
        let text: String = chars.iter().map(|(c, _)| *c).collect();
        assert_eq!(text, "Hello");
        for (_, flags) in &chars {
            assert!(flags & 16 != 0, "mode 0 must mark FILLED");
        }
    }

    /// El texto de un Form XObject escrito como stream se extrae.
    ///
    /// `stream_ops` sólo leía la forma con `/Contents` en el dict, así que un Form
    /// XObject normal se saltaba entero. En el RISE eso dejaba fuera el encabezado de
    /// siete páginas, que vivía sólo dentro del Form.
    #[test]
    fn a_form_xobject_written_as_a_stream_is_walked() {
        let stext = form_xobject("q /Seal Do Q", "BT /F1 12 Tf 72 720 Td (SELLO) Tj ET");
        let text: String = chars(&stext).iter().map(|(c, _)| *c).collect();
        assert_eq!(text, "SELLO", "el texto del Form desaparecía");
    }

    #[test]
    fn mode_three_text_is_invisible() {
        let stext = extract("BT /F1 12 Tf 3 Tr 72 720 Td (Hello) Tj ET");
        let chars = chars(&stext);
        let text: String = chars.iter().map(|(c, _)| *c).collect();
        assert_eq!(text, "Hello");
        for (_, flags) in &chars {
            assert_eq!(*flags, 0, "mode 3 must mark no pass");
        }
    }

    #[test]
    fn mode_two_text_is_filled_and_stroked() {
        let stext = extract("BT /F1 12 Tf 2 Tr 72 720 Td (Hello) Tj ET");
        let chars = chars(&stext);
        let text: String = chars.iter().map(|(c, _)| *c).collect();
        assert_eq!(text, "Hello", "fill and stroke must merge into one char");
        for (_, flags) in &chars {
            assert!(
                flags & 16 != 0 && flags & 32 != 0,
                "mode 2 must merge FILLED|STROKED"
            );
        }
    }

    #[test]
    fn mode_four_text_is_clipped() {
        let stext = extract("BT /F1 12 Tf 4 Tr 72 720 Td (Hello) Tj ET");
        let chars = chars(&stext);
        let text: String = chars.iter().map(|(c, _)| *c).collect();
        assert_eq!(text, "Hello", "fill and clip must merge into one char");
        for (_, flags) in &chars {
            assert!(flags & 64 != 0, "mode 4 must mark CLIPPED");
        }
    }

    #[test]
    fn every_space_like_code_becomes_a_plain_space() {
        // The rag pipeline never sets FZ_STEXT_PRESERVE_WHITESPACE, so the
        // whitespace switch in fz_add_stext_char applies to every char.
        for c in [
            '\t', ' ', '\u{a0}', '\u{1680}', '\u{180e}', '\u{2000}', '\u{2009}', '\u{200a}',
            '\u{202f}', '\u{205f}', '\u{3000}',
        ] {
            assert_eq!(normalize_ws(c), ' ', "{c:?} must become a space");
        }
        assert_eq!(normalize_ws('x'), 'x');
        assert_eq!(
            normalize_ws('\u{200b}'),
            '\u{200b}',
            "zero-width space is not a space"
        );
    }
}
