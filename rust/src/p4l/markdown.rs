//! The markdown rendering of `pymupdf4llm/helpers/pymupdf_rag.py`: header
//! prefixes and hyperlinks, the two pieces `write_text` needs before it can
//! turn a line into markdown.

use super::font::{
    FZ_STEXT_BOLD, FZ_STEXT_HIGHLIGHT, FZ_STEXT_STRIKEOUT, FZ_STEXT_UNDERLINE, TEXT_FONT_BOLD,
    TEXT_FONT_ITALIC, TEXT_FONT_MONOSPACED, TEXT_FONT_SUPERSCRIPT,
};
use super::headers::{py_round, IdentifyHeaders};
use super::lines::get_raw_lines;
use super::rect::{are_disjoint, Rect};
use super::span::{Block, Span};
use super::table::Table;
use super::utils::{is_ocr_text, is_white, startswith_bullet, strip};

/// One page link, as `page.get_links()` reports it.
pub use super::links::Link;

/// `max_header_id`: the `#`*n*` ` prefix shared by the spans of one line.
///
/// Every span reports its own header level; the line takes the shallowest one
/// it contains, so a line mixing a `#` and a `##` renders as a `#`.
/// The first `n` characters of a string, for debug output.
fn head(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

pub fn max_header_id(hdr: &IdentifyHeaders, spans: &[Span]) -> String {
    let mut ids: Vec<usize> = spans
        .iter()
        .filter_map(|s| {
            let l = hdr.get_header_id(s.size).chars().count();
            (l > 0).then_some(l)
        })
        .collect();
    ids.sort_unstable();
    ids.dedup();
    let first = match ids.first() {
        Some(f) if *f > 0 => *f,
        _ => return String::new(),
    };
    format!("{}{} ", "#".repeat(first - 1), "")
}

/// `resolve_links`: the markdown link covering a span, if any link's hot area
/// middle falls inside it.
pub fn resolve_links(links: &[Link], span: &Span) -> Option<String> {
    let mut uri = super::links::uri_at(links, span.bbox)?;
    if std::env::var_os("PDF_TO_MD_RAG_LINKS").is_some() {
        eprintln!("    hit {:?} {:?}", span.bbox, uri);
    }
    // Escape the characters that would break the generated markdown.
    // Python's `hex(ord(c))` keeps the `0x` prefix.
    for (c, escaped) in [("(", "%0x28"), (")", "%0x29"), ("\n", "%0xa")] {
        uri = uri.replace(c, escaped);
    }
    Some(format!("[{}]({})", strip(&span.text), uri))
}

/// The per-page state `write_text` reads and updates: the page geometry, the
/// objects found on it, and the objects already written out.
pub struct Parms<'a> {
    /// The area to render, margins included.
    pub clip: Rect,
    /// The page's URI links.
    pub links: &'a [Link],
    /// The header levels of the whole document.
    pub hdr: &'a IdentifyHeaders,
    /// Every block of the page, as `get_raw_lines` consumes them.
    pub blocks: &'a [Block],
    /// The detected tables, in `tab_rects` order.
    pub tabs: &'a [Table],
    /// The bounding box of every table.
    pub tab_rects: Vec<Rect>,
    /// The tables already written out.
    pub written_tables: Vec<usize>,
    /// The bounding box of every image and graphic.
    pub img_rects: Vec<Rect>,
    /// The images already written out.
    pub written_images: Vec<usize>,
    /// Every line rectangle seen so far, which the line break rules read.
    pub line_rects: Vec<Rect>,
    /// Whether invisible text counts, i.e. the page is an OCR layer.
    pub accept_invisible: bool,
    /// Whether monospaced lines become code blocks.
    pub ignore_code: bool,
    /// Whether table cells are recorded as line rectangles.
    pub extract_words: bool,
}

/// The objects `write_text` emits itself: a table's markdown and a saved image.
pub trait Objects {
    /// `_table_string(parms, i, table_output)`.
    fn table_string(&mut self, p: &Parms, i: usize) -> String {
        table_string(p, i)
    }
    /// `save_image`: the path of the written file, empty when nothing was.
    fn save_image(&mut self, p: &Parms, i: usize) -> String;
}

/// `_table_string`: table `i` as GitHub markdown. The rag path never asks for
/// HTML, so `html_tables` is not carried around.
pub fn table_string(p: &Parms, i: usize) -> String {
    p.tabs[i].to_markdown(p.blocks, false, true)
}

/// `GRAPHICS_TEXT`: the markdown of a written image file.
fn graphics_text(path: &str) -> String {
    format!("\n![]({})\n", path)
}

/// The cells of one table, the way `extract_words` records them.
fn table_cells(p: &Parms, i: usize) -> Vec<Rect> {
    let tab = &p.tabs[i];
    let mut cells: Vec<Rect> = tab.header.cells.iter().flatten().copied().collect();
    for row in &tab.rows {
        cells.extend(row.cells.iter().flatten().copied());
    }
    cells.sort_by(|a, b| a.3.partial_cmp(&b.3).unwrap().then(a.0.partial_cmp(&b.0).unwrap()));
    cells.dedup();
    cells
}

/// `write_text`: the markdown of every line inside `clip`.
///
/// Tables and images sitting above a line are written out just before that
/// line, which is what keeps the document order intact.
pub fn write_text(
    p: &mut Parms,
    clip: Rect,
    tables: bool,
    images: bool,
    force_text: bool,
    objs: &mut dyn Objects,
) -> String {
    let mut nlines = get_raw_lines(p.blocks, clip, 3.0, !p.accept_invisible);
    nlines.retain(|l| p.tab_rects.iter().all(|r| are_disjoint(l.rect, *r)));
    p.line_rects.extend(nlines.iter().map(|l| l.rect));
    if std::env::var_os("PDF_TO_MD_RAG_LINES").is_some() {
        for l in &nlines {
            let text: Vec<String> = l
                .spans
                .iter()
                .map(|s| format!("b{}l{}{:04x} {:?}", s.block, s.line, s.char_flags, head(&s.text, 20)))
                .collect();
            eprintln!("  line {:?} {}", l.rect, text.join(" | "));
        }
    }

    let mut out = String::new();
    let mut prev_lrect: Option<Rect> = None;
    let mut prev_bno: Option<usize> = None;
    let mut code = false;
    let mut prev_hdr: Option<String> = None;

    for l in &nlines {
        let lrect = l.rect;
        let height = lrect.3 - lrect.1;
        let spans = &l.spans;

        // A table or an image may sit inside the text block: skip it.
        if !p.img_rects.iter().all(|r| are_disjoint(lrect, *r)) {
            continue;
        }

        // Pick up the tables above this line.
        if tables {
            let candidates: Vec<usize> = (0..p.tab_rects.len())
                .filter(|i| {
                    let t = p.tab_rects[*i];
                    t.3 <= lrect.1
                        && !p.written_tables.contains(i)
                        && (lrect.0 <= t.0 && t.0 < lrect.2
                            || lrect.0 < t.2 && t.2 <= lrect.2
                            || t.0 <= lrect.0 && lrect.0 < lrect.2 && lrect.2 <= t.2)
                })
                .collect();
            for i in candidates {
                let md = objs.table_string(p, i);
                out += &format!("\n{}\n", md);
                if p.extract_words {
                    p.line_rects.extend(table_cells(p, i));
                }
                p.written_tables.push(i);
                prev_hdr = None;
            }
        }

        // Pick up the images and graphics above this line.
        if images {
            for i in 0..p.img_rects.len() {
                if p.written_images.contains(&i) {
                    continue;
                }
                let r = p.img_rects[i];
                let above = r.1.max(lrect.1) < r.3.min(lrect.3);
                let beside = lrect.0 <= r.0 && r.0 < lrect.2
                    || lrect.0 < r.2 && r.2 <= lrect.2
                    || r.0 <= lrect.0 && lrect.0 < lrect.2 && lrect.2 <= r.2;
                if !above || !beside {
                    continue;
                }
                let pathname = objs.save_image(p, i);
                if !pathname.is_empty() {
                    out += &graphics_text(&pathname);
                }
                if force_text {
                    let img_txt = write_text(p, r, false, false, true, objs);
                    if !is_white(&img_txt) {
                        out += &img_txt;
                    }
                }
                p.written_images.push(i);
                prev_hdr = None;
            }
        }

        p.line_rects.push(lrect);
        // The line sits far below the previous one: break the paragraph.
        if p.line_rects.len() > 1 {
            let before = p.line_rects[p.line_rects.len() - 2];
            if lrect.3 - before.3 > height * 1.5 {
                out += "\n";
            }
        }
        let text = spans
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let text = strip(&text).to_string();

        let all_strikeout = spans
            .iter()
            .all(|s| s.char_flags & FZ_STEXT_STRIKEOUT != 0);
        let all_italic = spans.iter().all(|s| s.flags & TEXT_FONT_ITALIC != 0);
        let all_bold = spans.iter().all(|s| {
            s.flags & TEXT_FONT_BOLD != 0 || s.char_flags & FZ_STEXT_BOLD != 0
        });
        let all_mono = spans.iter().all(|s| s.flags & TEXT_FONT_MONOSPACED != 0);

        let hdr_string = max_header_id(p.hdr, spans);
        if !hdr_string.is_empty() {
            let mut t = text.clone();
            if all_mono {
                t = format!("`{}`", t);
            }
            if all_italic {
                t = format!("_{}_", t);
            }
            if all_bold {
                t = format!("**{}**", t);
            }
            if all_strikeout {
                t = format!("~~{}~~", t);
            }
            if prev_hdr.as_deref() != Some(hdr_string.as_str()) {
                out += &hdr_string;
                out += &t;
                out += "\n";
            } else {
                // The header text broke over several lines: join them.
                while out.ends_with('\n') {
                    out.pop();
                }
                out += &format!(" {}\n", t);
            }
            prev_hdr = Some(hdr_string);
            continue;
        }
        prev_hdr = Some(hdr_string.clone());

        // Start or extend a code block.
        if all_mono && !p.ignore_code {
            if !code {
                out += "```\n";
                code = true;
            }
            // The distance from the left edge, assuming a 0.5*size wide glyph.
            let delta = (lrect.0 - clip.0) / (spans[0].size as f64 * 0.5);
            let indent = " ".repeat((delta as i64).max(0) as usize);
            out += &indent;
            out += &text;
            out += "\n";
            continue;
        }
        if code && !all_mono {
            out += "```\n";
            code = false;
        }

        let span0 = &spans[0];
        if prev_bno != Some(span0.block) {
            out += "\n";
            prev_bno = Some(span0.block);
        }

        let far = prev_lrect
            .map(|pl| lrect.3 - pl.3 > height * 1.5)
            .unwrap_or(false);
        if far
            || span0.text.starts_with('[')
            || startswith_bullet(&span0.text)
            || span0.flags & TEXT_FONT_SUPERSCRIPT != 0
        {
            out += "\n";
        }
        prev_lrect = Some(lrect);

        if code {
            out += "```\n";
            code = false;
        }

        for s in spans {
            let superscript = s.flags & TEXT_FONT_SUPERSCRIPT != 0;
            let mono = s.flags & TEXT_FONT_MONOSPACED != 0 && !is_ocr_text(s);
            let bold = s.flags & TEXT_FONT_BOLD != 0 || s.char_flags & FZ_STEXT_BOLD != 0;
            let italic = s.flags & TEXT_FONT_ITALIC != 0;
            let strikeout = s.char_flags & FZ_STEXT_STRIKEOUT != 0;
            let underline = s.char_flags & FZ_STEXT_UNDERLINE != 0;
            if std::env::var_os("PDF_TO_MD_RAG_STYLES").is_some() {
                eprintln!(
                    "    span {:?} char_flags={:04x} flags={:04x}",
                    head(&s.text, 12), s.char_flags, s.flags
                );
            }
            let highlight = s.char_flags & FZ_STEXT_HIGHLIGHT != 0;

            let mut prefix = String::new();
            let mut suffix = Vec::new();
            if superscript {
                prefix += "<sup>";
                suffix.push("</sup>");
            }
            if bold {
                prefix += "**";
                suffix.push("**");
            }
            if italic {
                prefix += "_";
                suffix.push("_");
            }
            if strikeout {
                prefix += "~~";
                suffix.push("~~");
            }
            if underline {
                prefix += "<u>";
                suffix.push("</u>");
            }
            if highlight {
                prefix += "<mark>";
                suffix.push("</mark>");
            }
            if mono {
                prefix += "`";
                suffix.push("`");
            }
            suffix.reverse();
            let suffix: String = suffix.concat();

            let body = match resolve_links(p.links, s) {
                Some(t) => t,
                None => strip(&s.text).to_string(),
            };
            let mut text = format!("{}{}{}{} ", &hdr_string, prefix, body, suffix);

            if startswith_bullet(&text) {
                let chars: Vec<char> = text.chars().collect();
                let mut t = format!("- {}", chars[1..].iter().collect::<String>());
                t = t.replace("  ", " ");
                let dist = span0.bbox.0 - clip.0;
                let mut cwidth = (span0.bbox.2 - span0.bbox.0) / span0.text.chars().count() as f64;
                if cwidth == 0.0 {
                    cwidth = span0.size as f64 * 0.5;
                }
                let n = py_round(dist / cwidth).max(0);
                text = format!("{}{}", " ".repeat(n as usize), t);
            }
            out += &text;
        }
        if !code {
            out += "\n";
        }
    }

    out += "\n";
    if code {
        out += "```\n";
    }
    out += "\n\n";
    let out = out
        .replace(" \n", "\n")
        .replace("  ", " ")
        .replace("\n\n\n", "\n\n");
    if std::env::var_os("PDF_TO_MD_RAG_OUT").is_some() {
        let head = out.len().min(60);
        let tail_at = out.len().saturating_sub(60);
        eprintln!(
            "  out={:?} .. {:?} lines={}",
            &out[..head],
            &out[tail_at..],
            out.lines().count()
        );
    }
    out
}

/// `output_tables`: the markdown of every table above `text_rect`, or of every
/// remaining table when there is no text rect.
pub fn output_tables(
    p: &mut Parms,
    text_rect: Option<Rect>,
    objs: &mut dyn Objects,
) -> String {
    let mut this_md = String::new();
    let candidates: Vec<(usize, Rect)> = match text_rect {
        // Above the text block, top to bottom then left to right.
        Some(tr) => {
            let mut c: Vec<(usize, Rect)> = p
                .tab_rects
                .iter()
                .enumerate()
                .filter(|(_, r)| r.3 <= tr.1)
                .map(|(i, r)| (i, *r))
                .collect();
            c.sort_by(|a, b| {
                a.1
                    .3
                    .partial_cmp(&b.1 .3)
                    .unwrap()
                    .then(a.1 .0.partial_cmp(&b.1 .0).unwrap())
            });
            c
        }
        // Every remaining table, in detection order.
        None => p.tab_rects.iter().enumerate().map(|(i, r)| (i, *r)).collect(),
    };

    for (i, _) in candidates {
        if p.written_tables.contains(&i) {
            continue;
        }
        let md = objs.table_string(p, i);
        this_md += &format!("{}\n", md);
        if p.extract_words {
            p.line_rects.extend(table_cells(p, i));
        }
        p.written_tables.push(i);
    }
    this_md
}

/// `output_images`: every image above `text_rect`, or every remaining image
/// when there is no text rect.
pub fn output_images(
    p: &mut Parms,
    text_rect: Option<Rect>,
    force_text: bool,
    objs: &mut dyn Objects,
) -> String {
    if p.img_rects.is_empty() {
        return String::new();
    }
    let mut this_md = String::new();
    let candidates: Vec<usize> = match text_rect {
        Some(tr) => (0..p.img_rects.len())
            .filter(|i| {
                let r = p.img_rects[*i];
                // The image sits above the text block and overlaps it sideways.
                r.1 <= tr.1 && !(r.0 >= tr.2 || r.2 <= tr.0)
            })
            .collect(),
        None => (0..p.img_rects.len()).collect(),
    };

    for i in candidates {
        if p.written_images.contains(&i) {
            continue;
        }
        let r = p.img_rects[i];
        let pathname = objs.save_image(p, i);
        p.written_images.push(i);
        if !pathname.is_empty() {
            this_md += &graphics_text(&pathname);
        }
        if force_text {
            let img_txt = write_text(p, r, false, false, true, objs);
            if !is_white(&img_txt) {
                this_md += &img_txt;
            }
        }
    }
    this_md
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::headers::IdentifyHeaders;

    fn span(size: f32, text: &str, bbox: Rect) -> Span {
        Span {
            text: text.into(),
            chars: vec![],
            bbox,
            origin: (bbox.0, bbox.3),
            size,
            flags: 0,
            char_flags: 0,
            font: "F".into(),
            color: 0,
            alpha: 255,
            ascender: 0.8,
            descender: -0.2,
            line: 0,
            block: 0,
            dir: (1.0, 0.0),
        }
    }

    /// A header set where 20 is level 1 and 30 is level 2.
    fn hdr() -> IdentifyHeaders {
        let sizes: std::collections::HashMap<i32, i32> = [
            (12, 100),
            (20, 40),
            (30, 10),
        ]
        .into_iter()
        .collect();
        IdentifyHeaders::from_fontsizes(&sizes, 15.0, 3)
    }

    #[test]
    fn a_line_takes_the_shallowest_header_of_its_spans() {
        let h = hdr();
        let spans = vec![
            span(20.0, "Title", (0.0, 0.0, 50.0, 20.0)),
            span(30.0, "Sub", (0.0, 0.0, 50.0, 20.0)),
        ];
        assert_eq!(max_header_id(&h, &spans), "# ");
    }

    #[test]
    fn body_text_has_no_header() {
        let h = hdr();
        let spans = vec![span(12.0, "Body", (0.0, 0.0, 50.0, 12.0))];
        assert_eq!(max_header_id(&h, &spans), "");
        assert_eq!(max_header_id(&h, &[]), "");
    }

    #[test]
    fn the_largest_font_is_the_shallowest_header() {
        // 30 is the largest header size, so it is level 1; 20 is level 2.
        let h = hdr();
        let spans = vec![span(20.0, "Sub", (0.0, 0.0, 50.0, 20.0))];
        assert_eq!(max_header_id(&h, &spans), "## ");
    }

    /// A span with every attribute a line rule reads.
    fn styled(
        text: &str,
        bbox: Rect,
        flags: u32,
        char_flags: u32,
        size: f32,
        font: &str,
    ) -> Span {
        Span {
            text: text.into(),
            chars: vec![],
            bbox,
            origin: (bbox.0, bbox.3),
            size,
            flags,
            char_flags,
            font: font.into(),
            color: 0,
            alpha: 255,
            ascender: 0.8,
            descender: -0.2,
            line: 0,
            block: 0,
            dir: (1.0, 0.0),
        }
    }

    /// One block holding one line, so a test controls the line geometry.
    fn block_of(y0: f64, y1: f64, spans: Vec<Span>) -> Block {
        let bbox = (0.0, y0, 100.0, y1);
        Block {
            bbox,
            lines: vec![super::super::span::Line {
                bbox,
                dir: (1.0, 0.0),
                wmode: 0,
                spans,
            }],
        }
    }

    /// A page state with no objects on it.
    fn ctx<'a>(blocks: &'a [Block], hdr: &'a IdentifyHeaders) -> Parms<'a> {
        Parms {
            clip: (0.0, 0.0, 612.0, 792.0),
            links: &[],
            hdr,
            blocks,
            tabs: &[],
            tab_rects: vec![],
            written_tables: vec![],
            img_rects: vec![],
            written_images: vec![],
            line_rects: vec![],
            accept_invisible: true,
            ignore_code: false,
            extract_words: false,
        }
    }

    /// Emits a stand-in for every table and image.
    struct Fake;

    impl Objects for Fake {
        fn table_string(&mut self, _: &Parms, i: usize) -> String {
            format!("T{}", i)
        }
        fn save_image(&mut self, _: &Parms, i: usize) -> String {
            format!("i{}.png", i)
        }
    }

    /// A body-only header set: nothing is a header.
    fn plain_hdr() -> IdentifyHeaders {
        let sizes: std::collections::HashMap<i32, i32> = [(12, 100)].into_iter().collect();
        IdentifyHeaders::from_fontsizes(&sizes, 11.0, 3)
    }

    #[test]
    fn a_plain_line_is_wrapped_in_blank_lines() {
        let hdr = plain_hdr();
        let blocks = vec![block_of(
            0.0,
            10.0,
            vec![styled("Hello", (0.0, 0.0, 30.0, 10.0), 0, 0, 12.0, "F")],
        )];
        let mut p = ctx(&blocks, &hdr);
        let mut fake = Fake;
        assert_eq!(
            write_text(&mut p, (0.0, 0.0, 612.0, 792.0), true, true, true, &mut fake),
            "\nHello\n\n\n"
        );
    }

    #[test]
    fn a_far_apart_line_breaks_the_paragraph() {
        let hdr = plain_hdr();
        let blocks = vec![Block {
            bbox: (0.0, 0.0, 100.0, 110.0),
            lines: vec![
                super::super::span::Line {
                    bbox: (0.0, 0.0, 100.0, 10.0),
                    dir: (1.0, 0.0),
                    wmode: 0,
                    spans: vec![styled("Hello", (0.0, 0.0, 30.0, 10.0), 0, 0, 12.0, "F")],
                },
                super::super::span::Line {
                    bbox: (0.0, 100.0, 100.0, 110.0),
                    dir: (1.0, 0.0),
                    wmode: 0,
                    spans: vec![styled("World", (0.0, 100.0, 30.0, 110.0), 0, 0, 12.0, "F")],
                },
            ],
        }];
        let mut p = ctx(&blocks, &hdr);
        let mut fake = Fake;
        assert_eq!(
            write_text(&mut p, (0.0, 0.0, 612.0, 792.0), true, true, true, &mut fake),
            "\nHello\n\nWorld\n\n\n"
        );
    }

    #[test]
    fn a_monospaced_line_becomes_a_code_block() {
        let hdr = plain_hdr();
        let mono = TEXT_FONT_MONOSPACED;
        let blocks = vec![block_of(
            0.0,
            10.0,
            vec![styled("code text", (20.0, 0.0, 60.0, 10.0), mono, 0, 10.0, "F")],
        )];
        let mut p = ctx(&blocks, &hdr);
        let mut fake = Fake;
        assert_eq!(
            write_text(&mut p, (0.0, 0.0, 612.0, 792.0), true, true, true, &mut fake),
            "```\n  code text\n\n```\n\n"
        );
    }

    #[test]
    fn a_header_line_is_prefixed_and_kept_apart() {
        let sizes: std::collections::HashMap<i32, i32> =
            [(12, 100), (20, 40)].into_iter().collect();
        let hdr = IdentifyHeaders::from_fontsizes(&sizes, 15.0, 3);
        let blocks = vec![block_of(
            0.0,
            20.0,
            vec![styled("Title", (0.0, 0.0, 50.0, 20.0), 0, 0, 20.0, "F")],
        )];
        let mut p = ctx(&blocks, &hdr);
        let mut fake = Fake;
        assert_eq!(
            write_text(&mut p, (0.0, 0.0, 612.0, 792.0), true, true, true, &mut fake),
            "# Title\n\n\n"
        );
    }

    #[test]
    fn a_bold_italic_span_closes_the_styles_in_reverse() {
        let hdr = plain_hdr();
        let flags = TEXT_FONT_BOLD | TEXT_FONT_ITALIC;
        let blocks = vec![block_of(
            0.0,
            10.0,
            vec![styled("Hello", (0.0, 0.0, 30.0, 10.0), flags, 0, 12.0, "F")],
        )];
        let mut p = ctx(&blocks, &hdr);
        let mut fake = Fake;
        // The suffixes close in the opposite order they were opened.
        assert_eq!(
            write_text(&mut p, (0.0, 0.0, 612.0, 792.0), true, true, true, &mut fake),
            "\n**_Hello_**\n\n\n"
        );
    }

    #[test]
    fn a_bullet_line_is_indented_to_its_character() {
        let hdr = plain_hdr();
        let blocks = vec![block_of(
            0.0,
            10.0,
            vec![styled("- item", (20.0, 0.0, 40.0, 10.0), 0, 0, 10.0, "F")],
        )];
        let mut p = ctx(&blocks, &hdr);
        let mut fake = Fake;
        assert_eq!(
            write_text(&mut p, (0.0, 0.0, 612.0, 792.0), true, true, true, &mut fake),
            "\n\n   - item\n\n\n"
        );
    }

    #[test]
    fn a_table_above_a_line_is_written_before_it() {
        let hdr = plain_hdr();
        let blocks = vec![block_of(
            100.0,
            110.0,
            vec![styled("Hello", (0.0, 100.0, 30.0, 110.0), 0, 0, 12.0, "F")],
        )];
        let mut p = ctx(&blocks, &hdr);
        p.tab_rects = vec![(0.0, 0.0, 50.0, 10.0)];
        let mut fake = Fake;
        assert_eq!(
            write_text(&mut p, (0.0, 0.0, 612.0, 792.0), true, true, true, &mut fake),
            "\nT0\n\nHello\n\n\n"
        );
        assert_eq!(p.written_tables, vec![0]);
    }

    /// Uses the default `table_string` of the trait.
    struct Real;

    impl Objects for Real {
        fn save_image(&mut self, _: &Parms, _: usize) -> String {
            String::new()
        }
    }

    fn table_of(names: Vec<&str>, cells: Vec<Rect>) -> super::super::table::Table {
        super::super::table::Table::new(
            &cells,
            super::super::table::TableHeader {
                bbox: (0.0, 0.0, 0.0, 0.0),
                cells: vec![],
                names: names.into_iter().map(String::from).collect(),
                external: true,
            },
        )
    }

    #[test]
    fn table_string_renders_the_named_table() {
        let hdr = plain_hdr();
        let blocks: Vec<Block> = vec![];
        let tabs = vec![
            table_of(vec!["a", "b"], vec![(0.0, 0.0, 50.0, 10.0), (50.0, 0.0, 100.0, 10.0)]),
            table_of(
                vec!["c", "d", "e"],
                vec![
                    (0.0, 0.0, 30.0, 10.0),
                    (30.0, 0.0, 60.0, 10.0),
                    (60.0, 0.0, 90.0, 10.0),
                ],
            ),
        ];
        let mut p = ctx(&blocks, &hdr);
        p.tabs = &tabs;
        let mut real = Real;
        assert!(real.table_string(&p, 0).starts_with("|a|b|\n|---|---|\n"));
        assert!(real.table_string(&p, 1).starts_with("|c|d|e|\n|---|---|---|\n"));
    }

    #[test]
    fn output_tables_takes_the_ones_above_and_sorts_them() {
        let hdr = plain_hdr();
        let blocks: Vec<Block> = vec![];
        let mut p = ctx(&blocks, &hdr);
        p.tab_rects = vec![(0.0, 100.0, 50.0, 110.0), (0.0, 0.0, 50.0, 10.0)];
        let mut fake = Fake;
        assert_eq!(
            output_tables(&mut p, Some((0.0, 200.0, 612.0, 792.0)), &mut fake),
            "T1\nT0\n"
        );
        assert_eq!(p.written_tables, vec![1, 0]);
    }

    #[test]
    fn output_tables_without_a_text_rect_takes_every_table() {
        let hdr = plain_hdr();
        let blocks: Vec<Block> = vec![];
        let mut p = ctx(&blocks, &hdr);
        p.tab_rects = vec![(0.0, 100.0, 50.0, 110.0), (0.0, 0.0, 50.0, 10.0)];
        let mut fake = Fake;
        assert_eq!(output_tables(&mut p, None, &mut fake), "T0\nT1\n");
    }

    #[test]
    fn output_images_takes_the_ones_above_and_beside() {
        let hdr = plain_hdr();
        let blocks: Vec<Block> = vec![];
        let mut p = ctx(&blocks, &hdr);
        p.img_rects = vec![(0.0, 0.0, 50.0, 20.0), (0.0, 300.0, 50.0, 320.0)];
        let mut fake = Fake;
        // Only the image above y=20 qualifies; the lower one is still there.
        assert_eq!(
            output_images(&mut p, Some((0.0, 20.0, 612.0, 792.0)), false, &mut fake),
            "\n![](i0.png)\n"
        );
        assert_eq!(p.written_images, vec![0]);
    }

    #[test]
    fn output_images_without_a_text_rect_takes_every_image() {
        let hdr = plain_hdr();
        let blocks: Vec<Block> = vec![];
        let mut p = ctx(&blocks, &hdr);
        p.img_rects = vec![(0.0, 0.0, 50.0, 20.0), (700.0, 0.0, 750.0, 20.0)];
        let mut fake = Fake;
        assert_eq!(
            output_images(&mut p, None, false, &mut fake),
            "\n![](i0.png)\n\n![](i1.png)\n"
        );
        assert_eq!(p.written_images, vec![0, 1]);
    }

    #[test]
    fn a_line_inside_an_image_is_left_to_output_images() {
        // The image branch of `write_text` needs a rect that both overlaps the
        // line and is disjoint from it, which no rect can be: `output_images`
        // writes those, so the line here is simply skipped.
        let hdr = plain_hdr();
        let blocks = vec![block_of(
            0.0,
            10.0,
            vec![styled("caption", (0.0, 0.0, 30.0, 10.0), 0, 0, 12.0, "F")],
        )];
        let mut p = ctx(&blocks, &hdr);
        p.img_rects = vec![(0.0, 0.0, 50.0, 20.0)];
        let mut fake = Fake;
        assert_eq!(
            write_text(&mut p, (0.0, 0.0, 612.0, 792.0), true, true, true, &mut fake),
            "\n\n"
        );
        assert!(p.written_images.is_empty());
    }

    #[test]
    fn a_link_covers_a_span_whose_middle_it_reaches() {
        let links = vec![Link {
            from: (10.0, 10.0, 20.0, 20.0),
            uri: "https://ex.am/a(b)".into(),
        }];
        let inside = span(12.0, "text", (0.0, 0.0, 50.0, 20.0));
        assert_eq!(
            resolve_links(&links, &inside),
            Some("[text](https://ex.am/a%0x28b%0x29)".into())
        );

        // The hot area sits below the span: no link.
        let below = span(12.0, "text", (0.0, 0.0, 50.0, 5.0));
        assert_eq!(resolve_links(&links, &below), None);
    }
}
/// El Markdown GitHub de una tabla del IR.
///
/// Consume `ir::Block::Table` tal cual lo emite `engine::extract`, sin volver
/// a leer la página: el texto de las celdas ya viene extraído. Reproduce las
/// reglas de `Table::to_markdown` — nombre vacío `Col{n}`, saltos de línea
/// como `<br>`, la primera fila omitida cuando la cabecera es interna y la
/// salida terminada en `\n\n`.
pub fn ir_table_markdown(table: &crate::ir::Table) -> String {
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

#[cfg(test)]
mod ir_table_tests {
    use super::ir_table_markdown;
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
            ir_table_markdown(&table),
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
            ir_table_markdown(&table),
            "|Cabecera|Otra|\n|---|---|\n|uno|dos|\n\n"
        );
    }

    #[test]
    fn a_line_break_inside_a_cell_becomes_a_br() {
        let table = Table {
            rows: vec![vec![cell("a"), cell("b")], vec![cell("x\ny"), cell("z")]],
            header: Some(0),
        };
        assert!(ir_table_markdown(&table).contains("|x<br>y|z|"));
    }

    #[test]
    fn a_table_without_columns_renders_as_nothing() {
        let table = Table { rows: vec![], header: Some(0) };
        assert_eq!(ir_table_markdown(&table), "");
    }
}
