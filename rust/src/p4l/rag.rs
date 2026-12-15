//! Port of `pymupdf4llm.to_markdown`, the rag path.
//!
//! The Python library asks MuPDF for a page's text, its vector graphics and
//! its tables, then walks the text rectangles emitting markdown. This module
//! wires the stages already ported in `super::*` into that walk; every helper
//! keeps the name of the Python function it reproduces.

use anyhow::Result;
use unicode_normalization::UnicodeNormalization;
use lopdf::{Dictionary, Document, ObjectId};

use super::columns::{Drawing as ColumnDrawing, Page};
use super::styles::pack;
use super::drawings::{Drawing, Kind, cluster_drawings, is_significant};
use super::finder::{Settings, find_tables};
use super::headers::IdentifyHeaders;
use super::markdown::{Objects, Parms, output_images, output_tables, write_text};
use super::page::run_page;
use super::rect::{
    Rect, are_disjoint, contains, intersect, intersects, join, refine_boxes,
};
use super::span::{self, Block, Span};
use super::table::{CharInfo, Table, TableHeader};
use super::text::Char;
use super::words::make_chars;

/// The defaults `pdf_to_md.cli.convert_with_pymupdf4llm` relies on.
pub struct Options {
    /// Append `--- end of page=N ---` after every page.
    pub page_separators: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            page_separators: true,
        }
    }
}

/// One page's extraction, kept between the two passes.
struct PageData {
    /// The page's text blocks, in MuPDF's own order.
    raw: Vec<super::text::Block>,
    /// The same blocks, regrouped the way pymupdf reports them.
    blocks: Vec<Block>,
    /// The page's characters, as `make_chars` records them.
    chars: Vec<CharInfo>,
    /// The page's raw characters, which the table code reads.
    text: Vec<Char>,
    /// The page's vector graphics.
    drawings: Vec<Drawing>,
}

/// `to_markdown(doc)`: the markdown of every page, in order.
pub fn to_markdown(doc: &Document, opts: &Options) -> Result<String> {
    let pages = doc.get_pages();
    let ids: Vec<ObjectId> = pages.values().copied().collect();

    // `IdentifyHeaders(doc)` scans every page before the first one is written.
    let mut spans: Vec<Span> = Vec::new();
    if std::env::var_os("PDF_TO_MD_RAG_PAGES").is_some() {
        eprintln!("  ids={:?}", ids);
    }
    for id in &ids {
        let page = page_dict(doc, *id)?;
        if std::env::var_os("PDF_TO_MD_RAG_PAGES").is_some() {
            eprintln!("  page {:?}", id);
        }
        let (stext, _) = run_page(doc, &page, &mut crate::p4l::drawings::Collector::new(
            super::page::page_rect(&page).y1,
        ))?;
        for block in span::build(&stext) {
            for line in &block.lines {
                spans.extend(line.spans.iter().cloned());
            }
        }
    }
    let hdr = IdentifyHeaders::new(&spans, 12.0, 6);
    if std::env::var_os("PDF_TO_MD_RAG_DEBUG").is_some() {
        let mut sizes: Vec<(i32, i32)> = crate::p4l::headers::count_spans(&spans)
            .into_iter()
            .collect();
        sizes.sort();
        eprintln!("  fontsizes={:?} body_limit={}", sizes, hdr.body_limit);
        for s in spans.iter().take(6) {
            eprintln!(
                "    {:>6} {:?} {:?} {:?}",
                s.size,
                s.font,
                s.origin,
                &s.text[..s.text.len().min(12)]
            );
        }
    }

    let mut out = String::new();
    for (pno, id) in ids.iter().enumerate() {
        let page = page_dict(doc, *id)?;
        let data = extract_page(doc, &page)?;
        out += &page_output(doc, &data, &page, pno, &hdr, opts)?;
    }
    Ok(out)
}

/// The page dictionary of one object id.
fn page_dict(doc: &Document, id: ObjectId) -> Result<Dictionary> {
    let obj = doc.get_object(id).context("page object")?;
    Ok(obj.as_dict().context("page dictionary")?.clone())
}

use anyhow::Context;

/// Run one page's content stream twice over: its text and its graphics.
fn extract_page(doc: &Document, page: &Dictionary) -> Result<PageData> {
    let box_ = super::page::page_rect(page);
    let mut collector = crate::p4l::drawings::Collector::new(box_.y1);
    let (stext, drawings) = run_page(doc, page, &mut collector)?;
    let raw = stext.blocks.clone();
    let blocks = span::build(&stext);
    let chars = make_chars(&blocks, 0.0);
    let text: Vec<Char> = raw
        .iter()
        .flat_map(|b| b.lines.iter())
        .flat_map(|l| l.chars.iter())
        .cloned()
        .collect();
    Ok(PageData {
        raw,
        blocks,
        chars,
        text,
        drawings,
    })
}

/// `get_page_output`: the markdown of one page.
fn page_output(
    doc: &Document,
    data: &PageData,
    page: &Dictionary,
    pno: usize,
    hdr: &IdentifyHeaders,
    opts: &Options,
) -> Result<String> {
    let box_ = super::page::page_rect(page);
    let rect = (box_.x0, box_.y0, box_.x1, box_.y1);
    let clip = rect;
    let images = image_rects(doc, page, clip);
    let links = super::links::page_links(doc, page, box_.y1);
    let annot_rects = super::links::annot_rects(doc, page, box_.y1);

    // `page.find_tables(clip, strategy="lines_strict")`.
    let cells = find_tables(
        rect,
        clip,
        pno,
        &data.drawings,
        &data.chars,
        &data.text,
        &Settings::default(),
    );
    let mut tabs: Vec<Table> = Vec::new();
    let mut tab_rects: Vec<Rect> = Vec::new();
    for cells in &cells {
        let table = Table::new(cells, TableHeader {
            bbox: super::rect::join(cells).unwrap_or(rect),
            cells: cells.iter().copied().map(Some).collect(),
            names: vec![],
            external: false,
        });
        // Too few rows or columns: not a table.
        if table.rows.len() < 2 || table.col_count() < 2 {
            continue;
        }
        tabs.push(table);
    }
    tabs.sort_by(|a, b| {
        a.bbox()
            .0
            .partial_cmp(&b.bbox().0)
            .unwrap()
            .then(a.bbox().1.partial_cmp(&b.bbox().1).unwrap())
    });
    for t in &tabs {
        tab_rects.push(join(&[t.bbox(), t.header.bbox]).unwrap_or(t.bbox()));
    }

    // A fill of the background colour is the page itself, not a decoration.
    let bg = super::bgcolor::bg_color(rect, &data.drawings, &data.text);
    let bg = bg.map(pack);

    // Select the paths outside every table, then cluster the neighbours.
    let paths: Vec<Drawing> = data
        .drawings
        .iter()
        .filter(|d| {
            !(matches!(d.kind, Kind::Fill)
                && bg.is_some()
                && d.fill.is_some()
                && bg == Some(pack(d.fill.unwrap())))
        })
        .filter(|d| {
            let r = d.rect;
            contains(r, clip)
                && (r.2 - r.0).abs() < (clip.2 - clip.0).abs()
                && (r.3 - r.1).abs() < (clip.3 - clip.1).abs()
                && (r.2 - r.0).abs() > 3.0 || (r.3 - r.1).abs() > 3.0
        })
        .filter(|d| tab_rects.iter().all(|t| are_disjoint(d.rect, *t)))
        .filter(|d| annot_rects.iter().all(|t| are_disjoint(d.rect, *t)))
        .cloned()
        .collect();
    if std::env::var_os("PDF_TO_MD_RAG_LINKS").is_some() {
        for l in &links {
            eprintln!("  link {:?} {:?}", l.from, l.uri);
        }
    }
    if std::env::var_os("PDF_TO_MD_RAG_PATHS").is_some() {
        for d in &paths {
            eprintln!(
                "  path {:?} kind={:?} fill={:?} color={:?} w={}",
                d.rect, d.kind, d.fill, d.color, d.width
            );
        }
    }
    let mut vg: Vec<Rect> = Vec::new();
    for bbox in cluster_drawings(&paths, clip, 3.0, 3.0, true) {
        if is_significant(bbox, &paths) {
            vg.push(bbox);
        }
    }
    let actual: Vec<ColumnDrawing> = paths
        .iter()
        .filter(|d| vg.iter().any(|r| contains(d.rect, *r)))
        .map(|d| ColumnDrawing {
            rect: d.rect,
            width: (d.kind != Kind::Fill).then_some(d.width),
        })
        .collect();

    // Images and vector graphics share one list of areas.
    let mut img_rects: Vec<Rect> = images.iter().copied().collect();
    img_rects.extend_from_slice(&vg);
    img_rects.sort_by(|a, b| {
        a.3.partial_cmp(&b.3)
            .unwrap()
            .then(a.0.partial_cmp(&b.0).unwrap())
    });
    img_rects.dedup();
    let vg = refine_boxes(&vg, 0.0);

    let mut p = Parms {
        clip,
        links: &links,
        hdr,
        blocks: &data.blocks,
        tabs: &tabs,
        tab_rects: tab_rects.clone(),
        written_tables: vec![],
        img_rects,
        written_images: vec![],
        line_rects: vec![],
        accept_invisible: true,
        ignore_code: false,
        extract_words: false,
    };
    let avoid: Vec<Rect> = tab_rects.iter().chain(vg.iter()).copied().collect();
    let page = Page {
        rect,
        blocks: &data.raw,
        paths: &actual,
        avoid: &avoid,
        images: &[],
        no_image_text: false,
        ignore_images: false,
    };
    let text_rects = super::columns::column_boxes(&page);
    if std::env::var_os("PDF_TO_MD_RAG_DEBUG").is_some() {
        eprintln!(
            "  page={} tabs={} tab_rects={:?} img_rects={:?} vg={} actual={} text_rects={:?}",
            pno,
            tabs.len(),
            tab_rects,
            p.img_rects,
            vg.len(),
            actual.len(),
            text_rects
        );
        let n = data
            .blocks
            .iter()
            .flat_map(|b| b.lines.iter())
            .map(|l| l.spans.iter().map(|s| s.text.chars().count()).sum::<usize>())
            .sum::<usize>();
        let all = data
            .raw
            .iter()
            .flat_map(|b| b.lines.iter())
            .map(|l| l.chars.len())
            .sum::<usize>();
        let lines = data.blocks.iter().map(|b| b.lines.len()).sum::<usize>();
        let raw_lines = data.raw.iter().map(|b| b.lines.len()).sum::<usize>();
        eprintln!(
            "  blocks={} chars={} stext_chars={} lines={} raw_lines={}",
            data.blocks.len(),
            n,
            all,
            lines,
            raw_lines
        );
        if std::env::var_os("PDF_TO_MD_RAG_BLOCKBOX").is_some() {
            for (bi, b) in data.raw.iter().enumerate() {
                let line_boxes: Vec<Rect> = b
                    .lines
                    .iter()
                    .map(|l| super::columns::line_bbox(l))
                    .collect();
                eprintln!(
                    "  block{} bbox={:?} lines={:?} text={:?}",
                    bi,
                    super::columns::block_bbox(b),
                    line_boxes,
                    b.lines
                        .iter()
                        .map(|l| l.chars.iter().map(|c| c.c).collect::<String>())
                        .collect::<Vec<_>>()
                );
            }
        }
        if std::env::var_os("PDF_TO_MD_RAG_RAW").is_some() {
            for (bi, b) in data.raw.iter().enumerate() {
                for (li, l) in b.lines.iter().enumerate() {
                    let text: String = l
                        .chars
                        .iter()
                        .map(|c| c.c)
                        .take(40)
                        .collect();
                    eprintln!("  raw b{}l{} n={} {:?}", bi, li, l.chars.len(), text);
                    if std::env::var_os("PDF_TO_MD_RAG_ORIGIN").is_some() {
                        for c in &l.chars {
                            eprintln!(
                                "    {:?} origin=({:.4}, {:.4}) bbox={:?} size={:.4} asc={:.4} desc={:.4} flags={:04x} cflags={:04x} color={:08x} font={}",
                                c.c, c.origin.0, c.origin.1, c.bbox, c.size,
                                c.ascender, c.descender, c.flags, c.char_flags, c.color, c.font
                            );
                        }
                    }
                }
            }
        }
    }

    let mut md = String::new();
    for text_rect in &text_rects {
        let a = output_tables(&mut p, Some(*text_rect), &mut NoImages);
        let b = output_images(&mut p, Some(*text_rect), true, &mut NoImages);
        let c = write_text(&mut p, *text_rect, true, true, true, &mut NoImages);
        if std::env::var_os("PDF_TO_MD_RAG_DEBUG").is_some() {
            eprintln!("  rect {:?} -> {} {} {}", text_rect, a.len(), b.len(), c.len());
        }
        md += &a;
        md += &b;
        md += &c;
    }
    md = md.replace(" ,", ",").replace("-\n", "");
    md += &output_tables(&mut p, None, &mut NoImages);
    md += &output_images(&mut p, None, true, &mut NoImages);

    while md.starts_with('\n') {
        md = md[1..].to_string();
    }
    md = md.replace('\0', "\u{fffd}");
    if opts.page_separators {
        md += &format!("\n\n--- end of page={} ---\n\n", pno);
    }
    Ok(md)
}

/// `page.get_image_info()`, filtered and sorted as the rag path does.
fn image_rects(doc: &Document, page: &Dictionary, clip: Rect) -> Vec<Rect> {
    let height = (clip.3 - clip.1).abs();
    let width = (clip.2 - clip.0).abs();
    let limit = 0.05;
    let mut rects: Vec<Rect> = crate::extract::image_placements(doc, page, height)
        .unwrap_or_default()
        .iter()
        .filter(|p| {
            (p.x1 - p.x0).abs() >= limit * width
                && (p.y1 - p.y0).abs() >= limit * height
                && intersects((p.x0, p.y0, p.x1, p.y1), clip)
                && (p.x1 - p.x0).abs() > 3.0
                && (p.y1 - p.y0).abs() > 3.0
        })
        .map(|p| (p.x0, p.y0, p.x1, p.y1))
        .collect();
    // Descending by area.
    rects.sort_by(|a, b| {
        let area_a = (a.2 - a.0).abs() * (a.3 - a.1).abs();
        let area_b = (b.2 - b.0).abs() * (b.3 - b.1).abs();
        area_b.partial_cmp(&area_a).unwrap()
    });
    let mut rects = sane_images(&rects, clip);
    rects.truncate(30);
    rects
}

/// Drop the images that cover nearly the whole clip.
///
/// An image filling 90% of the clip is the page background, not a figure:
/// `pymupdf4llm` keeps the rest and lets the text through. `RISE` draws its
/// cover image over the whole page, and keeping it made every line of page 0
/// look like it sat inside a figure.
fn sane_images(rects: &[Rect], clip: Rect) -> Vec<Rect> {
    let max_size = (clip.2 - clip.0).abs() * (clip.3 - clip.1).abs() * 0.9;
    let sane: Vec<Rect> = rects
        .iter()
        .filter(|r| {
            let i = intersect((r.0, r.1, r.2, r.3), clip);
            (i.2 - i.0).max(0.0) * (i.3 - i.1).max(0.0) < max_size
        })
        .copied()
        .collect();
    if sane.len() < rects.len() {
        sane
    } else {
        rects.to_vec()
    }
}

/// Port of `pdf_to_md.cli.convert_with_pymupdf4llm`.
pub fn convert_with_pymupdf4llm(input_pdf: &str) -> Result<String> {
    let bytes = std::fs::read(input_pdf)?;
    let doc = Document::load_mem(&bytes)?;
    let mut md = to_markdown(&doc, &Options::default())?;
    md = crate::cleanup::strip_pymupdf4llm_advisory(&md);
    md = md.replace("\r\n", "\n").replace('\r', "\n");
    md = md.nfkc().collect::<String>();
    // `re.sub(r"[ \t]+(\n)", r"\1", md)`: blanks before a newline go away,
    // the indentation before other characters stays.
    let mut out = String::with_capacity(md.len());
    let mut blanks = 0;
    for c in md.chars() {
        if c == ' ' || c == '\t' {
            blanks += 1;
            continue;
        }
        if c == '\n' {
            blanks = 0;
        } else if blanks > 0 {
            for _ in 0..blanks {
                out.push(' ');
            }
            blanks = 0;
        }
        out.push(c);
    }
    md = out;
    md = md.trim().to_string();
    if !md.is_empty() {
        md.push('\n');
    }
    Ok(md)
}

/// `save_image`: nothing is written unless asked for.
struct NoImages;

impl Objects for NoImages {
    fn save_image(&mut self, _p: &Parms, _i: usize) -> String {
        String::new()
    }
}
#[cfg(test)]
mod sane_images_tests {
    use super::*;

    /// An image covering the whole clip is the background, not a figure.
    #[test]
    fn an_image_filling_the_clip_is_dropped() {
        let clip = (0.0, 0.0, 100.0, 100.0);
        let rects = [(0.0, 0.0, 100.0, 100.0), (10.0, 10.0, 40.0, 40.0)];
        assert_eq!(sane_images(&rects, clip), vec![(10.0, 10.0, 40.0, 40.0)]);
    }

    /// With no image reaching 90% of the clip, every one is kept.
    #[test]
    fn images_below_the_limit_are_all_kept() {
        let clip = (0.0, 0.0, 100.0, 100.0);
        let rects = [(0.0, 0.0, 50.0, 50.0), (60.0, 60.0, 90.0, 90.0)];
        assert_eq!(sane_images(&rects, clip), rects);
    }
}
