//! Cell and table assembly of the table detector, ported from
//! `pymupdf/table.py`.
//!
//! The edge stage leaves a set of crossing points; `intersections_to_cells`
//! turns each rectangle those points describe into a cell, and
//! `cells_to_tables` groups the cells into the tables a page holds.

use super::edges::{obj_to_bbox, Cross, Vertex};
use super::rect::Rect;
use super::span::Block;
use super::text::Char;
use super::utils::is_white;

/// Orden total de dos claves `(y, x)`: las coordenadas de un PDF pueden ser NaN
/// y `total_cmp` da un orden estricto sin `Option`.
fn cmp_xy(a: &(f64, f64), b: &(f64, f64)) -> std::cmp::Ordering {
    a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1))
}

/// One corner of a cell, as `bbox_to_corners` lists them.
type Corner = (f64, f64);

/// The crossings touching one vertex.
fn cross_of(ints: &[(Vertex, Cross)], v: Vertex) -> Option<&Cross> {
    ints.iter().find(|(k, _)| *k == v).map(|(_, c)| c)
}

/// The bboxes of one kind of edge at a vertex, deduplicated as Python's
/// `set(map(obj_to_bbox, edges))` does.
fn edge_bboxes(cross: &Cross, vertical: bool) -> Vec<Rect> {
    let mut out: Vec<Rect> = if vertical {
        cross.v.iter().map(obj_to_bbox).collect()
    } else {
        cross.h.iter().map(obj_to_bbox).collect()
    };
    out.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    out.dedup();
    out
}

/// `edge_connects`: two vertices share an edge, so the rectangle between them
/// is bounded on that side.
fn edge_connects(ints: &[(Vertex, Cross)], p1: Vertex, p2: Vertex) -> bool {
    let (c1, c2) = match (cross_of(ints, p1), cross_of(ints, p2)) {
        (Some(a), Some(b)) => (a, b),
        _ => return false,
    };
    if p1.x == p2.x {
        let other = edge_bboxes(c2, true);
        if edge_bboxes(c1, true).iter().any(|r| other.contains(r)) {
            return true;
        }
    }
    if p1.top == p2.top {
        let other = edge_bboxes(c2, false);
        if edge_bboxes(c1, false).iter().any(|r| other.contains(r)) {
            return true;
        }
    }
    false
}

/// `find_smallest_cell`: the cell whose top-left corner is `points[i]`, if
/// any.
fn find_smallest_cell(ints: &[(Vertex, Cross)], points: &[Vertex], i: usize) -> Option<Rect> {
    if i + 1 == points.len() {
        return None;
    }
    let pt = points[i];
    let rest = &points[i + 1..];
    let below: Vec<Vertex> = rest.iter().filter(|p| p.x == pt.x).copied().collect();
    let right: Vec<Vertex> = rest.iter().filter(|p| p.top == pt.top).copied().collect();
    for below_pt in below {
        if !edge_connects(ints, pt, below_pt) {
            continue;
        }
        for right_pt in &right {
            if !edge_connects(ints, pt, *right_pt) {
                continue;
            }
            let bottom_right = Vertex {
                x: right_pt.x,
                top: below_pt.top,
            };
            if cross_of(ints, bottom_right).is_some()
                && edge_connects(ints, bottom_right, *right_pt)
                && edge_connects(ints, bottom_right, below_pt)
            {
                return Some((pt.x, pt.top, bottom_right.x, bottom_right.top));
            }
        }
    }
    None
}

/// `intersections_to_cells`: every rectangle described by the crossings.
pub fn intersections_to_cells(ints: &[(Vertex, Cross)]) -> Vec<Rect> {
    let mut points: Vec<Vertex> = ints.iter().map(|(k, _)| *k).collect();
    points.sort_by(|a, b| {
        (a.x, a.top)
            .partial_cmp(&(b.x, b.top))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut out = Vec::new();
    for i in 0..points.len() {
        if let Some(cell) = find_smallest_cell(ints, &points, i) {
            out.push(cell);
        }
    }
    out
}

/// `bbox_to_corners`: the four corners of a cell.
fn corners(cell: Rect) -> [Corner; 4] {
    [
        (cell.0, cell.1),
        (cell.0, cell.3),
        (cell.2, cell.1),
        (cell.2, cell.3),
    ]
}

/// One row of a table: a slot per distinct cell x0, `None` for a gap or a
/// span.
#[derive(Debug, Clone, PartialEq)]
pub struct TableRow {
    pub cells: Vec<Option<Rect>>,
    pub bbox: Rect,
}

impl TableRow {
    fn new(cells: Vec<Option<Rect>>) -> TableRow {
        let present: Vec<Rect> = cells.iter().flatten().copied().collect();
        let bbox = super::rect::join(&present).unwrap_or((0.0, 0.0, 0.0, 0.0));
        TableRow { cells, bbox }
    }
}

/// `_cells_to_rows`: the canonical row order and the `None` gap slots of a
/// flat cell list.
pub fn cells_to_rows(cells: &[Rect]) -> Vec<TableRow> {
    let mut sorted = cells.to_vec();
    sorted.sort_by(|a, b| {
        (a.1, a.0)
            .partial_cmp(&(b.1, b.0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut xs: Vec<f64> = cells.iter().map(|c| c.0).collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    xs.dedup();

    let mut rows = Vec::new();
    let mut i = 0;
    while i < sorted.len() {
        let y = sorted[i].1;
        let mut j = i + 1;
        while j < sorted.len() && sorted[j].1 == y {
            j += 1;
        }
        let row_cells = &sorted[i..j];
        let slots: Vec<Option<Rect>> = xs
            .iter()
            .map(|x| {
                // The dict comprehension keeps the last cell of a duplicate x.
                row_cells.iter().rev().find(|c| c.0 == *x).copied()
            })
            .collect();
        rows.push(TableRow::new(slots));
        i = j;
    }
    rows
}

/// pymupdf's span `flags` bits used by `extract_cells`.
pub const TEXT_FONT_SUPERSCRIPT: u32 = 1;
pub const TEXT_FONT_ITALIC: u32 = 2;
pub const TEXT_FONT_MONOSPACED: u32 = 8;
/// MuPDF's `fz_stext_char` flags used by `extract_cells`.
pub const TEXT_BOLD: u32 = 8;
pub const TEXT_STRIKEOUT: u32 = 1;
/// pymupdf's span flag for a bold font.
pub const TEXT_FONT_BOLD: u32 = 16;

/// `html.escape`: escape the five characters Python escapes by default.
fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        let escaped = match c {
            '&' => "&amp;",
            '<' => "&lt;",
            '>' => "&gt;",
            '"' => "&quot;",
            '\'' => "&#x27;",
            _ => "",
        };
        if escaped.is_empty() {
            out.push(c);
        } else {
            out.push_str(escaped);
        }
    }
    out
}

/// The area of `bbox` covered by `cell`, as `abs(bbox & cell_rect)` reports it.
fn covered_area(bbox: Rect, cell: Rect) -> f64 {
    let inter = super::rect::intersect(bbox, cell);
    (inter.2 - inter.0).max(0.0) * (inter.3 - inter.1).max(0.0)
}

/// `extract_cells`: the text of one cell, plain or Markdown styled.
///
/// A character counts as inside when more than half of its bbox falls in the
/// cell; a character with no area falls back to its origin.
pub fn extract_cells(blocks: &[Block], cell: Rect, markdown: bool, clean: bool) -> String {
    let mut text = String::new();
    for block in blocks {
        let b = block.bbox;
        if b.0 > cell.2 || b.2 < cell.0 || b.1 > cell.3 || b.3 < cell.1 {
            continue;
        }
        for line in &block.lines {
            let l = line.bbox;
            if l.0 > cell.2 || l.2 < cell.0 || l.1 > cell.3 || l.3 < cell.1 {
                continue;
            }
            if !text.is_empty() {
                text.push_str(if markdown { "<br>" } else { "\n" });
            }
            let horizontal = line.dir == (0.0, 1.0) || line.dir == (1.0, 0.0);
            for span in &line.spans {
                let s = span.bbox;
                if s.0 > cell.2 || s.2 < cell.0 || s.1 > cell.3 || s.3 < cell.1 {
                    continue;
                }
                let mut span_text = String::new();
                for ch in &span.chars {
                    let in_cell = if super::rect::is_empty(ch.bbox) {
                        ch.origin.0 >= cell.0
                            && ch.origin.0 <= cell.2
                            && ch.origin.1 >= cell.1
                            && ch.origin.1 <= cell.3
                    } else {
                        covered_area(ch.bbox, cell) > 0.5 * covered_area(ch.bbox, FULL)
                    };
                    if in_cell {
                        span_text.push(ch.c);
                    } else if is_white(&ch.c.to_string()) {
                        span_text.push(' ');
                    }
                }
                if span_text.is_empty() {
                    continue;
                }
                if !markdown {
                    text += &span_text;
                    continue;
                }

                let mut prefix = String::new();
                let mut suffix = String::new();
                if horizontal && span.char_flags & TEXT_STRIKEOUT != 0 {
                    prefix.push_str("~~");
                    suffix = "~~".to_string();
                }
                if span.char_flags & TEXT_BOLD != 0 {
                    prefix.push_str("**");
                    suffix = format!("**{}", suffix);
                }
                if span.flags & TEXT_FONT_ITALIC != 0 {
                    prefix.push('_');
                    suffix = format!("_{}", suffix);
                }
                if span.flags & TEXT_FONT_MONOSPACED != 0 {
                    prefix.push('`');
                    suffix = format!("`{}", suffix);
                }

                if span.chars.len() > 2 {
                    span_text = span_text.trim_end().to_string();
                }
                if clean {
                    span_text = html_escape(&span_text);
                }

                // A span continuing the previous styling extends it in place.
                let continued = !suffix.is_empty() && text.ends_with(&suffix);
                if continued {
                    let head = text.len() - suffix.len();
                    text.replace_range(head.., &format!("{}{}", span_text, suffix));
                } else if span_text.trim().is_empty() {
                    text.push(' ');
                } else {
                    text += &prefix;
                    text += &span_text;
                    text += &suffix;
                }
            }
        }
    }
    text.trim().to_string()
}

/// One character record, as `make_chars` stores it: the fields the table code
/// reads from a pdfminer page.
#[derive(Debug, Clone, PartialEq)]
pub struct CharInfo {
    pub text: String,
    pub x0: f64,
    pub x1: f64,
    pub top: f64,
    pub bottom: f64,
    pub doctop: f64,
    /// The top of the text line, from the baseline and the font metrics.
    pub line_top: Option<f64>,
    /// The left edge of a line of vertical text, when the line has one.
    pub line_x0: Option<f64>,
    pub line_x1: Option<f64>,
    pub upright: bool,
    /// The (a, b, c, d) of the line's text matrix.
    pub matrix: (f64, f64, f64, f64),
    pub fontname: String,
    pub size: f32,
    pub bold: bool,
}

/// `rect_in_rect`: whether `inner` sits fully inside `outer`.
pub fn rect_in_rect(inner: Rect, outer: Rect) -> bool {
    inner.0 >= outer.0 && inner.1 >= outer.1 && inner.2 <= outer.2 && inner.3 <= outer.3
}

/// `_get_header.row_has_bold`: whether any character fully inside `bbox` is
/// bold. A character is bold when its span carries the bold flag or MuPDF
/// records it as bold.
pub fn row_has_bold(chars: &[Char], bbox: Rect) -> bool {
    chars.iter().any(|c| {
        rect_in_rect(c.bbox, bbox)
            && (c.flags & TEXT_FONT_BOLD != 0 || c.char_flags & TEXT_BOLD != 0)
    })
}

/// `_get_header`: walk the spans above a table downwards and decide which of
/// them belong to an external header.
///
/// Returns the y1 of every accepted line, the height of each of them and
/// whether each is bold. Spans that fit within `y_delta` of the previous line
/// are folded into it, which keeps a wrapped header line on one row.
pub fn header_lines(
    spans: &mut [super::span::Span],
    y_delta: f64,
) -> (Vec<f64>, Vec<f64>, Vec<bool>) {
    let mut select: Vec<f64> = Vec::new();
    let mut line_heights: Vec<f64> = Vec::new();
    let mut line_bolds: Vec<bool> = Vec::new();

    for (i, s) in spans.iter_mut().enumerate() {
        let y1 = s.bbox.3;
        let h = y1 - s.bbox.1;
        let bold = s.flags & TEXT_FONT_BOLD != 0;

        if i == 0 {
            select.push(y1);
            line_heights.push(h);
            line_bolds.push(bold);
            continue;
        }

        let last = select.len() - 1;
        let y0 = select[last];
        let h0 = line_heights[last];
        let bold0 = line_bolds[last];

        // The span fits the height of the previous one: fold it in.
        if y0 - y1 <= y_delta || ((y0 - h0) - s.bbox.1).abs() <= y_delta {
            s.bbox = (s.bbox.0, y0 - h0, s.bbox.2, y0);
            line_heights[last] = h0.min(h);
            if bold {
                line_bolds[last] = true;
            }
            continue;
        }
        if bold0 && !bold {
            break; // switching from bold back to plain ends the header
        }
        if y0 - y1 > 1.5 * h0 {
            break; // the gap to the previous line is too large
        }
        select.push(y1);
        line_heights.push(h);
        line_bolds.push(bold);
    }

    (select, line_heights, line_bolds)
}

/// The whole page, used to measure a character bbox against itself.
const FULL: Rect = (
    f64::NEG_INFINITY,
    f64::NEG_INFINITY,
    f64::INFINITY,
    f64::INFINITY,
);

/// `pymupdf.EMPTY_RECT()`: MuPDF's finite infinities. It is the identity of
/// `|=`, so a union started from it holds only the boxes added to it.
const EMPTY_RECT: Rect = (2147483520.0, 2147483520.0, -2147483648.0, -2147483648.0);

/// The page services `_get_header` reads. The rag path implements them from
/// the parsed page; the tests use a fake one.
pub trait HeaderPage {
    /// `page.get_text("dict", clip=clip, flags=TEXTFLAGS_TEXT)["blocks"]`,
    /// flattened into its spans.
    fn spans(&self, clip: Rect) -> Vec<super::span::Span>;
    /// `page.get_text("words", clip=clip)`.
    fn words(&self, clip: Rect) -> Vec<super::words::Word>;
    /// `page.get_textbox(rect)`: the text of one header cell.
    fn textbox(&self, rect: Rect) -> String;
    /// `top_row_bg_color`: whether the most frequent colour of the top row
    /// differs from the colour of the same-sized area right above it.
    fn top_row_bg_color(&self, row0: Rect, above: Rect) -> bool;
}

/// `Table.extract`'s `char_in_bbox`: both midpoints of the character fall
/// inside the box.
fn char_in_bbox(c: &CharInfo, bbox: Rect) -> bool {
    let h_mid = (c.x0 + c.x1) / 2.0;
    let v_mid = (c.top + c.bottom) / 2.0;
    h_mid >= bbox.0 && h_mid < bbox.2 && v_mid >= bbox.1 && v_mid < bbox.3
}

/// `TableHeader`: the identified header of a table. `external` means the
/// header sits above the table instead of being its first row.
#[derive(Debug, Clone, PartialEq)]
pub struct TableHeader {
    pub bbox: Rect,
    pub cells: Vec<Option<Rect>>,
    pub names: Vec<String>,
    pub external: bool,
}

/// A detected table: its rows and its header.
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    pub rows: Vec<TableRow>,
    pub header: TableHeader,
}

impl Table {
    pub fn new(cells: &[Rect], header: TableHeader) -> Table {
        Table {
            rows: cells_to_rows(cells),
            header,
        }
    }

    /// `col_count`: every row holds one slot per distinct cell x0.
    pub fn col_count(&self) -> usize {
        self.rows.iter().map(|r| r.cells.len()).max().unwrap_or(0)
    }

    /// `Table.bbox`: the join of every cell of every row.
    pub fn bbox(&self) -> Rect {
        let cells: Vec<Rect> = self
            .rows
            .iter()
            .flat_map(|r| r.cells.iter().flatten())
            .copied()
            .collect();
        super::rect::join(&cells).unwrap_or((0.0, 0.0, 0.0, 0.0))
    }

    /// `Table.extract()[0]`: the text of the first row, one entry per cell. A
    /// cell without text yields an empty name, which the markdown stage reads
    /// the same as a missing one.
    fn row_texts(&self, infos: &[CharInfo]) -> Vec<String> {
        let row = match self.rows.first() {
            Some(r) => r,
            None => return vec![],
        };
        let row_chars: Vec<CharInfo> = infos
            .iter()
            .filter(|c| char_in_bbox(c, row.bbox))
            .cloned()
            .collect();
        row.cells
            .iter()
            .map(|cell| match cell {
                None => String::new(),
                Some(c) => {
                    let cell_chars: Vec<CharInfo> = row_chars
                        .iter()
                        .filter(|ch| char_in_bbox(ch, *c))
                        .cloned()
                        .collect();
                    if cell_chars.is_empty() {
                        String::new()
                    } else {
                        super::words::extract_text(&cell_chars, super::words::Y_TOLERANCE)
                    }
                }
            })
            .collect()
    }

    /// `_get_header` (table.py L1964): decide whether the lines above the
    /// table form an external header, and if not, keep the top row as it is.
    pub fn get_header(
        &self,
        page: &dyn HeaderPage,
        chars: &[Char],
        infos: &[CharInfo],
        y_tolerance: f64,
    ) -> Option<TableHeader> {
        let row = self.rows.first()?; // IndexError: a table without rows
        let cells = row.cells.clone();
        let bbox = row.bbox;
        let header_top_row = TableHeader {
            bbox,
            cells: cells.clone(),
            names: self.row_texts(infos),
            external: false,
        };

        // A one-line or one-column table never has an extra header.
        if self.rows.len() < 2 || cells.len() < 2 {
            return Some(header_top_row);
        }
        let row2 = &self.rows[1];
        if row2.cells.iter().all(Option::is_none) {
            return Some(header_top_row);
        }

        let top_row_bold = row_has_bold(chars, bbox);
        if top_row_bold && !row_has_bold(chars, row2.bbox) {
            return Some(header_top_row);
        }
        // The area above the top row, of the very same size.
        let height = bbox.3 - bbox.1;
        let above = (bbox.0, bbox.1 - height, bbox.2, bbox.3 - height);
        if page.top_row_bg_color(bbox, above) {
            return Some(header_top_row);
        }

        // The x1 of every column border but the last one.
        let col_x: Vec<Option<f64>> = cells[..cells.len() - 1]
            .iter()
            .map(|c| c.map(|r| r.2))
            .collect();

        // The page area above the table, closest line first.
        let mut clip = (bbox.0, 0.0, bbox.2, bbox.1);
        let mut spans: Vec<super::span::Span> = page
            .spans(clip)
            .into_iter()
            .filter(|s| {
                !super::utils::is_ascii_white(&s.text) && s.flags & TEXT_FONT_SUPERSCRIPT == 0
            })
            .collect();
        // NaN es posible en coordenadas de PDF; `Equal` evita el pánico.
        spans.sort_by(|a, b| {
            b.bbox
                .3
                .partial_cmp(&a.bbox.3)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let (select, line_heights, line_bolds) = header_lines(&mut spans, y_tolerance);
        if select.is_empty() {
            return Some(header_top_row);
        }
        // At most five lines make an external header.
        let select: Vec<f64> = select.into_iter().take(5).collect();

        // The text above is too far away to belong to the table.
        if bbox.1 - select[0] >= line_heights[0] {
            return Some(header_top_row);
        }
        // The top row is bold while the line above it is not.
        if top_row_bold && !line_bolds[0] {
            return Some(header_top_row);
        }
        if spans.is_empty() {
            return Some(header_top_row);
        }

        // Only the lines that are still candidates decide the header's clip.
        let last = select[select.len() - 1];
        let mut nclip = EMPTY_RECT;
        for s in spans.iter().filter(|s| s.bbox.3 >= last) {
            nclip = (
                nclip.0.min(s.bbox.0),
                nclip.1.min(s.bbox.1),
                nclip.2.max(s.bbox.2),
                nclip.3.max(s.bbox.3),
            );
        }
        if !super::rect::is_empty(nclip) {
            clip = nclip;
        }
        clip.3 = bbox.1;

        // A word crossing a column border ends the walk.
        let word_rects: Vec<Rect> = page
            .words(clip)
            .iter()
            .map(|w| (w.x0, w.top, w.x1, w.bottom))
            .collect();
        let mut word_tops: Vec<f64> = word_rects.iter().map(|r| r.1).collect();
        word_tops.sort_by(|a, b| b.total_cmp(a));
        word_tops.dedup();

        let mut select: Vec<f64> = Vec::new();
        for top in &word_tops {
            let crossing = col_x.iter().flatten().any(|x| {
                word_rects
                    .iter()
                    .any(|r| r.1 == *top && r.0 < *x && r.2 > *x)
            });
            if crossing {
                break;
            }
            select.push(*top);
        }
        if select.is_empty() {
            return Some(header_top_row);
        }

        let mut hdr_bbox = clip;
        hdr_bbox.1 = select[select.len() - 1];
        let hdr_cells: Vec<Option<Rect>> = cells
            .iter()
            .map(|c| c.map(|r| (r.0, hdr_bbox.1, r.2, hdr_bbox.3)))
            .collect();
        // The header spans the whole table, not just its top row.
        let table = self.bbox();
        hdr_bbox.0 = table.0;
        hdr_bbox.2 = table.2;

        let hdr_names = hdr_cells
            .iter()
            .map(|c| match c {
                Some(r) => {
                    super::utils::strip(&page.textbox(*r).replace('\n', " ").replace("  ", " "))
                        .to_string()
                }
                None => String::new(),
            })
            .collect();

        Some(TableHeader {
            bbox: hdr_bbox,
            cells: hdr_cells,
            names: hdr_names,
            external: true,
        })
    }

    /// `Table.to_markdown`: the table as a GitHub markdown table.
    ///
    /// With `fill_empty`, an empty cell inherits the value to its left or
    /// above, which approximates a row or column span.
    pub fn to_markdown(&self, blocks: &[Block], clean: bool, fill_empty: bool) -> String {
        let cols = self.col_count();
        let mut cells: Vec<Vec<Option<String>>> = vec![vec![None; cols]; self.rows.len()];
        for (i, row) in self.rows.iter().enumerate() {
            for (j, cell) in row.cells.iter().enumerate() {
                if let Some(c) = cell {
                    cells[i][j] = Some(extract_cells(blocks, *c, true, clean));
                }
            }
        }

        if fill_empty {
            // Rows: copy left to right.
            for row in cells.iter_mut() {
                let mut prev: Option<String> = None;
                for slot in row.iter_mut() {
                    if slot.is_none() {
                        if let Some(p) = &prev {
                            *slot = Some(p.clone());
                        }
                    }
                    prev = slot.clone();
                }
            }
            // Columns: copy top to bottom.
            for i in 0..cols {
                let mut prev: Option<String> = None;
                for row in cells.iter_mut() {
                    if row[i].is_none() {
                        if let Some(p) = &prev {
                            row[i] = Some(p.clone());
                        }
                    }
                    prev = row[i].clone();
                }
            }
        }

        let mut output = String::from("|");
        for (i, name) in self.header.names.iter().enumerate() {
            let mut name = name.clone();
            if name.is_empty() {
                name = format!("Col{}", i + 1);
            }
            if clean {
                name = html_escape(&name);
            }
            output += &name.replace('\n', "<br>");
            output += "|";
        }
        output += "\n";
        output += "|";
        output += &vec!["---"; cols].join("|");
        output += "|\n";

        // Skip the first row when the header is part of the table.
        let j = if self.header.external { 0 } else { 1 }.min(cells.len());
        for row in &cells[j..] {
            let mut line = String::from("|");
            for cell in row {
                line += &cell.clone().unwrap_or_default();
                line += "|";
            }
            line += "\n";
            output += &line;
        }
        output + "\n"
    }
}

/// `has_text`: whether a candidate rectangle overlaps a non-whitespace
/// character. The character bboxes are built once, lazily.
fn has_text(r: Rect, text: &mut Option<Vec<Rect>>, chars: &[Char]) -> bool {
    let bboxes = text.get_or_insert_with(|| {
        chars
            .iter()
            .filter(|c| !is_white(&c.c.to_string()))
            .map(|c| c.bbox)
            .collect()
    });
    bboxes
        .iter()
        .any(|b| b.0 < r.2 && b.2 > r.0 && b.1 < r.3 && b.3 > r.1)
}

/// `cells_to_tables`: group the cells into contiguous tables, drop the ones
/// that hold no text or a single column, and sort them top-to-bottom.
pub fn cells_to_tables(cells: &[Rect], chars: &[Char]) -> Vec<Vec<Rect>> {
    let mut remaining: Vec<Rect> = cells.to_vec();
    let mut current_corners: Vec<Corner> = Vec::new();
    let mut current_cells: Vec<Rect> = Vec::new();
    let mut tables: Vec<Vec<Rect>> = Vec::new();

    while !remaining.is_empty() {
        let initial = current_cells.len();
        let snapshot = remaining.clone();
        let mut taken: Vec<Option<Rect>> = vec![None; snapshot.len()];
        for (idx, cell) in snapshot.iter().enumerate() {
            let cell_corners = corners(*cell);
            let joins = if current_cells.is_empty() {
                true
            } else {
                cell_corners
                    .iter()
                    .filter(|c| current_corners.contains(c))
                    .count()
                    > 0
            };
            if joins {
                for c in cell_corners {
                    if !current_corners.contains(&c) {
                        current_corners.push(c);
                    }
                }
                current_cells.push(*cell);
                taken[idx] = Some(*cell);
            }
        }
        for cell in taken.iter().flatten() {
            if let Some(pos) = remaining.iter().position(|r| r == cell) {
                remaining.remove(pos);
            }
        }
        if current_cells.len() == initial {
            tables.push(current_cells.clone());
            current_corners.clear();
            current_cells.clear();
        }
    }
    if !current_cells.is_empty() {
        tables.push(current_cells);
    }

    // `pymupdf.EMPTY_RECT()` is the infinite empty rect, so the union below is
    // just the join of the table's cells.
    let mut text: Option<Vec<Rect>> = None;
    let mut kept: Vec<Vec<Rect>> = Vec::new();
    for table in tables {
        let r = table.iter().fold(
            (
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ),
            |acc, c| {
                (
                    acc.0.min(c.0),
                    acc.1.min(c.1),
                    acc.2.max(c.2),
                    acc.3.max(c.3),
                )
            },
        );
        let x0_vals: Vec<f64> = table.iter().map(|c| c.0).collect();
        let x1_vals: Vec<f64> = table.iter().map(|c| c.2).collect();
        let mut x0 = x0_vals.clone();
        x0.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        x0.dedup();
        let mut x1 = x1_vals.clone();
        x1.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        x1.dedup();
        if x0.len() < 2 || x1.len() < 2 || !has_text(r, &mut text, chars) {
            continue;
        }
        kept.push(table);
    }

    kept.sort_by(|a, b| {
        let key = |t: &Vec<Rect>| {
            t.iter()
                .map(|c| (c.1, c.0))
                .min_by(cmp_xy)
                // La guarda de arriba exige dos celdas, así que el mínimo existe.
                .unwrap_or_default()
        };
        cmp_xy(&key(a), &key(b))
    });
    kept
}

#[cfg(test)]
mod tests {
    use super::super::edges::{Edge, ObjectType, Orientation};
    use super::*;

    fn v_edge(x: f64, top: f64, bottom: f64) -> Edge {
        Edge {
            x0: x,
            x1: x,
            top,
            bottom,
            width: 0.0,
            height: bottom - top,
            orientation: Orientation::V,
            object_type: ObjectType::Line,
            doctop: top,
            y0: Some(0.0),
            y1: Some(bottom - top),
        }
    }

    fn h_edge(x0: f64, x1: f64, top: f64) -> Edge {
        Edge {
            x0,
            x1,
            top,
            bottom: top,
            width: x1 - x0,
            height: 0.0,
            orientation: Orientation::H,
            object_type: ObjectType::Line,
            doctop: top,
            y0: Some(0.0),
            y1: Some(0.0),
        }
    }

    /// A 2x2 grid: three verticals and three horizontals.
    fn grid() -> Vec<Edge> {
        vec![
            v_edge(0.0, 0.0, 20.0),
            v_edge(10.0, 0.0, 20.0),
            v_edge(20.0, 0.0, 20.0),
            h_edge(0.0, 20.0, 0.0),
            h_edge(0.0, 20.0, 10.0),
            h_edge(0.0, 20.0, 20.0),
        ]
    }

    fn char_at(x0: f64, top: f64, x1: f64, bottom: f64) -> Char {
        Char {
            c: 'a',
            origin: (x0, bottom),
            bbox: (x0, top, x1, bottom),
            size: 10.0,
            font: "F".into(),
            flags: 0,
            char_flags: 0,
            color: 0,
            ascender: 0.8,
            descender: 0.2,
        }
    }

    #[test]
    fn a_grid_yields_one_cell_per_square() {
        let ints = super::super::edges::edges_to_intersections(&grid(), 1.0, 1.0);
        let cells = intersections_to_cells(&ints);
        assert_eq!(cells.len(), 4);
        // Sorted by (x, top): the four squares of the grid.
        assert_eq!(cells[0], (0.0, 0.0, 10.0, 10.0));
        assert_eq!(cells[3], (10.0, 10.0, 20.0, 20.0));
    }

    #[test]
    fn one_square_yields_one_cell() {
        let edges = vec![
            v_edge(0.0, 0.0, 10.0),
            v_edge(10.0, 0.0, 10.0),
            h_edge(0.0, 10.0, 0.0),
            h_edge(0.0, 10.0, 10.0),
        ];
        let ints = super::super::edges::edges_to_intersections(&edges, 1.0, 1.0);
        let cells = intersections_to_cells(&ints);
        assert_eq!(cells, vec![(0.0, 0.0, 10.0, 10.0)]);
    }

    #[test]
    fn edges_that_never_cross_yield_no_cells() {
        // The vertical sits left of the horizontal's extent.
        let edges = vec![v_edge(0.0, 0.0, 10.0), h_edge(20.0, 30.0, 0.0)];
        let ints = super::super::edges::edges_to_intersections(&edges, 1.0, 1.0);
        assert!(ints.is_empty());
        assert!(intersections_to_cells(&ints).is_empty());
    }

    #[test]
    fn rows_are_grouped_by_top_and_ordered_by_x() {
        let cells = vec![
            (10.0, 10.0, 20.0, 20.0),
            (0.0, 10.0, 10.0, 20.0),
            (0.0, 0.0, 10.0, 10.0),
            (10.0, 0.0, 20.0, 10.0),
        ];
        let rows = cells_to_rows(&cells);
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows[0].cells,
            vec![Some((0.0, 0.0, 10.0, 10.0)), Some((10.0, 0.0, 20.0, 10.0)),]
        );
        assert_eq!(rows[0].bbox, (0.0, 0.0, 20.0, 10.0));
    }

    #[test]
    fn a_missing_column_leaves_a_none_slot() {
        // The right column exists only in the second row.
        let cells = vec![
            (0.0, 0.0, 10.0, 10.0),
            (0.0, 10.0, 10.0, 20.0),
            (10.0, 10.0, 20.0, 20.0),
        ];
        let rows = cells_to_rows(&cells);
        assert_eq!(rows[0].cells, vec![Some((0.0, 0.0, 10.0, 10.0)), None]);
        assert_eq!(
            rows[1].cells,
            vec![
                Some((0.0, 10.0, 10.0, 20.0)),
                Some((10.0, 10.0, 20.0, 20.0)),
            ]
        );
    }

    #[test]
    fn contiguous_cells_join_one_table() {
        let cells = vec![
            (0.0, 0.0, 10.0, 10.0),
            (10.0, 0.0, 20.0, 10.0),
            (0.0, 10.0, 10.0, 20.0),
        ];
        let chars = vec![char_at(1.0, 1.0, 5.0, 5.0)];
        let tables = cells_to_tables(&cells, &chars);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].len(), 3);
    }

    #[test]
    fn a_single_column_table_is_dropped() {
        // Both cells share x0 and x1 sets of one value each.
        let cells = vec![(0.0, 0.0, 10.0, 10.0), (0.0, 10.0, 10.0, 20.0)];
        let chars = vec![char_at(1.0, 1.0, 5.0, 5.0)];
        let tables = cells_to_tables(&cells, &chars);
        assert!(tables.is_empty());
    }

    #[test]
    fn a_table_without_text_is_dropped() {
        let cells = vec![(0.0, 0.0, 10.0, 10.0), (10.0, 0.0, 20.0, 10.0)];
        let tables = cells_to_tables(&cells, &[char_at(100.0, 100.0, 105.0, 105.0)]);
        assert!(tables.is_empty());
    }

    #[test]
    fn tables_are_sorted_top_to_bottom() {
        let cells = vec![
            (0.0, 50.0, 10.0, 60.0),
            (10.0, 50.0, 20.0, 60.0),
            (0.0, 0.0, 10.0, 10.0),
            (10.0, 0.0, 20.0, 10.0),
        ];
        let chars = vec![char_at(1.0, 1.0, 5.0, 5.0), char_at(1.0, 51.0, 5.0, 55.0)];
        let tables = cells_to_tables(&cells, &chars);
        assert_eq!(tables.len(), 2);
        assert_eq!(tables[0][0], (0.0, 0.0, 10.0, 10.0));
        assert_eq!(tables[1][0], (0.0, 50.0, 10.0, 60.0));
    }

    fn sc(c: char, bbox: Rect, origin: (f64, f64)) -> super::super::span::SpanChar {
        super::super::span::SpanChar { c, bbox, origin }
    }

    /// One span of `text` over `bbox`, split one character per `step` units.
    fn span(
        text: &str,
        bbox: Rect,
        step: f64,
        dir: (f64, f64),
        flags: u32,
        char_flags: u32,
    ) -> super::super::span::Span {
        let chars: Vec<super::super::span::SpanChar> = text
            .chars()
            .enumerate()
            .map(|(i, c)| {
                sc(
                    c,
                    (
                        bbox.0 + i as f64 * step,
                        bbox.1,
                        bbox.0 + (i as f64 + 1.0) * step,
                        bbox.3,
                    ),
                    (bbox.0 + i as f64 * step, bbox.3),
                )
            })
            .collect();
        super::super::span::Span {
            chars,
            text: text.to_string(),
            bbox,
            origin: (bbox.0, bbox.3),
            size: 10.0,
            flags,
            char_flags,
            font: "F".to_string(),
            color: 0,
            alpha: 255,
            ascender: 0.8,
            descender: -0.2,
            line: 0,
            block: 0,
            dir,
        }
    }

    fn block(lines: Vec<super::super::span::Line>) -> Vec<super::super::span::Block> {
        vec![super::super::span::Block {
            bbox: (0.0, 0.0, 10.0, 10.0),
            lines,
        }]
    }

    fn line(spans: Vec<super::super::span::Span>, dir: (f64, f64)) -> super::super::span::Line {
        super::super::span::Line {
            bbox: (0.0, 0.0, 10.0, 10.0),
            dir,
            wmode: 0,
            spans,
        }
    }

    const CELL: Rect = (0.0, 0.0, 10.0, 10.0);

    #[test]
    fn plain_mode_joins_lines_and_trims() {
        let blocks = block(vec![
            line(vec![span("ab", CELL, 5.0, (1.0, 0.0), 0, 0)], (1.0, 0.0)),
            line(vec![span("cd", CELL, 5.0, (1.0, 0.0), 0, 0)], (1.0, 0.0)),
        ]);
        assert_eq!(extract_cells(&blocks, CELL, false, false), "ab\ncd");
    }

    #[test]
    fn markdown_mode_wraps_bold_and_joins_with_br() {
        let blocks = block(vec![
            line(
                vec![span("ab", CELL, 5.0, (1.0, 0.0), 0, TEXT_BOLD)],
                (1.0, 0.0),
            ),
            line(vec![span("cd", CELL, 5.0, (1.0, 0.0), 0, 0)], (1.0, 0.0)),
        ]);
        assert_eq!(extract_cells(&blocks, CELL, true, false), "**ab**<br>cd");
    }

    #[test]
    fn a_continued_styling_extends_the_previous_span() {
        // Two bold spans on one line: the second keeps the same markers.
        let blocks = block(vec![line(
            vec![
                span("ab", CELL, 5.0, (1.0, 0.0), 0, TEXT_BOLD),
                span("cd", CELL, 5.0, (1.0, 0.0), 0, TEXT_BOLD),
            ],
            (1.0, 0.0),
        )]);
        assert_eq!(extract_cells(&blocks, CELL, true, false), "**abcd**");
    }

    #[test]
    fn a_char_needs_more_than_half_its_area_to_stay() {
        // The character straddles the right edge: 30 of its 50 area units are
        // inside the cell, above the 25 needed.
        let blocks = block(vec![line(
            vec![span("a", (7.0, 0.0, 12.0, 10.0), 5.0, (1.0, 0.0), 0, 0)],
            (1.0, 0.0),
        )]);
        assert_eq!(extract_cells(&blocks, CELL, false, false), "a");
        // A half-share is not enough: the character is dropped.
        let blocks = block(vec![line(
            vec![span("a", (8.0, 0.0, 12.0, 10.0), 4.0, (1.0, 0.0), 0, 0)],
            (1.0, 0.0),
        )]);
        assert_eq!(extract_cells(&blocks, CELL, false, false), "");
    }

    #[test]
    fn a_zero_area_char_falls_back_to_its_origin() {
        let blocks = block(vec![line(
            vec![span("a", (5.0, 0.0, 5.0, 10.0), 0.0, (1.0, 0.0), 0, 0)],
            (1.0, 0.0),
        )]);
        // The origin (5, 10) is inside the cell.
        assert_eq!(extract_cells(&blocks, CELL, false, false), "a");
    }

    #[test]
    fn strikeout_needs_horizontal_text() {
        let horizontal = block(vec![line(
            vec![span("ab", CELL, 5.0, (1.0, 0.0), 0, TEXT_STRIKEOUT)],
            (1.0, 0.0),
        )]);
        assert_eq!(extract_cells(&horizontal, CELL, true, false), "~~ab~~");
        // Python counts (0, 1) as horizontal too (table.py L389); only a
        // slanted direction drops the markers.
        let slanted = block(vec![line(
            vec![span("ab", CELL, 5.0, (0.707, 0.707), 0, TEXT_STRIKEOUT)],
            (0.707, 0.707),
        )]);
        assert_eq!(extract_cells(&slanted, CELL, true, false), "ab");
    }

    #[test]
    fn clean_escapes_the_source_text() {
        let blocks = block(vec![line(
            vec![span("a&b", CELL, 3.0, (1.0, 0.0), 0, 0)],
            (1.0, 0.0),
        )]);
        assert_eq!(extract_cells(&blocks, CELL, true, true), "a&amp;b");
    }

    /// A 2x2 table: four 10x10 cells, each holding one character.
    fn two_by_two() -> Table {
        let cells = vec![
            (0.0, 0.0, 10.0, 10.0),
            (10.0, 0.0, 20.0, 10.0),
            (0.0, 10.0, 10.0, 20.0),
            (10.0, 10.0, 20.0, 20.0),
        ];
        let header = TableHeader {
            bbox: (0.0, 0.0, 20.0, 10.0),
            cells: cells[..2].iter().map(|c| Some(*c)).collect(),
            names: vec!["left".into(), "right".into()],
            external: false,
        };
        Table::new(&cells, header)
    }

    fn letter(c: char, bbox: Rect) -> super::super::span::Span {
        let mut s = span(&c.to_string(), bbox, 1.0, (1.0, 0.0), 0, 0);
        s.text = c.to_string();
        s.chars.clear();
        s.chars.push(super::super::span::SpanChar {
            c,
            bbox,
            origin: (bbox.0, bbox.3),
        });
        s
    }

    /// One block holding one letter, at `bbox`.
    fn letter_block(c: char, bbox: Rect) -> super::super::span::Block {
        super::super::span::Block {
            bbox,
            lines: vec![super::super::span::Line {
                bbox,
                dir: (1.0, 0.0),
                wmode: 0,
                spans: vec![letter(c, bbox)],
            }],
        }
    }

    /// The four letters, in blocks inset by half a unit so that neighbouring
    /// blocks do not touch: a block only reaches a cell when its bbox
    /// overlaps it, and touching counts as overlapping.
    fn letters() -> Vec<super::super::span::Block> {
        vec![
            letter_block('a', (0.0, 0.0, 10.0, 10.0)),
            letter_block('b', (10.5, 0.0, 20.0, 10.0)),
            letter_block('c', (0.0, 10.5, 10.0, 20.0)),
            letter_block('d', (10.5, 10.5, 20.0, 20.0)),
        ]
    }

    #[test]
    fn an_internal_header_drops_the_first_row() {
        let table = two_by_two();
        assert_eq!(
            table.to_markdown(&letters(), false, true),
            "|left|right|\n|---|---|\n|c|d|\n\n"
        );
    }

    #[test]
    fn an_external_header_keeps_every_row() {
        let mut table = two_by_two();
        table.header.external = true;
        assert_eq!(
            table.to_markdown(&letters(), false, true),
            "|left|right|\n|---|---|\n|a|b|\n|c|d|\n\n"
        );
    }

    #[test]
    fn an_empty_name_becomes_a_column_number() {
        let mut table = two_by_two();
        table.header.names = vec![String::new(), String::new()];
        assert_eq!(
            table.to_markdown(&letters(), false, true),
            "|Col1|Col2|\n|---|---|\n|c|d|\n\n"
        );
    }

    #[test]
    fn fill_empty_copies_a_missing_cell_from_above() {
        // Row 1 holds one cell only, so its second slot is None: the column
        // copy fills it with the value above. An empty cell, by contrast, is
        // the empty string and is never filled.
        let cells = vec![
            (0.0, 0.0, 10.0, 10.0),
            (10.0, 0.0, 20.0, 10.0),
            (0.0, 10.0, 10.0, 20.0),
        ];
        let header = TableHeader {
            bbox: (0.0, 0.0, 20.0, 10.0),
            cells: cells[..2].iter().map(|c| Some(*c)).collect(),
            names: vec!["left".into(), "right".into()],
            external: false,
        };
        let table = Table::new(&cells, header);
        let blocks = vec![
            letter_block('a', (0.0, 0.0, 10.0, 10.0)),
            letter_block('b', (10.5, 0.0, 20.0, 10.0)),
            letter_block('c', (0.0, 10.5, 10.0, 20.0)),
        ];
        assert_eq!(
            table.to_markdown(&blocks, false, true),
            "|left|right|\n|---|---|\n|c|c|\n\n"
        );
        assert_eq!(
            table.to_markdown(&blocks, false, false),
            "|left|right|\n|---|---|\n|c||\n\n"
        );
    }

    #[test]
    fn a_touching_block_still_breaks_the_line() {
        // Verified against pymupdf: a block whose bbox only touches a cell is
        // read, and its line adds a <br> even when no character falls inside.
        let blocks = vec![
            letter_block('a', (0.0, 0.0, 10.0, 10.0)),
            letter_block('b', (10.0, 0.0, 20.0, 10.0)),
        ];
        assert_eq!(extract_cells(&blocks, CELL, true, false), "a<br>");
        assert_eq!(
            extract_cells(&blocks, (10.0, 0.0, 20.0, 10.0), true, false),
            "b"
        );
    }

    fn span_at(y0: f64, y1: f64, flags: u32) -> super::super::span::Span {
        let bbox = (0.0, y0, 10.0, y1);
        let mut s = super::super::span::Span {
            text: "x".into(),
            chars: vec![],
            bbox,
            origin: (0.0, y1),
            size: 10.0,
            flags,
            char_flags: 0,
            font: "F".into(),
            color: 0,
            alpha: 255,
            ascender: 0.8,
            descender: -0.2,
            line: 0,
            block: 0,
            dir: (1.0, 0.0),
        };
        s.text = "x".into();
        s
    }

    #[test]
    fn a_span_within_the_tolerance_folds_into_the_previous_line() {
        // Two spans of the same wrapped header line: the second one starts
        // within y_delta of the previous bottom, so it is absorbed.
        let mut spans = vec![span_at(10.0, 20.0, 0), span_at(12.0, 20.0, 0)];
        let (select, heights, bolds) = header_lines(&mut spans, 3.0);
        assert_eq!(select, vec![20.0]);
        // The folded line keeps the smaller of the two heights.
        assert_eq!(heights, vec![8.0]);
        assert_eq!(bolds, vec![false]);
        assert_eq!(spans[1].bbox, (0.0, 10.0, 10.0, 20.0));
    }

    #[test]
    fn a_far_apart_span_starts_a_new_line() {
        let mut spans = vec![span_at(10.0, 20.0, 0), span_at(0.0, 8.0, 0)];
        let (select, heights, _) = header_lines(&mut spans, 3.0);
        assert_eq!(select, vec![20.0, 8.0]);
        assert_eq!(heights, vec![10.0, 8.0]);
    }

    #[test]
    fn a_gap_over_one_and_a_half_heights_stops_the_walk() {
        // The third span sits 30 units below a 10-unit-tall line.
        let mut spans = vec![
            span_at(10.0, 20.0, 0),
            span_at(0.0, 8.0, 0),
            span_at(-30.0, -22.0, 0),
        ];
        let (select, _, _) = header_lines(&mut spans, 3.0);
        assert_eq!(select, vec![20.0, 8.0]);
    }

    #[test]
    fn going_back_from_bold_to_plain_stops_the_walk() {
        let mut spans = vec![span_at(10.0, 20.0, TEXT_FONT_BOLD), span_at(0.0, 8.0, 0)];
        let (select, _, bolds) = header_lines(&mut spans, 3.0);
        assert_eq!(select, vec![20.0]);
        assert_eq!(bolds, vec![true]);
    }

    fn char_with(c: char, bbox: Rect, flags: u32, char_flags: u32) -> Char {
        Char {
            c,
            origin: (bbox.0, bbox.3),
            bbox,
            size: 10.0,
            font: "F".into(),
            flags,
            char_flags,
            color: 0,
            ascender: 0.8,
            descender: -0.2,
        }
    }

    #[test]
    fn bold_comes_from_either_flag() {
        let chars = vec![
            char_with('a', (0.0, 0.0, 5.0, 5.0), TEXT_FONT_BOLD, 0),
            char_with('b', (0.0, 0.0, 5.0, 5.0), 0, TEXT_BOLD),
        ];
        assert!(row_has_bold(&chars, (0.0, 0.0, 10.0, 10.0)));
        let plain = vec![char_with('a', (0.0, 0.0, 5.0, 5.0), 0, 0)];
        assert!(!row_has_bold(&plain, (0.0, 0.0, 10.0, 10.0)));
    }

    #[test]
    fn a_character_sticking_out_does_not_count() {
        // The character reaches past the right edge of the row.
        let chars = vec![char_with('a', (0.0, 0.0, 15.0, 5.0), TEXT_FONT_BOLD, 0)];
        assert!(!row_has_bold(&chars, (0.0, 0.0, 10.0, 10.0)));
    }

    fn info_at(text: &str, bbox: Rect) -> CharInfo {
        CharInfo {
            text: text.into(),
            x0: bbox.0,
            x1: bbox.2,
            top: bbox.1,
            bottom: bbox.3,
            doctop: bbox.1,
            line_top: None,
            line_x0: None,
            line_x1: None,
            upright: true,
            matrix: (1.0, 0.0, 0.0, 1.0),
            fontname: "F".into(),
            size: 10.0,
            bold: false,
        }
    }

    fn word_at(text: &str, bbox: Rect) -> super::super::words::Word {
        super::super::words::Word {
            text: text.into(),
            x0: bbox.0,
            x1: bbox.2,
            top: bbox.1,
            bottom: bbox.3,
            doctop: bbox.1,
            upright: true,
            direction: 0,
            rotation: 0,
            line_top: None,
            line_x0: None,
            line_x1: None,
        }
    }

    /// A page whose text is whatever the test says it is.
    struct FakePage {
        spans: Vec<super::super::span::Span>,
        words: Vec<super::super::words::Word>,
        names: Vec<(Rect, String)>,
        bg_differs: bool,
    }

    impl FakePage {
        fn new() -> FakePage {
            FakePage {
                spans: vec![],
                words: vec![],
                names: vec![],
                bg_differs: false,
            }
        }
    }

    /// A box the clip touches, which is how pymupdf's clip keeps text.
    fn touches(r: Rect, clip: Rect) -> bool {
        !(r.0 >= clip.2 || r.2 <= clip.0 || r.1 >= clip.3 || r.3 <= clip.1)
    }

    impl HeaderPage for FakePage {
        fn spans(&self, clip: Rect) -> Vec<super::super::span::Span> {
            self.spans
                .iter()
                .filter(|s| touches(s.bbox, clip))
                .cloned()
                .collect()
        }

        fn words(&self, clip: Rect) -> Vec<super::super::words::Word> {
            self.words
                .iter()
                .filter(|w| touches((w.x0, w.top, w.x1, w.bottom), clip))
                .cloned()
                .collect()
        }

        fn textbox(&self, rect: Rect) -> String {
            self.names
                .iter()
                .find(|(r, _)| *r == rect)
                .map(|(_, n)| n.clone())
                .unwrap_or_default()
        }

        fn top_row_bg_color(&self, _: Rect, _: Rect) -> bool {
            self.bg_differs
        }
    }

    /// A 2x2 table whose top row sits at y 100..110.
    fn grid_table() -> Table {
        Table::new(
            &[
                (0.0, 100.0, 10.0, 110.0),
                (10.0, 100.0, 20.0, 110.0),
                (0.0, 110.0, 10.0, 120.0),
                (10.0, 110.0, 20.0, 120.0),
            ],
            TableHeader {
                bbox: (0.0, 100.0, 20.0, 110.0),
                cells: vec![
                    Some((0.0, 100.0, 10.0, 110.0)),
                    Some((10.0, 100.0, 20.0, 110.0)),
                ],
                names: vec![],
                external: false,
            },
        )
    }

    #[test]
    fn the_table_bbox_spans_every_row() {
        assert_eq!(grid_table().bbox(), (0.0, 100.0, 20.0, 120.0));
    }

    #[test]
    fn the_first_row_becomes_the_names_of_an_internal_header() {
        let t = grid_table();
        let infos = vec![
            info_at("A", (1.0, 101.0, 4.0, 108.0)),
            info_at("B", (11.0, 101.0, 14.0, 108.0)),
            // Outside the top row: it belongs to the second row.
            info_at("C", (1.0, 111.0, 4.0, 118.0)),
        ];
        assert_eq!(t.row_texts(&infos), vec!["A", "B"]);
        assert_eq!(t.row_texts(&[]), vec!["", ""]);
    }

    #[test]
    fn a_table_with_one_row_keeps_it_as_its_header() {
        let t = Table::new(
            &[(0.0, 100.0, 10.0, 110.0), (10.0, 100.0, 20.0, 110.0)],
            TableHeader {
                bbox: (0.0, 100.0, 20.0, 110.0),
                cells: vec![
                    Some((0.0, 100.0, 10.0, 110.0)),
                    Some((10.0, 100.0, 20.0, 110.0)),
                ],
                names: vec![],
                external: false,
            },
        );
        let page = FakePage::new();
        let hdr = t.get_header(&page, &[], &[], 3.0).unwrap();
        assert!(!hdr.external);
        assert_eq!(hdr.bbox, (0.0, 100.0, 20.0, 110.0));
    }

    #[test]
    fn a_table_with_one_column_keeps_its_top_row() {
        let t = Table::new(
            &[(0.0, 100.0, 20.0, 110.0), (0.0, 110.0, 20.0, 120.0)],
            TableHeader {
                bbox: (0.0, 100.0, 20.0, 110.0),
                cells: vec![Some((0.0, 100.0, 20.0, 110.0))],
                names: vec![],
                external: false,
            },
        );
        let page = FakePage::new();
        assert!(!t.get_header(&page, &[], &[], 3.0).unwrap().external);
    }

    #[test]
    fn a_second_row_without_cells_keeps_the_top_row() {
        let t = Table {
            rows: vec![
                TableRow {
                    cells: vec![
                        Some((0.0, 100.0, 10.0, 110.0)),
                        Some((10.0, 100.0, 20.0, 110.0)),
                    ],
                    bbox: (0.0, 100.0, 20.0, 110.0),
                },
                TableRow {
                    cells: vec![None, None],
                    bbox: (0.0, 110.0, 20.0, 120.0),
                },
            ],
            header: TableHeader {
                bbox: (0.0, 100.0, 20.0, 110.0),
                cells: vec![],
                names: vec![],
                external: false,
            },
        };
        let page = FakePage::new();
        assert!(!t.get_header(&page, &[], &[], 3.0).unwrap().external);
    }

    #[test]
    fn a_bold_top_row_over_a_plain_second_row_is_the_header() {
        let chars = vec![char_with('a', (1.0, 101.0, 4.0, 108.0), TEXT_FONT_BOLD, 0)];
        let page = FakePage::new();
        assert!(
            !grid_table()
                .get_header(&page, &chars, &[], 3.0)
                .unwrap()
                .external
        );
    }

    #[test]
    fn a_different_background_makes_the_top_row_the_header() {
        let mut page = FakePage::new();
        page.bg_differs = true;
        assert!(
            !grid_table()
                .get_header(&page, &[], &[], 3.0)
                .unwrap()
                .external
        );
    }

    #[test]
    fn nothing_above_the_table_keeps_the_top_row() {
        let page = FakePage::new();
        assert!(
            !grid_table()
                .get_header(&page, &[], &[], 3.0)
                .unwrap()
                .external
        );
    }

    #[test]
    fn text_too_far_above_keeps_the_top_row() {
        let mut page = FakePage::new();
        page.spans = vec![span_at(35.0, 50.0, 0)];
        assert!(
            !grid_table()
                .get_header(&page, &[], &[], 3.0)
                .unwrap()
                .external
        );
    }

    #[test]
    fn a_word_crossing_a_column_border_keeps_the_top_row() {
        let mut page = FakePage::new();
        page.spans = vec![span_at(80.0, 95.0, 0)];
        page.words = vec![word_at("Col", (0.0, 85.0, 15.0, 95.0))];
        assert!(
            !grid_table()
                .get_header(&page, &[], &[], 3.0)
                .unwrap()
                .external
        );
    }

    #[test]
    fn the_lines_above_become_an_external_header() {
        let mut page = FakePage::new();
        page.spans = vec![span_at(80.0, 95.0, 0)];
        page.words = vec![word_at("Col", (0.0, 85.0, 5.0, 95.0))];
        page.names = vec![
            ((0.0, 85.0, 10.0, 100.0), "Col  A".into()),
            ((10.0, 85.0, 20.0, 100.0), "Col B\n".into()),
        ];
        let hdr = grid_table().get_header(&page, &[], &[], 3.0).unwrap();
        assert!(hdr.external);
        // The top of the header is the top of the lowest word above the table.
        assert_eq!(hdr.bbox, (0.0, 85.0, 20.0, 100.0));
        assert_eq!(
            hdr.cells,
            vec![
                Some((0.0, 85.0, 10.0, 100.0)),
                Some((10.0, 85.0, 20.0, 100.0))
            ]
        );
        // Line breaks become spaces and doubled spaces are folded away.
        assert_eq!(hdr.names, vec!["Col A", "Col B"]);
    }

    #[test]
    fn only_five_lines_above_can_make_an_external_header() {
        let mut page = FakePage::new();
        // Six lines, 20pt apart: the sixth is dropped by the cap.
        page.spans = vec![
            span_at(80.0, 95.0, 0),
            span_at(60.0, 75.0, 0),
            span_at(40.0, 55.0, 0),
            span_at(20.0, 35.0, 0),
            span_at(0.0, 15.0, 0),
            span_at(-20.0, -5.0, 0),
        ];
        page.words = vec![
            word_at("a", (0.0, 85.0, 5.0, 95.0)),
            word_at("b", (0.0, 65.0, 5.0, 75.0)),
            word_at("c", (0.0, 45.0, 5.0, 55.0)),
            word_at("d", (0.0, 25.0, 5.0, 35.0)),
            word_at("e", (0.0, 15.0, 5.0, 25.0)),
            word_at("f", (0.0, -15.0, 5.0, -5.0)),
        ];
        let hdr = grid_table().get_header(&page, &[], &[], 3.0).unwrap();
        assert!(hdr.external);
        // The word of the sixth line is outside the clip, so it cannot lift
        // the header above y=15.
        assert_eq!(hdr.bbox, (0.0, 15.0, 20.0, 100.0));
    }
}
