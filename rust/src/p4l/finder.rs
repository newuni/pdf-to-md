//! `make_edges` and `TableFinder`: the page's vector graphics turned into the
//! table grid the cell finder consumes.
//!
//! Port of `pymupdf/table.py`. The rag path always runs the
//! `lines_strict` strategy with `use_layout=False` and `refine=False`, so the
//! explicit-line, text-based and layout branches are not carried here.

use super::drawings::{Drawing, Item, Kind};
use super::edges::{Edge, ObjectType, Orientation, filter_edges, merge_edges};
use super::rect::{Rect, join};
use super::table::CharInfo;

/// The tolerances the rag path runs with: every one of them is 3.
pub struct Settings {
    /// `snap_x_tolerance`.
    pub snap_x: f64,
    /// `snap_y_tolerance`.
    pub snap_y: f64,
    /// `join_x_tolerance`.
    pub join_x: f64,
    /// `join_y_tolerance`.
    pub join_y: f64,
    /// `edge_min_length`.
    pub edge_min_length: f64,
    /// `intersection_tolerance`, used for both axes.
    pub intersection: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            snap_x: 3.0,
            snap_y: 3.0,
            join_x: 3.0,
            join_y: 3.0,
            edge_min_length: 3.0,
            intersection: 3.0,
        }
    }
}

/// `_is_line_like`: a rectangle thin enough to simulate a single line.
fn is_line_like(rect: Rect, min_length: f64) -> bool {
    let w = (rect.2 - rect.0).abs();
    let h = (rect.3 - rect.1).abs();
    (w <= min_length && w < h) || (h <= min_length && h < w)
}

/// `_is_batched_rule`: a thin rectangle batched inside a large fill path.
fn is_batched_rule(rect: Rect, min_length: f64) -> bool {
    let w = (rect.2 - rect.0).abs();
    let h = (rect.3 - rect.1).abs();
    is_line_like(rect, min_length) && w.max(h) > min_length
}

/// `chars_in_rect`: does any character lie wholly inside `rect`?
fn chars_in_rect(chars: &[CharInfo], rect: Rect) -> bool {
    chars.iter().any(|c| {
        rect.0 <= c.x0 && c.x1 <= rect.2 && rect.1 <= c.top && rect.3 >= c.bottom
    })
}

/// `are_neighbors` of `make_edges`: the two rects come within the snap
/// tolerance of one another, in either role.
fn are_neighbors(r1: Rect, r2: Rect, snap_x: f64, snap_y: f64) -> bool {
    let x = snap_x;
    let y = snap_y;
    let forwards = (r2.0 - x <= r1.0 && r1.0 <= r2.2 + x || r2.0 - x <= r1.2 && r1.2 <= r2.2 + x)
        && (r2.1 - y <= r1.1 && r1.1 <= r2.3 + y || r2.1 - y <= r1.3 && r1.3 <= r2.3 + y);
    let backwards = (r1.0 - x <= r2.0 && r2.0 <= r1.2 + x || r1.0 - x <= r2.2 && r2.2 <= r1.2 + x)
        && (r1.1 - y <= r2.1 && r2.1 <= r1.3 + y || r1.1 - y <= r2.3 && r2.3 <= r1.3 + y);
    forwards || backwards
}

/// `is_parallel`: is the segment axis-parallel within the snap tolerance?
fn is_parallel(p1: (f64, f64), p2: (f64, f64), snap_x: f64, snap_y: f64) -> bool {
    (p1.0 - p2.0).abs() <= snap_x || (p1.1 - p2.1).abs() <= snap_y
}

/// `make_line`: two points as one edge, clipped to `clip`.
fn make_line(
    p1: (f64, f64),
    p2: (f64, f64),
    clip: Rect,
    page_height: f64,
    doctop_basis: f64,
    s: &Settings,
) -> Option<Edge> {
    if !is_parallel(p1, p2, s.snap_x, s.snap_y) {
        return None;
    }
    let mut x0 = p1.0.min(p2.0);
    let mut x1 = p1.0.max(p2.0);
    let mut y0 = p1.1.min(p2.1);
    let mut y1 = p1.1.max(p2.1);
    if x0 > clip.2 || x1 < clip.0 || y0 > clip.3 || y1 < clip.1 {
        return None;
    }
    if x0 < clip.0 {
        x0 = clip.0;
    }
    if x1 > clip.2 {
        x1 = clip.2;
    }
    if y0 < clip.1 {
        y0 = clip.1;
    }
    if y1 > clip.3 {
        y1 = clip.3;
    }
    let width = x1 - x0;
    let height = y1 - y0;
    if width == 0.0 && height == 0.0 {
        return None;
    }
    let top = y0;
    let bottom = y1;
    Some(Edge {
        x0,
        x1,
        top,
        bottom,
        width,
        height,
        orientation: if top == bottom {
            Orientation::H
        } else {
            Orientation::V
        },
        object_type: ObjectType::Line,
        doctop: top + doctop_basis,
        y0: Some(page_height - y0),
        y1: Some(page_height - y1),
    })
}

/// `clean_graphics`: the paths worth looking at, plus the bounding boxes of
/// the graphics that may contribute an enveloping border.
fn clean_graphics(
    drawings: &[Drawing],
    chars: &[CharInfo],
    s: &Settings,
) -> (Vec<Rect>, Vec<Drawing>) {
    let mut paths: Vec<Drawing> = Vec::new();
    let mut bbox_paths: Vec<Drawing> = Vec::new();
    for p in drawings {
        // A fill-only path is not a rule, unless every one of its items is:
        // producers batch hundreds of thin rules into a single fill.
        let invisible_fs = p.kind == Kind::Both
            && p.fill == p.color
            && p.fill_opacity == 1.0
            && p.stroke_opacity == 1.0;
        let w = (p.rect.2 - p.rect.0).abs();
        let h = (p.rect.3 - p.rect.1).abs();
        if (p.kind == Kind::Fill || invisible_fs) && w > s.snap_x && h > s.snap_y {
            let items: Vec<Item> = p
                .items
                .iter()
                .filter(|i| matches!(i, Item::Rect(r) if is_batched_rule(*r, s.edge_min_length)))
                .cloned()
                .collect();
            if !items.is_empty() {
                let mut line_path = p.clone();
                line_path.items = items;
                paths.push(line_path);
            }
            continue;
        }
        paths.push(p.clone());
        bbox_paths.push(p.clone());
    }

    let mut prects = sort_by_bottom(&dedup_rects(
        &bbox_paths.iter().map(|p| p.rect).collect::<Vec<Rect>>(),
    ));
    let mut new_rects: Vec<Rect> = Vec::new();
    while !prects.is_empty() {
        let mut prect0 = prects[0];
        let mut repeat = true;
        while repeat {
            repeat = false;
            let mut i = prects.len();
            while i > 1 {
                i -= 1;
                if are_neighbors(prect0, prects[i], s.snap_x, s.snap_y) {
                    prect0 = join(&[prect0, prects[i]]).unwrap_or(prect0);
                    prects.remove(i);
                    repeat = true;
                }
            }
        }
        if chars_in_rect(chars, prect0) {
            new_rects.push(prect0);
        }
        prects.remove(0);
    }
    (new_rects, paths)
}

/// `sorted(set(rects), key=(y1, x0))`.
fn sort_by_bottom(rects: &[Rect]) -> Vec<Rect> {
    let mut out = rects.to_vec();
    out.sort_by(|a, b| {
        (a.3, a.0)
            .partial_cmp(&(b.3, b.0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out
}

/// `set(rects)`: keep the first of every repeated value.
fn dedup_rects(rects: &[Rect]) -> Vec<Rect> {
    let mut out: Vec<Rect> = Vec::with_capacity(rects.len());
    for r in rects {
        if !out.contains(r) {
            out.push(*r);
        }
    }
    out
}

/// `make_edges`: every line of every path, plus the border of every
/// enveloping bbox.
pub fn make_edges(
    page_rect: Rect,
    clip: Rect,
    page_index: usize,
    drawings: &[Drawing],
    chars: &[CharInfo],
    s: &Settings,
) -> Vec<Edge> {
    let page_height = (page_rect.3 - page_rect.1).abs();
    let doctop_basis = page_index as f64 * page_height;
    let (bboxes, paths) = clean_graphics(drawings, chars, s);
    let mut edges: Vec<Edge> = Vec::new();

    for p in &paths {
        let mut items = p.items.clone();
        // A closed path gains the segment joining its last and first points.
        if p.close_path.unwrap_or(false)
            && matches!(items.first(), Some(Item::Line { .. }))
            && matches!(items.last(), Some(Item::Line { .. }))
        {
            if let (Some(Item::Line { p1, .. }), Some(Item::Line { p0: q0, .. })) =
                (items.last(), items.first())
            {
                items.push(Item::Line {
                    p0: *p1,
                    p1: *q0,
                });
            }
        }
        for item in &items {
            match item {
                Item::Line { p0, p1 } => {
                    if let Some(e) = make_line(
                        *p0,
                        *p1,
                        clip,
                        page_height,
                        doctop_basis,
                        s,
                    ) {
                        edges.push(e);
                    }
                }
                Item::Rect(r) => {
                    let rect = normalize(*r);
                    if is_line_like(rect, s.edge_min_length) {
                        // A thin rectangle stands for the line down its middle.
                        let (p1, p2) = if (rect.2 - rect.0).abs() < (rect.3 - rect.1).abs() {
                            let x = ((rect.2 + rect.0) / 2.0).abs();
                            ((x, rect.1), (x, rect.3))
                        } else {
                            let y = ((rect.3 + rect.1) / 2.0).abs();
                            ((rect.0, y), (rect.2, y))
                        };
                        if let Some(e) = make_line(
                            p1,
                            p2,
                            clip,
                            page_height,
                            doctop_basis,
                            s,
                        ) {
                            edges.push(e);
                        }
                        continue;
                    }
                    let tl = (rect.0, rect.1);
                    let tr = (rect.2, rect.1);
                    let bl = (rect.0, rect.3);
                    let br = (rect.2, rect.3);
                    for (a, b) in [(tl, bl), (bl, br), (br, tr), (tr, tl)] {
                        if let Some(e) = make_line(
                            a,
                            b,
                            clip,
                            page_height,
                            doctop_basis,
                            s,
                        ) {
                            edges.push(e);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // The border of every enveloping bbox, drawn with a default path.
    for bbox in &bboxes {
        let tl = (bbox.0, bbox.1);
        let tr = (bbox.2, bbox.1);
        let bl = (bbox.0, bbox.3);
        let br = (bbox.2, bbox.3);
        for (a, b) in [(tl, tr), (bl, br), (tl, bl), (tr, br)] {
            if let Some(e) = make_line(a, b, clip, page_height, doctop_basis, s) {
                edges.push(e);
            }
        }
    }
    edges
}

/// `(x0, y0, x1, y1)` with the corners ordered.
fn normalize(r: Rect) -> Rect {
    (r.0.min(r.2), r.1.min(r.3), r.0.max(r.2), r.1.max(r.3))
}

/// `TableFinder.get_edges`: the page's edges, merged and long enough.
pub fn get_edges(edges: &[Edge], s: &Settings) -> Vec<Edge> {
    let v = filter_edges(edges, Some(Orientation::V), Some(ObjectType::Line), 1.0);
    let h = filter_edges(edges, Some(Orientation::H), Some(ObjectType::Line), 1.0);
    let mut all = v.clone();
    all.extend(h.clone());
    let merged = merge_edges(
        &all,
        s.snap_x,
        s.snap_y,
        s.join_x,
        s.join_y,
    );
    filter_edges(&merged, None, None, s.edge_min_length)
}

/// `find_tables` with `strategy="lines_strict"`: the page's tables.
///
/// `chars` are the pdfminer records `make_edges` reads; `text` are the page's
/// characters, which `cells_to_tables` consults to drop the empty candidates.
pub fn find_tables(
    page_rect: Rect,
    clip: Rect,
    page_index: usize,
    drawings: &[Drawing],
    chars: &[CharInfo],
    text: &[super::text::Char],
    s: &Settings,
) -> Vec<Vec<Rect>> {
    let edges = make_edges(page_rect, clip, page_index, drawings, chars, s);
    let edges = get_edges(&edges, s);
    let intersections = super::edges::edges_to_intersections(
        &edges,
        s.intersection,
        s.intersection,
    );
    let cells = super::table::intersections_to_cells(&intersections);
    super::table::cells_to_tables(&cells, text)
}

