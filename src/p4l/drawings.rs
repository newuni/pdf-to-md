//! `get_drawings`: the page's vector graphics, as the table stages see them.
//!
//! MuPDF's page device buffers the path operators (`re`, `l`, `c`, `h`) and,
//! when the path is painted, hands out one dictionary per path object. The rag
//! path reads that dictionary in three places: `clean_graphics`/`make_edges`
//! (the table grid), `column_boxes` (column detection) and `is_significant`
//! (image bounding boxes). This module reproduces the same records from the
//! content stream, so the binary needs no MuPDF at runtime.
//!
//! Only the fields those consumers read are reproduced: the path rect, its
//! items, how it was painted, the fill and stroke colours, the line width and
//! the `closePath` flag.

use super::headers::py_round;
use super::rect::Rect;
use super::text::transform_point;

/// One path segment, with its points already in page coordinates.
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    /// `("l", p0, p1)`.
    Line { p0: (f64, f64), p1: (f64, f64) },
    /// `("re", Rect)`: a rectangle item, normalised.
    Rect(Rect),
    /// `("c", p0, p1, p2, p3)`.
    Curve([(f64, f64); 4]),
    /// `("qu", p0, p1, p2, p3)`: a shading quad.
    Quad([(f64, f64); 4]),
}

/// How a path was painted, mirroring `pathdict["type"]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// `f`: filled only.
    Fill,
    /// `s`: stroked only.
    Stroke,
    /// `fs`: filled and stroked.
    Both,
}

/// One painted path.
#[derive(Debug, Clone, PartialEq)]
pub struct Drawing {
    /// Bounding box of every point of the path.
    pub rect: Rect,
    /// The segments, in the order they were added.
    pub items: Vec<Item>,
    /// Fill, stroke or both.
    pub kind: Kind,
    /// `pathdict["fill"]`, absent for stroke-only paths.
    pub fill: Option<[f64; 3]>,
    /// `pathdict["color"]`, absent for fill-only paths.
    pub color: Option<[f64; 3]>,
    /// `pathdict["width"]`: the line width when stroking, else 0.
    pub width: f64,
    /// `pathdict["closePath"]`: absent for a fill-only path with no `h`, and
    /// otherwise whether the subpath closed onto its first point.
    pub close_path: Option<bool>,
    /// `pathdict["fill_opacity"]`.
    pub fill_opacity: f64,
    /// `pathdict["stroke_opacity"]`.
    pub stroke_opacity: f64,
}

/// `p["rect"]`: the union of every point of the path's items.
fn items_bbox(items: &[Item]) -> Rect {
    let mut acc = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    for item in items {
        for (x, y) in item_points(item) {
            acc.0 = acc.0.min(x);
            acc.1 = acc.1.min(y);
            acc.2 = acc.2.max(x);
            acc.3 = acc.3.max(y);
        }
    }
    acc
}

/// The points of one item, none for a closepath.
fn item_points(item: &Item) -> Vec<(f64, f64)> {
    match item {
        Item::Line { p0, p1 } => vec![*p0, *p1],
        Item::Rect(r) => vec![(r.0, r.1), (r.2, r.3)],
        Item::Curve(pts) | Item::Quad(pts) => pts.to_vec(),
    }
}

/// What the collector needs from the graphics state at paint time.
pub trait Paint {
    /// The current fill colour, as `pathdict["fill"]`.
    fn fill(&self) -> Option<[f64; 3]>;
    /// The current stroke colour, as `pathdict["color"]`.
    fn stroke(&self) -> Option<[f64; 3]>;
    /// `ca`: the fill opacity.
    fn fill_opacity(&self) -> f64;
    /// `CA`: the stroke opacity.
    fn stroke_opacity(&self) -> f64;
    /// The line width set by `W`.
    fn line_width(&self) -> f64;
    /// The current CTM, applied to every new point.
    fn ctm(&self) -> [f64; 6];
}

/// Buffers path segments between paint operators, the way MuPDF's page device
/// does.
#[derive(Default)]
pub struct Collector {
    items: Vec<Item>,
    /// The `h` operator's verdict, which only a closepath sets.
    close_path: Option<bool>,
    /// The paths painted so far.
    drawings: Vec<Drawing>,
    /// The current point, the start of every curve item.
    last: Option<(f64, f64)>,
    /// The mediabox top, which turns the device's y-up coordinates into the
    /// y-down ones `get_drawings` reports: MuPDF's page transform is
    /// `[1, 0, 0, -1, -x0, y1]`.
    flip: f64,
    /// The start of the current subpath, which a closepath closes onto.
    first: Option<(f64, f64)>,
    /// Whether a moveto has started the current subpath.
    have_move: bool,
    /// The number of consecutive line items, which a closepath of three turns
    /// into one rectangle.
    line_count: i32,
    /// The quad the fourth consecutive line completed, kept until a paint
    /// decides whether a fill-only path collapses it.
    quad: Option<(Item, usize)>,
}

impl Collector {
    pub fn new(flip: f64) -> Self {
        Self {
            flip,
            ..Self::default()
        }
    }

    /// One device point, in the y-down coordinates `get_drawings` reports.
    fn top(&self, p: (f64, f64), ctm: [f64; 6]) -> (f64, f64) {
        let p = transform_point(p, ctm);
        (p.0, self.flip - p.1)
    }

    /// `re x y w h`: one rectangle item, plus the four corners it implies.
    pub fn rect(&mut self, x: f64, y: f64, w: f64, h: f64, ctm: [f64; 6]) {
        let (x0, y0) = self.top((x, y), ctm);
        let (x1, y1) = self.top((x + w, y + h), ctm);
        self.items
            .push(Item::Rect((x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1))));
        self.last = Some((x1, y1));
        self.line_count = 0;
        self.quad = None;
    }

    /// `m x y`: moves to a point, starting a new subpath.
    pub fn move_to(&mut self, p: (f64, f64), ctm: [f64; 6]) {
        self.last = Some(self.top(p, ctm));
        self.first = self.last;
        self.have_move = true;
        self.line_count = 0;
        self.quad = None;
    }

    /// `l x y`: a segment from the current point.
    pub fn line(&mut self, p: (f64, f64), ctm: [f64; 6]) {
        let end = self.top(p, ctm);
        let start = self.last.unwrap_or(end);
        self.items.push(Item::Line { p0: start, p1: end });
        self.last = Some(end);
        self.line_count += 1;
        // `jm_checkquad` runs on the fourth consecutive line, but only a
        // stroked path keeps the result: a fill-only path is left alone.
        if self.line_count == 4 {
            self.quad = check_quad(&self.items);
        }
    }

    /// `c x1 y1 x2 y2 x3 y3`: a curve, whose first point is the current one.
    pub fn curve(&mut self, pts: [(f64, f64); 3], ctm: [f64; 6]) {
        let start = self.last.unwrap_or_else(|| self.top(pts[0], ctm));
        let out = [
            start,
            self.top(pts[0], ctm),
            self.top(pts[1], ctm),
            self.top(pts[2], ctm),
        ];
        self.items.push(Item::Curve(out));
        self.last = Some(out[3]);
        self.line_count = 0;
        self.quad = None;
    }

    /// `h`: closes the current subpath.
    ///
    /// Three consecutive lines forming a rectangle collapse into one `re`
    /// item; otherwise the subpath gains the segment back to its first point,
    /// unless it already ends there.
    pub fn close(&mut self) {
        if self.line_count == 3 {
            if let Some((item, n, end)) = check_rect(&self.items) {
                let start = self.items.len() - n;
                self.items
                    .splice(start..self.items.len(), std::iter::once(item));
                self.last = Some(end);
                self.line_count = 0;
                self.quad = None;
                return;
            }
        }
        self.line_count = 0;
        self.quad = None;
        if self.have_move {
            if self.last != self.first {
                if let (Some(from), Some(to)) = (self.last, self.first) {
                    self.items.push(Item::Line { p0: from, p1: to });
                }
                self.last = self.first;
            }
            self.close_path = Some(false);
        } else {
            self.close_path = Some(true);
        }
    }

    /// `W` / `W*`: the buffered path becomes a clip, which `get_drawings`
    /// never reports, so it is dropped here.
    pub fn clip(&mut self) {
        std::mem::take(&mut self.items);
        std::mem::take(&mut self.close_path);
        self.last = None;
        self.first = None;
        self.have_move = false;
        self.line_count = 0;
        self.quad = None;
    }

    /// A paint operator: hand out the buffered path, then start over.
    ///
    /// Keep one painted path, upgrading the previous fill when a stroke of
    /// the very same items follows it.
    pub fn paint(&mut self, kind: Kind, gs: &impl Paint) {
        if self.items.is_empty() {
            return;
        }
        let stroked = kind != Kind::Fill;
        // A fill-only path never collapses its four lines into a quad.
        if kind == Kind::Fill {
            self.quad = None;
        }
        let mut items = std::mem::take(&mut self.items);
        if let Some((item, n)) = self.quad.take() {
            let start = items.len() - n;
            items.splice(start..items.len(), std::iter::once(item));
        }
        // A stroked path always reports the flag, defaulting to `False`.
        let mut close_path = std::mem::take(&mut self.close_path);
        if stroked && close_path.is_none() {
            close_path = Some(false);
        }
        let drawing = Drawing {
            rect: items_bbox(&items),
            items,
            kind,
            fill: match kind {
                Kind::Stroke => None,
                _ => gs.fill(),
            },
            color: match kind {
                Kind::Fill => None,
                _ => gs.stroke(),
            },
            width: if stroked { gs.line_width() } else { 0.0 },
            close_path,
            fill_opacity: gs.fill_opacity(),
            stroke_opacity: gs.stroke_opacity(),
        };
        // `jm_append_merge`: a stroke of the very items a fill just reported
        // upgrades that fill into one `fs` path, instead of adding a second.
        if let Some(prev) = self.drawings.last_mut() {
            if prev.kind == Kind::Fill && kind == Kind::Stroke && prev.items == drawing.items {
                prev.kind = Kind::Both;
                prev.color = drawing.color;
                prev.width = drawing.width;
                prev.stroke_opacity = drawing.stroke_opacity;
                if prev.close_path.is_none() {
                    prev.close_path = drawing.close_path;
                }
                return;
            }
        }
        self.drawings.push(drawing);
    }

    /// Every path painted so far, in the order they were painted.
    pub fn take(&mut self) -> Vec<Drawing> {
        std::mem::take(&mut self.drawings)
    }
}

/// `jm_checkrect`: the last three lines as one rectangle item, plus the point
/// the path ends on.
///
/// MuPDF decomposes a rectangle as three lines, so the fourth side is implied:
/// the first line runs `ll` to `lr` and the third runs `ul` to `ur`.
fn check_rect(items: &[Item]) -> Option<(Item, usize, (f64, f64))> {
    let start = items.len().checked_sub(3)?;
    let Item::Line { p0: ll, p1: lr, .. } = items[start] else {
        return None;
    };
    let Item::Line { p0: ur, p1: ul, .. } = items[start + 2] else {
        return None;
    };
    if ll.1 != lr.1 || ll.0 != ul.0 || ur.1 != ul.1 || ur.0 != lr.0 {
        return None;
    }
    let rect = if ul.1 < lr.1 {
        (ul.0, ul.1, lr.0, lr.1)
    } else {
        (ll.0, ll.1, ur.0, ur.1)
    };
    Some((Item::Rect(rect), 3, ll))
}

/// `jm_checkquad`: the last four lines as one quad item.
///
/// The lines already form a polyline, so the fourth one has to end where the
/// first began; `("qu", (ul, ur, ll, lr))` holds the four start points.
fn check_quad(items: &[Item]) -> Option<(Item, usize)> {
    let start = items.len().checked_sub(4)?;
    let mut pts = [(0.0, 0.0); 4];
    let mut end = (0.0, 0.0);
    for (slot, item) in pts.iter_mut().zip(&items[start..]) {
        let Item::Line { p0, p1, .. } = item else {
            return None;
        };
        *slot = *p0;
        end = *p1;
    }
    if end != pts[0] {
        return None;
    }
    // `fz_make_quad` is fed the four start points in polyline order, and the
    // item reports them as `(ul, ur, ll, lr)`.
    Some((Item::Quad([pts[0], pts[3], pts[1], pts[2]]), 4))
}

/// `are_neighbors`: do two path rects come within `delta` of each other?
///
/// Both rects are normalised first, so a path drawn right-to-left still counts.
fn are_neighbors(r1: Rect, r2: Rect, delta_x: f64, delta_y: f64) -> bool {
    let (a0, a1) = if r1.0 <= r1.2 {
        (r1.0, r1.2)
    } else {
        (r1.2, r1.0)
    };
    let (b0, b1) = if r1.1 <= r1.3 {
        (r1.1, r1.3)
    } else {
        (r1.3, r1.1)
    };
    let (c0, c1) = if r2.0 <= r2.2 {
        (r2.0, r2.2)
    } else {
        (r2.2, r2.0)
    };
    let (d0, d1) = if r2.1 <= r2.3 {
        (r2.1, r2.3)
    } else {
        (r2.3, r2.1)
    };
    !(a1 < c0 - delta_x || a0 > c1 + delta_x || b1 < d0 - delta_y || b0 > d1 + delta_y)
}

/// `cluster_drawings`: wrap neighbouring vector graphics into bounding boxes.
///
/// `parea` is the page area to consider, the tolerances the neighbourhood
/// threshold and `final_filter` drops the boxes too thin to be line art.
pub fn cluster_drawings(
    drawings: &[Drawing],
    parea: Rect,
    delta_x: f64,
    delta_y: f64,
    final_filter: bool,
) -> Vec<Rect> {
    let paths: Vec<Rect> = drawings
        .iter()
        .filter(|d| {
            d.rect.0 >= parea.0 && d.rect.2 <= parea.2 && d.rect.1 >= parea.1 && d.rect.3 <= parea.3
        })
        .map(|d| d.rect)
        .collect();
    let mut prects = sort_rects(&paths);
    let mut new_rects: Vec<Rect> = Vec::new();
    while !prects.is_empty() {
        let mut r = prects[0];
        let mut repeat = true;
        while repeat {
            repeat = false;
            // `range(len-1, 0, -1)`: the head at index 0 is never a candidate.
            let mut i = prects.len();
            while i > 1 {
                i -= 1;
                if are_neighbors(prects[i], r, delta_x, delta_y) {
                    r = super::rect::join(&[r, prects[i]]).unwrap_or(r);
                    prects.remove(i);
                    repeat = true;
                }
            }
        }
        new_rects.push(r);
        prects.remove(0);
        prects = sort_rects(&dedup(&prects));
    }
    let mut out = sort_rects(&dedup(&new_rects));
    if !final_filter {
        return out;
    }
    out.retain(|r| (r.2 - r.0).abs() > delta_x && (r.3 - r.1).abs() > delta_y);
    out
}

/// `is_significant`: does `box` hold path art rather than a flat grid?
///
/// A box whose paths are all the same width or height is a rule, not a picture.
pub fn is_significant(box_: Rect, paths: &[Drawing]) -> bool {
    let w = (box_.2 - box_.0).abs();
    let h = (box_.3 - box_.1).abs();
    let d = if w > h { w * 0.025 } else { h * 0.025 };
    let nbox = (box_.0 + d, box_.1 + d, box_.2 - d, box_.3 - d);
    let my_paths: Vec<Rect> = paths
        .iter()
        .map(|p| p.rect)
        .filter(|r| super::rect::contains(box_, *r) && *r != box_)
        .collect();
    let mut widths: Vec<i32> = my_paths
        .iter()
        .map(|r| py_round((r.2 - r.0).abs()))
        .collect();
    widths.push(py_round(w));
    let mut heights: Vec<i32> = my_paths
        .iter()
        .map(|r| py_round((r.3 - r.1).abs()))
        .collect();
    heights.push(py_round(h));
    widths.sort_unstable();
    widths.dedup();
    heights.sort_unstable();
    heights.dedup();
    if widths.len() == 1 || heights.len() == 1 {
        return false;
    }
    // The two `pass` branches of the original are no-ops, so a path counts as
    // soon as it is non-empty and reaches the interior of `nbox`.
    my_paths.iter().any(|rect| {
        let inter = super::rect::intersect(*rect, nbox);
        !super::rect::is_empty(*rect) && !super::rect::is_empty(inter)
    })
}

/// `sorted(set(rects), key=(y1, x0))`: value-dedup, then that order.
fn sort_rects(rects: &[Rect]) -> Vec<Rect> {
    let mut out = dedup(rects);
    out.sort_by(|a, b| {
        (a.3, a.0)
            .partial_cmp(&(b.3, b.0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out
}

/// `set(rects)`: keep the first of every repeated value.
fn dedup(rects: &[Rect]) -> Vec<Rect> {
    let mut out: Vec<Rect> = Vec::with_capacity(rects.len());
    for r in rects {
        if !out.contains(r) {
            out.push(*r);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::text::concat;
    use super::*;

    /// A graphics state that reports fixed values, so each test isolates one
    /// operator.
    struct Fake {
        ctm: [f64; 6],
    }

    impl Fake {
        fn new() -> Self {
            Self {
                ctm: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            }
        }
    }

    impl Paint for Fake {
        fn fill(&self) -> Option<[f64; 3]> {
            Some([1.0, 0.0, 0.0])
        }
        fn stroke(&self) -> Option<[f64; 3]> {
            Some([0.0, 1.0, 0.0])
        }
        fn fill_opacity(&self) -> f64 {
            1.0
        }
        fn stroke_opacity(&self) -> f64 {
            0.5
        }
        fn line_width(&self) -> f64 {
            1.47
        }
        fn ctm(&self) -> [f64; 6] {
            self.ctm
        }
    }

    #[test]
    fn a_rect_item_is_normalised_and_carries_its_own_bbox() {
        let mut c = Collector::new(100.0);
        let gs = Fake::new();
        c.rect(10.0, 20.0, 30.0, 40.0, gs.ctm);
        c.rect(5.0, 5.0, -3.0, -3.0, gs.ctm);
        c.paint(Kind::Fill, &gs);
        let d = c.drawings.last().expect("one path").clone();
        assert_eq!(d.items.len(), 2);
        assert_eq!(d.items[0], Item::Rect((10.0, 40.0, 40.0, 80.0)));
        assert_eq!(d.items[1], Item::Rect((2.0, 95.0, 5.0, 98.0)));
        assert_eq!(
            d.rect,
            (2.0, 40.0, 40.0, 98.0),
            "the path rect spans both items"
        );
    }

    #[test]
    fn a_fill_path_has_no_stroke_colour_and_no_line_width() {
        let mut c = Collector::new(100.0);
        let gs = Fake::new();
        c.move_to((1.0, 2.0), gs.ctm);
        c.line((3.0, 4.0), gs.ctm);
        c.paint(Kind::Fill, &gs);
        let d = c.drawings.last().expect("one path").clone();
        assert_eq!(d.fill, Some([1.0, 0.0, 0.0]));
        assert_eq!(d.color, None, "fill-only paths carry no stroke colour");
        assert_eq!(d.width, 0.0, "fill-only paths report no line width");
        assert_eq!(d.kind, Kind::Fill);
    }

    #[test]
    fn a_stroke_path_has_no_fill_colour_and_reports_the_line_width() {
        let mut c = Collector::new(100.0);
        let gs = Fake::new();
        c.move_to((1.0, 2.0), gs.ctm);
        c.line((3.0, 4.0), gs.ctm);
        c.paint(Kind::Stroke, &gs);
        let d = c.drawings.last().expect("one path").clone();
        assert_eq!(d.color, Some([0.0, 1.0, 0.0]));
        assert_eq!(d.fill, None);
        assert_eq!(d.width, 1.47);
        assert_eq!(d.fill_opacity, 1.0);
        assert_eq!(d.stroke_opacity, 0.5);
    }

    #[test]
    fn a_filled_and_stroked_path_carries_both_colours() {
        let mut c = Collector::new(100.0);
        let gs = Fake::new();
        c.rect(0.0, 0.0, 10.0, 10.0, gs.ctm);
        c.paint(Kind::Both, &gs);
        let d = c.drawings.last().expect("one path").clone();
        assert_eq!(d.kind, Kind::Both);
        assert_eq!(d.fill, Some([1.0, 0.0, 0.0]));
        assert_eq!(d.color, Some([0.0, 1.0, 0.0]));
        assert_eq!(d.width, 1.47);
    }

    #[test]
    fn points_are_transformed_by_the_current_ctm() {
        let mut c = Collector::new(100.0);
        let gs = Fake {
            ctm: concat(
                [2.0, 0.0, 0.0, 3.0, 10.0, 20.0],
                [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            ),
        };
        c.move_to((1.0, 1.0), gs.ctm);
        c.line((2.0, 0.0), gs.ctm);
        c.paint(Kind::Stroke, &gs);
        let d = c.drawings.last().expect("one path").clone();
        assert_eq!(
            d.items[0],
            Item::Line {
                p0: (12.0, 77.0),
                p1: (14.0, 80.0),
            },
            "the CTM scales and translates every point, then the page flips y"
        );
    }

    #[test]
    fn painting_resets_the_buffer_so_the_next_path_starts_empty() {
        let mut c = Collector::new(100.0);
        let gs = Fake::new();
        c.move_to((0.0, 0.0), gs.ctm);
        c.line((1.0, 1.0), gs.ctm);
        c.paint(Kind::Fill, &gs);
        c.paint(Kind::Fill, &gs);
        assert_eq!(c.drawings.len(), 1, "nothing left to paint");
    }

    #[test]
    fn a_closepath_marks_the_path_and_contributes_no_points() {
        let mut c = Collector::new(200.0);
        let gs = Fake::new();
        // `0 0 m / 1 1 l / h`, the case MuPDF reports as closePath.
        c.move_to((0.0, 0.0), gs.ctm);
        c.line((1.0, 1.0), gs.ctm);
        c.close();
        c.paint(Kind::Stroke, &gs);
        let d = c.drawings.last().expect("one path").clone();
        assert_eq!(
            d.items,
            vec![
                Item::Line {
                    p0: (0.0, 200.0),
                    p1: (1.0, 199.0)
                },
                Item::Line {
                    p0: (1.0, 199.0),
                    p1: (0.0, 200.0)
                },
            ],
            "the subpath is closed onto its first point"
        );
        assert_eq!(d.close_path, Some(false), "a closed subpath is not flagged");
        assert_eq!(d.rect, (0.0, 199.0, 1.0, 200.0));
    }

    #[test]
    fn a_closepath_after_a_moveto_never_flags_the_path() {
        let mut c = Collector::new(200.0);
        let gs = Fake::new();
        // `0 0 m / 0 0 l / h`: the subpath ends where it began.
        c.move_to((0.0, 0.0), gs.ctm);
        c.line((0.0, 0.0), gs.ctm);
        c.close();
        c.paint(Kind::Stroke, &gs);
        let d = c.drawings.last().expect("one path").clone();
        assert_eq!(
            d.close_path,
            Some(false),
            "a subpath with a moveto is never closed"
        );
        assert_eq!(
            d.items,
            vec![Item::Line {
                p0: (0.0, 200.0),
                p1: (0.0, 200.0)
            },],
            "no segment is added twice"
        );
    }

    #[test]
    fn a_closepath_without_a_moveto_flags_the_path() {
        let mut c = Collector::new(200.0);
        let gs = Fake::new();
        // `0 0 l / h`: no moveto started the subpath.
        c.line((0.0, 0.0), gs.ctm);
        c.close();
        c.paint(Kind::Stroke, &gs);
        let d = c.drawings.last().expect("one path").clone();
        assert_eq!(
            d.close_path,
            Some(true),
            "the path closes onto its first point"
        );
    }

    #[test]
    fn three_lines_of_a_rectangle_collapse_into_one_rect() {
        let mut c = Collector::new(200.0);
        let gs = Fake::new();
        // `0 0 m / 10 0 l / 10 10 l / 0 10 l / h`.
        c.move_to((0.0, 0.0), gs.ctm);
        c.line((10.0, 0.0), gs.ctm);
        c.line((10.0, 10.0), gs.ctm);
        c.line((0.0, 10.0), gs.ctm);
        c.close();
        c.paint(Kind::Stroke, &gs);
        let d = c.drawings.last().expect("one path").clone();
        assert_eq!(d.items, vec![Item::Rect((0.0, 190.0, 10.0, 200.0))]);
        assert_eq!(
            d.close_path,
            Some(false),
            "a stroked path reports the flag even when `h` collapsed"
        );
    }

    #[test]
    fn a_near_rectangle_stays_four_lines() {
        let mut c = Collector::new(200.0);
        let gs = Fake::new();
        // The third line ends half a point short, so no rectangle is implied.
        c.move_to((0.0, 0.0), gs.ctm);
        c.line((10.0, 0.0), gs.ctm);
        c.line((10.0, 10.0), gs.ctm);
        c.line((0.5, 10.0), gs.ctm);
        c.close();
        c.paint(Kind::Stroke, &gs);
        let d = c.drawings.last().expect("one path").clone();
        assert_eq!(
            d.items
                .iter()
                .filter(|i| matches!(i, Item::Line { .. }))
                .count(),
            4,
            "the sides stay separate"
        );
    }

    #[test]
    fn four_lines_of_a_quad_collapse_only_when_stroked() {
        let build = |c: &mut Collector, gs: &Fake| {
            c.move_to((0.0, 0.0), gs.ctm);
            c.line((10.0, 0.0), gs.ctm);
            c.line((10.0, 10.0), gs.ctm);
            c.line((0.0, 10.0), gs.ctm);
            c.line((0.0, 0.0), gs.ctm);
        };
        let mut c = Collector::new(200.0);
        let gs = Fake::new();
        build(&mut c, &gs);
        c.paint(Kind::Stroke, &gs);
        let d = c.drawings.last().expect("one path").clone();
        assert_eq!(
            d.items,
            vec![Item::Quad([
                (0.0, 200.0),
                (0.0, 190.0),
                (10.0, 200.0),
                (10.0, 190.0),
            ])],
            "a stroked path collapses into a quad"
        );

        let mut c = Collector::new(200.0);
        build(&mut c, &gs);
        c.paint(Kind::Fill, &gs);
        let d = c.drawings.last().expect("one path").clone();
        assert_eq!(d.items.len(), 4, "a fill-only path keeps its lines");
    }

    #[test]
    fn a_line_runs_from_the_current_point_set_by_moveto() {
        let mut c = Collector::new(100.0);
        let gs = Fake::new();
        c.move_to((1.0, 2.0), gs.ctm);
        c.line((3.0, 4.0), gs.ctm);
        c.paint(Kind::Stroke, &gs);
        let d = c.drawings.last().expect("one path").clone();
        assert_eq!(
            d.items,
            vec![Item::Line {
                p0: (1.0, 98.0),
                p1: (3.0, 96.0),
            }],
            "the segment starts where the path moved to"
        );
    }

    #[test]
    fn a_fill_then_a_stroke_of_the_same_path_is_one_drawing() {
        let mut c = Collector::new(100.0);
        let gs = Fake::new();
        c.rect(0.0, 0.0, 10.0, 10.0, gs.ctm);
        c.paint(Kind::Fill, &gs);
        let fill = c.drawings.last().expect("the fill").clone();
        // MuPDF clears the path after a paint, so the stroke re-buffers it.
        c.rect(0.0, 0.0, 10.0, 10.0, gs.ctm);
        c.paint(Kind::Stroke, &gs);
        let both = c.drawings.last().expect("the stroke").clone();
        assert_eq!(fill.kind, Kind::Fill);
        assert_eq!(both.kind, Kind::Both, "the two paints merge");
        assert_eq!(both.fill, Some([1.0, 0.0, 0.0]));
        assert_eq!(both.color, Some([0.0, 1.0, 0.0]));
        assert_eq!(both.width, 1.47, "the stroke brings the line width");
    }

    #[test]
    fn a_stroke_of_a_different_path_is_not_merged() {
        let mut c = Collector::new(100.0);
        let gs = Fake::new();
        c.rect(0.0, 0.0, 10.0, 10.0, gs.ctm);
        c.paint(Kind::Fill, &gs);
        c.rect(20.0, 20.0, 5.0, 5.0, gs.ctm);
        c.paint(Kind::Stroke, &gs);
        let stroke = c.drawings.last().expect("the stroke").clone();
        assert_eq!(stroke.kind, Kind::Stroke, "another path is not merged");
        assert_eq!(stroke.rect, (20.0, 75.0, 25.0, 80.0));
    }

    #[test]
    fn a_new_segment_between_two_paints_starts_a_new_drawing() {
        let mut c = Collector::new(100.0);
        let gs = Fake::new();
        c.rect(0.0, 0.0, 10.0, 10.0, gs.ctm);
        c.paint(Kind::Fill, &gs);
        c.rect(20.0, 20.0, 5.0, 5.0, gs.ctm);
        c.paint(Kind::Stroke, &gs);
        let stroke = c.drawings.last().expect("the stroke").clone();
        assert_eq!(stroke.kind, Kind::Stroke, "a new path is not merged");
        assert_eq!(stroke.rect, (20.0, 75.0, 25.0, 80.0));
    }

    /// One filled path covering `rect`.
    fn art(rect: Rect) -> Drawing {
        Drawing {
            rect,
            items: vec![Item::Rect(rect)],
            kind: Kind::Fill,
            fill: Some([0.0, 0.0, 0.0]),
            color: None,
            width: 0.0,
            close_path: None,
            fill_opacity: 1.0,
            stroke_opacity: 1.0,
        }
    }

    #[test]
    fn cluster_drawings_joins_neighbours_and_drops_thin_boxes() {
        let drawings = vec![
            art((0.0, 0.0, 10.0, 10.0)),
            art((9.0, 0.0, 20.0, 10.0)),
            art((100.0, 100.0, 110.0, 110.0)),
        ];
        let out = cluster_drawings(&drawings, (0.0, 0.0, 500.0, 500.0), 3.0, 3.0, true);
        assert_eq!(
            out,
            vec![(0.0, 0.0, 20.0, 10.0), (100.0, 100.0, 110.0, 110.0)],
            "the two touching rects merge into one box"
        );
    }

    #[test]
    fn cluster_drawings_keeps_thin_boxes_without_the_final_filter() {
        let drawings = vec![art((0.0, 0.0, 100.0, 1.0))];
        let out = cluster_drawings(&drawings, (0.0, 0.0, 500.0, 500.0), 3.0, 3.0, false);
        assert_eq!(out, vec![(0.0, 0.0, 100.0, 1.0)]);
        let out = cluster_drawings(&drawings, (0.0, 0.0, 500.0, 500.0), 3.0, 3.0, true);
        assert!(out.is_empty(), "a 1pt high box is not line art");
    }

    #[test]
    fn cluster_drawings_excludes_paths_outside_the_area() {
        let drawings = vec![art((0.0, 0.0, 10.0, 10.0)), art((0.0, 0.0, 600.0, 600.0))];
        let out = cluster_drawings(&drawings, (0.0, 0.0, 500.0, 500.0), 3.0, 3.0, true);
        assert_eq!(out, vec![(0.0, 0.0, 10.0, 10.0)]);
    }

    #[test]
    fn is_significant_needs_paths_of_differing_size() {
        let box_ = (0.0, 0.0, 100.0, 100.0);
        // Every path is as wide as the box, so the widths set holds one value.
        let rules = vec![art((0.0, 10.0, 100.0, 20.0)), art((0.0, 30.0, 100.0, 40.0))];
        assert!(!is_significant(box_, &rules), "every path is 100 wide");
        let mixed = vec![art((10.0, 10.0, 90.0, 20.0)), art((10.0, 30.0, 30.0, 90.0))];
        assert!(is_significant(box_, &mixed), "the sizes differ");
    }

    #[test]
    fn is_significant_ignores_a_path_equal_to_the_box() {
        let box_ = (0.0, 0.0, 100.0, 100.0);
        // The box itself is not a path of its own cluster, so nothing is left.
        assert!(!is_significant(box_, &[art(box_)]));
    }
}
