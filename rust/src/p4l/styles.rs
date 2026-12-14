//! The strikeout and underline post-pass of MuPDF's stext device.
//!
//! MuPDF does not know which text is underlined while it runs: the underline
//! is a stroked rectangle drawn underneath the glyphs. Once the page is
//! complete, `check_rects_for_strikeout` walks every stroked rectangle and
//! marks the characters it crosses. This module ports that walk.
//!
//! Port of `check_for_strikeout`, `check_strikeout`, `expanded_rect_from_quad`
//! and `line_crosses_rect` in `mupdf/source/fitz/stext-device.c`.

use super::drawings::{Drawing, Item, Kind};
use super::font::{FZ_STEXT_HIGHLIGHT, FZ_STEXT_STRIKEOUT, FZ_STEXT_UNDERLINE};
use super::rect::Rect;
use super::text::{Block, Char, Line};

/// One stroked rectangle, as `rect_details` records it.
#[derive(Debug, Clone, PartialEq)]
pub struct RectDetails {
    /// The rectangle itself, which the dedup compares.
    pub rect: Rect,
    /// Where the stroke starts.
    pub from: (f64, f64),
    /// Where it ends.
    pub to: (f64, f64),
    /// Its thickness, the short side of the rectangle.
    pub thickness: f64,
    /// The stroke colour, as `pathdict["color"]` packed into ARGB.
    pub argb: u32,
}

/// `check_for_strikeout`: the stroked rectangles of a page.
///
/// Every painted rectangle counts, filled or stroked: an underline is usually a
/// thin fill. A rectangle already covered by one of the same colour is a cell
/// background rather than a text decoration, and is dropped.
pub fn collect_rects(drawings: &[Drawing]) -> Vec<RectDetails> {
    let mut out = Vec::new();
    for d in drawings {
        let Some(rect) = rectangle(d) else {
            continue;
        };
        let argb = pack(paint(d));
        // `check_for_strikeout`'s dedup: an earlier rect of the same colour
        // that already covers this one wins.
        if out.iter().any(|r: &RectDetails| r.argb == argb && covers(r.rect, rect)) {
            continue;
        }
        let w = rect.2 - rect.0;
        let h = rect.3 - rect.1;
        let (from, to, thickness) = if w >= h {
            (
                (rect.0, (rect.1 + rect.3) / 2.0),
                (rect.2, (rect.1 + rect.3) / 2.0),
                h,
            )
        } else {
            (
                ((rect.0 + rect.2) / 2.0, rect.1),
                ((rect.0 + rect.2) / 2.0, rect.3),
                w,
            )
        };
        out.push(RectDetails {
            rect,
            from,
            to,
            thickness,
            argb,
        });
    }
    out
}

/// The rectangle of any path made of a single `re` item.
fn rectangle(d: &Drawing) -> Option<Rect> {
    let [Item::Rect(r)] = d.items.as_slice() else {
        return None;
    };
    Some(*r)
}

/// The colour a path is painted with: its fill when it fills, else its stroke.
fn paint(d: &Drawing) -> [f64; 3] {
    match d.kind {
        Kind::Fill | Kind::Both => d.fill.unwrap_or([0.0, 0.0, 0.0]),
        Kind::Stroke => d.color.unwrap_or([0.0, 0.0, 0.0]),
    }
}

/// `fz_contains_rect`: does `outer` cover `inner`?
fn covers(outer: Rect, inner: Rect) -> bool {
    outer.0 <= inner.0 && outer.2 >= inner.2 && outer.1 <= inner.1 && outer.3 >= inner.3
}

/// `expanded_rect_from_quad`: the character's box, extended downwards so an
/// underline passing under the glyph crosses it.
fn expanded_rect(ch: &Char, dir: (f64, f64), size: f64) -> Rect {
    let (x0, y0, x1, y1) = ch.bbox;
    let quad = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)];
    let origin = ch.origin;

    let ascent = (calculate_ascent(quad[0], origin, dir)
        + calculate_ascent(quad[1], origin, dir))
        / 2.0;
    let left = (quad[2].0 - quad[0].0, quad[2].1 - quad[0].1);
    let right = (quad[3].0 - quad[1].0, quad[3].1 - quad[1].1);
    let mut height = (left.0.hypot(left.1) + right.0.hypot(right.1)) / 2.0;
    let mut neg = 0;
    let extra_rise = if ascent < 0.75 * size {
        0.75 * size - ascent
    } else {
        0.0
    };

    if height < 0.0 {
        neg = 1;
        height = -height;
    }
    if height < ascent + size * 0.25 {
        height = ascent + size * 0.25;
    }
    height -= ascent;
    if neg != 0 {
        height = -height;
    }

    let ll = (
        quad[2].0 + -height * dir.1,
        quad[2].1 + height * dir.0,
    );
    let lr = (
        quad[3].0 + -height * dir.1,
        quad[3].1 + height * dir.0,
    );
    let ul = (
        quad[0].0 - -extra_rise * dir.1,
        quad[0].1 - extra_rise * dir.0,
    );
    let ur = (
        quad[1].0 - -extra_rise * dir.1,
        quad[1].1 - extra_rise * dir.0,
    );
    // `fz_rect_from_quad` takes the bounding box of the four corners.
    let x0 = ul.0.min(ll.0).min(lr.0).min(ur.0);
    let x1 = ul.0.max(ll.0).max(lr.0).max(ur.0);
    let y0 = ul.1.min(ll.1).min(lr.1).min(ur.1);
    let y1 = ul.1.max(ll.1).max(lr.1).max(ur.1);
    (x0, y0, x1, y1)
}

/// `calculate_ascent`: the distance from a corner to the line through the
/// origin along `dir`.
fn calculate_ascent(p: (f64, f64), origin: (f64, f64), dir: (f64, f64)) -> f64 {
    ((origin.0 - p.0) * dir.1 - (origin.1 - p.1) * dir.0).abs()
}

/// `line_crosses_rect`: does the segment `a`..`b` enter `r`?
fn line_crosses_rect(a: (f64, f64), b: (f64, f64), r: Rect) -> bool {
    if a.0 < r.0 && b.0 < r.0 {
        return false;
    }
    if a.0 > r.2 && b.0 > r.2 {
        return false;
    }
    if a.1 < r.1 && b.1 < r.1 {
        return false;
    }
    if a.1 > r.3 && b.1 > r.3 {
        return false;
    }
    let mut p = a;
    if p.0 < r.0 {
        p = advance_to_x(&p, b, r.0);
    } else if p.0 > r.2 {
        p = advance_to_x(&p, b, r.2);
    }
    if p.1 < r.1 {
        p = advance_to_y(&p, b, r.1);
    } else if p.1 > r.3 {
        p = advance_to_y(&p, b, r.3);
    }
    p.0 >= r.0 && p.0 <= r.2 && p.1 >= r.1 && p.1 <= r.3
}

fn advance_to_x(p: &(f64, f64), b: (f64, f64), x: f64) -> (f64, f64) {
    (x, p.1 + (b.1 - p.1) * (x - p.0) / (b.0 - p.0))
}

fn advance_to_y(p: &(f64, f64), b: (f64, f64), y: f64) -> (f64, f64) {
    (p.0 + (b.0 - p.0) * (y - p.1) / (b.1 - p.1), y)
}

/// `check_rects_for_strikeout`: mark every character a stroked rectangle
/// crosses, in place over `blocks`.
pub fn check_rects_for_strikeout(blocks: &mut [Block], rects: &[RectDetails]) {
    for rd in rects {
        let dir = normalize((rd.to.0 - rd.from.0, rd.to.1 - rd.from.1));
        for block in blocks.iter_mut() {
            for line in block.lines.iter_mut() {
                check_line(line, rd, dir);
            }
        }
    }
}

fn normalize(v: (f64, f64)) -> (f64, f64) {
    let len = (v.0 * v.0 + v.1 * v.1).sqrt();
    if len == 0.0 {
        return v;
    }
    (v.0 / len, v.1 / len)
}

/// `check_strikeout` over one line: the rectangle must run along it.
fn check_line(line: &mut Line, rd: &RectDetails, dir: (f64, f64)) {
    let debug = std::env::var_os("PDF_TO_MD_RAG_STYLES").is_some();
    let same = feq(line.dir.0, dir.0) && feq(line.dir.1, dir.1)
        || feq(line.dir.0, -dir.0) && feq(line.dir.1, -dir.1);
    if debug {
        eprintln!(
            "    line dir={:?} same={} n={}",
            line.dir, same, line.chars.len()
        );
    }
    if !same {
        return;
    }
    for ch in line.chars.iter_mut() {
        let ch_box = expanded_rect(ch, line.dir, ch.size as f64);
        if std::env::var_os("PDF_TO_MD_RAG_STYLES").is_some() {
            eprintln!(
                "      {:?} box={:?} from={:?} to={:?} crosses={}",
                ch.c, ch_box, rd.from, rd.to,
                line_crosses_rect(rd.from, rd.to, ch_box)
            );
        }
        if !line_crosses_rect(rd.from, rd.to, ch_box) {
            continue;
        }
        if (ch.size as f64) < rd.thickness * 4.0 {
            // A thin stroke over the glyph is a highlight, not a line.
            if rd.thickness <= (ch.size as f64) * 1.5 {
                ch.char_flags |= FZ_STEXT_HIGHLIGHT;
            }
            continue;
        }
        // The baseline moves from the origin along the line's direction.
        let up = (line.dir.1, -line.dir.0);
        let dx = rd.from.0 - ch.origin.0;
        let dy = rd.from.1 - ch.origin.1;
        let dot = dx * up.0 + dy * up.1;
        if dot > 0.0 && dot <= 0.8 * ascender_of(ch) * ch.size as f64 {
            ch.char_flags |= FZ_STEXT_STRIKEOUT;
        } else {
            ch.char_flags |= FZ_STEXT_UNDERLINE;
        }
    }
}

/// Pack an RGB triple the way `pathdict["color"]` reaches the device.
pub fn pack(rgb: [f64; 3]) -> u32 {
    let r = (rgb[0] * 255.0).round() as u32;
    let g = (rgb[1] * 255.0).round() as u32;
    let b = (rgb[2] * 255.0).round() as u32;
    (255 << 24) | (r << 16) | (g << 8) | b
}

/// MuPDF's `feq`: coordinates are `float`, so compare within an epsilon.
fn feq(a: f64, b: f64) -> bool {
    (a - b).abs() < 0.00001
}

/// The font's ascender, as `ch->font->ascender` reports it.
fn ascender_of(ch: &Char) -> f64 {
    ch.ascender as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stroked_rectangle_becomes_a_horizontal_stroke() {
        let d = Drawing {
            rect: (0.0, 10.0, 100.0, 12.0),
            items: vec![Item::Rect((0.0, 10.0, 100.0, 12.0))],
            kind: Kind::Stroke,
            fill: None,
            color: Some([0.0, 0.0, 0.0]),
            width: 2.0,
            close_path: None,
            fill_opacity: 1.0,
            stroke_opacity: 1.0,
        };
        let rects = collect_rects(&[d]);
        assert_eq!(rects.len(), 1);
        assert_eq!(rects[0].from, (0.0, 11.0));
        assert_eq!(rects[0].to, (100.0, 11.0));
        assert_eq!(rects[0].thickness, 2.0);
    }

    #[test]
    fn a_filled_rectangle_counts_and_a_covered_one_is_dropped() {
        // An underline is usually a thin fill, so fills count too.
        let fill = |colour: [f64; 3]| Drawing {
            rect: (0.0, 10.0, 100.0, 12.0),
            items: vec![Item::Rect((0.0, 10.0, 100.0, 12.0))],
            kind: Kind::Fill,
            fill: Some(colour),
            color: None,
            width: 0.0,
            close_path: Some(true),
            fill_opacity: 1.0,
            stroke_opacity: 1.0,
        };
        let rects = collect_rects(&[fill([0.0, 0.0, 0.0])]);
        assert_eq!(rects.len(), 1);
        assert_eq!(rects[0].argb, 0xFF000000);

        // A second rect of the same colour inside the first is a cell
        // background, not a decoration.
        let rects = collect_rects(&[
            fill([0.0, 0.0, 0.0]),
            Drawing {
                rect: (10.0, 10.5, 90.0, 11.5),
                items: vec![Item::Rect((10.0, 10.5, 90.0, 11.5))],
                kind: Kind::Fill,
                fill: Some([0.0, 0.0, 0.0]),
                color: None,
                width: 0.0,
                close_path: Some(true),
                fill_opacity: 1.0,
                stroke_opacity: 1.0,
            },
        ]);
        assert_eq!(rects.len(), 1);
    }

    #[test]
    fn a_segment_crosses_a_box_it_passes_through() {
        assert!(line_crosses_rect(
            (0.0, 5.0),
            (10.0, 5.0),
            (2.0, 0.0, 8.0, 10.0)
        ));
        assert!(!line_crosses_rect((0.0, 20.0), (10.0, 20.0), (2.0, 0.0, 8.0, 10.0)));
    }
}