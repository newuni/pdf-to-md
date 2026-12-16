//! Port of `get_bg_color`, the rag path's four-corner background probe.
//!
//! pymupdf rasterises a 10x10 clip in each corner of the page and, when all
//! four come out unicolor and equal, treats that colour as the background. A
//! fill of that colour is then no longer a decoration but the page itself.
//!
//! The port never rasterises: it walks the painted paths in order and reads the
//! colour off whatever covers each sampled point. A clip counts as unicolor
//! when its five samples agree.

use super::drawings::{Drawing, Kind};
use super::rect::Rect;
use super::text::Char;

/// The side of the corner clips pymupdf rasterises.
const CLIP: f64 = 10.0;

/// The background colour of a page, or `None` when the corners disagree.
pub fn bg_color(rect: Rect, drawings: &[Drawing], chars: &[Char]) -> Option<[f64; 3]> {
    let (x0, y0, x1, y1) = rect;
    let corners = [
        (x0, y0),
        (x1 - CLIP, y0),
        (x0, y1 - CLIP),
        (x1 - CLIP, y1 - CLIP),
    ];
    let mut first: Option<[f64; 3]> = None;
    for (cx, cy) in corners {
        let clip = (cx, cy, cx + CLIP, cy + CLIP);
        let colour = unicolor(clip, drawings, chars)?;
        match first {
            None => first = Some(colour),
            Some(f)
                if (f[0] - colour[0]).abs() < 1e-3
                    && (f[1] - colour[1]).abs() < 1e-3
                    && (f[2] - colour[2]).abs() < 1e-3 => {}
            _ => return None,
        }
    }
    first
}

/// The colour of a clip when its samples all agree, else `None`.
fn unicolor(clip: Rect, drawings: &[Drawing], chars: &[Char]) -> Option<[f64; 3]> {
    let (x0, y0, x1, y1) = clip;
    let samples = [
        (x0, y0),
        (x1, y0),
        (x0, y1),
        (x1, y1),
        ((x0 + x1) / 2.0, (y0 + y1) / 2.0),
    ];
    let first = colour_at(samples[0], drawings, chars)?;
    for p in samples {
        let c = colour_at(p, drawings, chars)?;
        if (first[0] - c[0]).abs() > 1e-3
            || (first[1] - c[1]).abs() > 1e-3
            || (first[2] - c[2]).abs() > 1e-3
        {
            return None;
        }
    }
    Some(first)
}

/// The colour painted at one point: the last fill covering it, else white.
fn colour_at(p: (f64, f64), drawings: &[Drawing], chars: &[Char]) -> Option<[f64; 3]> {
    let mut colour = [1.0, 1.0, 1.0];
    for d in drawings {
        let r = d.rect;
        if r.0 <= p.0 && p.0 <= r.2 && r.1 <= p.1 && p.1 <= r.3 {
            match d.kind {
                Kind::Fill | Kind::Both => {
                    if let Some(fill) = d.fill {
                        colour = fill;
                    }
                }
                Kind::Stroke => {
                    if let Some(color) = d.color {
                        colour = color;
                    }
                }
            }
        }
    }
    // Text sits on top of the paths.
    for c in chars {
        let b = c.bbox;
        if b.0 <= p.0 && p.0 <= b.2 && b.1 <= p.1 && p.1 <= b.3 {
            colour = unpack(c.color);
        }
    }
    Some(colour)
}

/// The RGB half of a packed colour.
fn unpack(color: u32) -> [f64; 3] {
    [
        ((color >> 16) & 0xff) as f64 / 255.0,
        ((color >> 8) & 0xff) as f64 / 255.0,
        (color & 0xff) as f64 / 255.0,
    ]
}
