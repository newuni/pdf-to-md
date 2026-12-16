//! The span-to-line regrouping of `pymupdf4llm/helpers/get_text_lines.py`.
//!
//! MuPDF already breaks lines, but it also splits a visual line into several
//! lines whenever the gap between spans exceeds a threshold. `get_raw_lines`
//! undoes that split: it collects every surviving span, sorts them by their
//! bottom edge and merges those whose vertical coordinates are close, then
//! sorts the spans of each merged line left to right and joins the fragments
//! of broken words.

use crate::p4l::rect::{almost_in, are_disjoint, is_empty, Rect};
use crate::p4l::span::{Block, Span};
use crate::p4l::utils::is_white;

/// MuPDF starts the name of a Type3 font with this string.
const TYPE3_FONT_NAME: &str = "Type3";

/// One re-synthesized line: its bounding box and its spans, left to right.
#[derive(Debug, Clone, PartialEq)]
pub struct RawLine {
    pub rect: Rect,
    pub spans: Vec<Span>,
}

/// `get_raw_lines`: the sorted lines of a page inside `clip`.
pub fn get_raw_lines(
    blocks: &[Block],
    clip: Rect,
    tolerance: f64,
    ignore_invisible: bool,
) -> Vec<RawLine> {
    let mut spans: Vec<Span> = Vec::new();
    for (bno, block) in blocks.iter().enumerate() {
        if is_empty(block.bbox) {
            continue;
        }
        if are_disjoint(block.bbox, clip) {
            continue;
        }
        for (lno, line) in block.lines.iter().enumerate() {
            if are_disjoint(line.bbox, clip) {
                continue;
            }
            // Only accept horizontal text.
            if (1.0 - line.dir.0).abs() > 1e-3 {
                continue;
            }
            for s in &line.spans {
                if is_white(&s.text) {
                    continue;
                }
                // Type3 font text is never invisible.
                let invisible =
                    s.alpha == 0 && ignore_invisible && !s.font.starts_with(TYPE3_FONT_NAME);
                if invisible {
                    continue;
                }
                // The line's y coordinates wrap those of every span.
                let mut bbox = s.bbox;
                bbox.1 = line.bbox.1;
                bbox.3 = line.bbox.3;
                if !almost_in(bbox, clip, 0.51) {
                    continue;
                }
                let mut s = s.clone();
                s.line = lno;
                s.block = bno;
                s.dir = line.dir;
                spans.push(s);
            }
        }
    }
    if spans.is_empty() {
        return Vec::new();
    }

    // Sort by bottom coordinate, keeping the page order within a tie.
    spans.sort_by(|a, b| {
        (-a.dir.0, a.bbox.3)
            .partial_cmp(&(-b.dir.0, b.bbox.3))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut out: Vec<RawLine> = Vec::new();
    let mut line: Vec<Span> = vec![spans[0].clone()];
    let mut lrect = spans[0].bbox;

    for s in spans.iter().skip(1) {
        // `line` arranca con un span, así que nunca está vacío.
        let prev = line.last().expect("la línea arranca con un span").bbox;
        let close =
            (s.bbox.3 - prev.3).abs() <= tolerance || (s.bbox.1 - prev.1).abs() <= tolerance;
        if close {
            lrect = join_rect(lrect, s.bbox);
            line.push(s.clone());
            continue;
        }
        out.push(RawLine {
            rect: lrect,
            spans: sanitize_spans(&line),
        });
        line = vec![s.clone()];
        lrect = s.bbox;
    }
    out.push(RawLine {
        rect: lrect,
        spans: sanitize_spans(&line),
    });
    out
}

/// `sanitize_spans`: sort left to right and join the fragments of broken words.
fn sanitize_spans(line: &[Span]) -> Vec<Span> {
    let mut sorted: Vec<Span> = line.to_vec();
    sorted.sort_by(|a, b| {
        a.bbox
            .0
            .partial_cmp(&b.bbox.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut out = sorted;
    let mut i = out.len();
    while i > 1 {
        i -= 1;
        let (s0, s1) = (out[i - 1].clone(), out[i].clone());
        // Spans join when no more than 10% of the font size separates them and
        // their style attributes match, ignoring the underline difference.
        let delta = s1.size as f64 * 0.1;
        let apart = s0.bbox.2 + delta < s1.bbox.0;
        let style = (s0.flags, s0.char_flags & !2) != (s1.flags, s1.char_flags & !2);
        if apart || style {
            continue;
        }
        let mut joined = s0;
        let bbox = join_rect(joined.bbox, s1.bbox);
        if joined.text != s1.text || joined.bbox != s1.bbox {
            joined.text.push_str(&s1.text);
        }
        joined.bbox = bbox;
        out[i - 1] = joined;
        // The joined-in span disappears from the line.
        out.remove(i);
    }
    out
}

/// `Rect.__ior__`: the union of two boxes.
pub fn join_rect(a: Rect, b: Rect) -> Rect {
    (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p4l::span::{Line, Span, SpanChar};

    fn span(text: &str, x0: f64, x1: f64, y0: f64, y1: f64, size: f32) -> Span {
        Span {
            chars: text
                .chars()
                .map(|c| SpanChar {
                    c,
                    bbox: (x0, y0, x1, y1),
                    origin: (x0, y1),
                })
                .collect(),
            text: text.to_string(),
            bbox: (x0, y0, x1, y1),
            origin: (x0, y1),
            size,
            flags: 4,
            char_flags: 16,
            font: "Font".to_string(),
            color: 0,
            alpha: 255,
            ascender: 1.0,
            descender: -0.2,
            line: 0,
            block: 0,
            dir: (1.0, 0.0),
        }
    }

    fn block(spans: Vec<Span>) -> Block {
        Block {
            bbox: (0.0, 0.0, 1000.0, 1000.0),
            lines: vec![Line {
                bbox: (0.0, 0.0, 1000.0, 1000.0),
                dir: (1.0, 0.0),
                wmode: 0,
                spans,
            }],
        }
    }

    #[test]
    fn spans_on_close_baselines_join_into_one_line() {
        let blocks = vec![block(vec![
            span("world", 50.0, 90.0, 10.0, 20.0, 10.0),
            span("hello", 0.0, 40.0, 10.0, 20.0, 10.0),
        ])];
        let lines = get_raw_lines(&blocks, (0.0, 0.0, 1000.0, 1000.0), 3.0, true);
        assert_eq!(lines.len(), 1);
        assert_eq!(
            lines[0]
                .spans
                .iter()
                .map(|s| s.text.as_str())
                .collect::<Vec<_>>(),
            ["hello", "world"]
        );
    }

    #[test]
    fn a_far_apart_baseline_starts_a_new_line() {
        let blocks = vec![block(vec![
            span("here", 0.0, 40.0, 10.0, 20.0, 10.0),
            span("there", 0.0, 40.0, 200.0, 210.0, 10.0),
        ])];
        let lines = get_raw_lines(&blocks, (0.0, 0.0, 1000.0, 1000.0), 3.0, true);
        assert_eq!(lines.len(), 2);
    }

    #[test]
    fn broken_words_join_when_the_gap_is_under_a_tenth_of_the_size() {
        let blocks = vec![block(vec![
            span("con", 0.0, 30.0, 10.0, 20.0, 10.0),
            span("secutive", 30.5, 90.0, 10.0, 20.0, 10.0),
        ])];
        let lines = get_raw_lines(&blocks, (0.0, 0.0, 1000.0, 1000.0), 3.0, true);
        assert_eq!(lines[0].spans.len(), 1);
        assert_eq!(lines[0].spans[0].text, "consecutive");
    }

    #[test]
    fn white_text_is_dropped() {
        let blocks = vec![block(vec![span("  ", 0.0, 10.0, 10.0, 20.0, 10.0)])];
        let lines = get_raw_lines(&blocks, (0.0, 0.0, 1000.0, 1000.0), 3.0, true);
        assert!(lines.is_empty());
    }
}
