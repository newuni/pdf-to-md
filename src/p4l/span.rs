//! MuPDF's structured text, regrouped the way pymupdf reports it.
//!
//! `JM_make_spanlist` in pymupdf's `extra.i` walks a MuPDF line and emits one
//! span per run of characters sharing size, flags, char_flags, colour and font.
//! The spans keep their MuPDF line and block membership, which is what
//! `get_raw_lines` later relies on to detect MuPDF's own line breaks.

use crate::p4l::rect::Rect;
use crate::p4l::text::{Block as MuBlock, Char, Line as MuLine, Stext, FZ_STEXT_SYNTHETIC};

/// One character of a span, as pymupdf's dict reports it.
#[derive(Debug, Clone, PartialEq)]
pub struct SpanChar {
    pub c: char,
    /// The character quad, with the vertical-mode adjustment applied.
    pub bbox: Rect,
    pub origin: (f64, f64),
}

/// One span, as pymupdf's `get_text("dict")` reports it.
#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub text: String,
    pub chars: Vec<SpanChar>,
    pub bbox: Rect,
    pub origin: (f64, f64),
    pub size: f32,
    /// pymupdf's span `flags` bits, including the per-character superscript bit.
    pub flags: u32,
    /// MuPDF's `fz_stext_char` flags, minus the synthetic bit.
    pub char_flags: u32,
    pub font: String,
    pub color: u32,
    pub alpha: u32,
    pub ascender: f32,
    pub descender: f32,
    /// The MuPDF line this span belongs to.
    pub line: usize,
    /// The MuPDF block this span belongs to.
    pub block: usize,
    /// The line direction, as `get_raw_lines` stores it.
    pub dir: (f64, f64),
}

/// One pymupdf line: a bbox, a direction and its spans.
#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    pub bbox: Rect,
    pub dir: (f64, f64),
    pub wmode: i32,
    pub spans: Vec<Span>,
}

/// One pymupdf block.
#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    pub bbox: Rect,
    pub lines: Vec<Line>,
}

/// Regroup MuPDF's characters into pymupdf blocks, lines and spans.
pub fn build(stext: &Stext) -> Vec<Block> {
    stext
        .blocks
        .iter()
        .enumerate()
        .map(|(bno, block)| build_block(block, bno))
        .collect()
}

fn build_block(block: &MuBlock, bno: usize) -> Block {
    let lines: Vec<Line> = block
        .lines
        .iter()
        .enumerate()
        .map(|(lno, line)| build_line(line, bno, lno))
        .collect();
    let bbox = join_lines(&lines);
    Block { bbox, lines }
}

fn join_lines(lines: &[Line]) -> Rect {
    let mut acc = lines[0].bbox;
    for line in lines.iter().skip(1) {
        acc = union(acc, line.bbox);
    }
    acc
}

fn build_line(line: &MuLine, block: usize, line_no: usize) -> Line {
    let spans = build_spans(line, block, line_no);
    let bbox = spans.iter().map(|s| s.bbox).fold(spans[0].bbox, union);
    Line {
        bbox,
        dir: line.dir,
        wmode: line.wmode,
        spans,
    }
}

fn build_spans(line: &MuLine, block: usize, line_no: usize) -> Vec<Span> {
    let mut out: Vec<Span> = Vec::new();
    let mut acc = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    let mut span_acc = acc;
    let mut prev: Option<Key> = None;
    for ch in &line.chars {
        let bbox = char_bbox(line, ch);
        acc = union(acc, bbox);
        let key = Key {
            size: ch.size,
            flags: ch.flags,
            char_flags: ch.char_flags & !FZ_STEXT_SYNTHETIC,
            color: ch.color,
            font: ch.font.clone(),
        };
        let same = prev.as_ref().is_some_and(|p| *p == key);
        if !same {
            span_acc = bbox;
            out.push(Span {
                text: ch.c.to_string(),
                chars: vec![SpanChar {
                    c: ch.c,
                    bbox,
                    origin: ch.origin,
                }],
                bbox: span_acc,
                origin: ch.origin,
                size: ch.size,
                flags: ch.flags,
                char_flags: ch.char_flags & !FZ_STEXT_SYNTHETIC,
                font: ch.font.clone(),
                color: ch.color,
                alpha: (ch.color >> 24) & 0xff,
                ascender: ch.ascender,
                descender: ch.descender,
                line: line_no,
                block,
                dir: line.dir,
            });
        } else {
            span_acc = union(span_acc, bbox);
            // La rama `if` de arriba acaba de hacer `push`: `out` no puede estar vacía.
            let last = out
                .last_mut()
                .expect("la rama contraria acaba de hacer push");
            last.text.push(ch.c);
            last.chars.push(SpanChar {
                c: ch.c,
                bbox,
                origin: ch.origin,
            });
            last.bbox = span_acc;
        }
        prev = Some(key);
    }
    out
}

/// The fields `JM_make_spanlist` compares when deciding on a new span.
#[derive(PartialEq)]
struct Key {
    size: f32,
    flags: u32,
    char_flags: u32,
    color: u32,
    font: String,
}

fn union(a: Rect, b: Rect) -> Rect {
    (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3))
}

/// `JM_char_bbox`: the character quad, with the vertical-mode adjustment.
fn char_bbox(line: &MuLine, ch: &Char) -> Rect {
    let (x0, y0, x1, y1) = ch.bbox;
    if line.wmode == 0 {
        return (x0, y0, x1, y1);
    }
    if y1 < y0 + ch.size as f64 {
        return (x0, y1 - ch.size as f64, x1, y1);
    }
    (x0, y0, x1, y1)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::p4l::text::Char;

    fn ch(c: char, font: &str, x: f64) -> Char {
        Char {
            c,
            origin: (x, 20.0),
            bbox: (x, 10.0, x + 5.0, 20.0),
            size: 10.0,
            font: font.to_string(),
            flags: 4,
            char_flags: 16,
            color: 0xFF000000,
            ascender: 1.0,
            descender: -0.2,
        }
    }

    fn stext(chars: Vec<Char>) -> Stext {
        let mut stext = Stext::new();
        for ch in chars {
            let c = ch.c;
            let (x, _) = ch.origin;
            let font = ch.font.clone();
            let (flags, char_flags, color) = (ch.flags, ch.char_flags, ch.color);
            let (ascender, descender) = (ch.ascender, ch.descender);
            stext.add_char(
                c,
                false,
                [1.0, 0.0, 0.0, 1.0, x, 20.0],
                5.0,
                10.0,
                &font,
                flags,
                char_flags,
                color,
                ascender,
                descender,
                0,
                0,
                false,
            );
        }
        stext
    }

    #[test]
    fn every_span_keeps_its_first_character() {
        // A style change starts a new span; its first character belongs to it.
        let blocks = build(&stext(vec![
            ch('h', "A", 0.0),
            ch('i', "A", 5.0),
            ch('!', "B", 10.0),
        ]));
        let spans = &blocks[0].lines[0].spans;
        let text: String = spans.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(text, "hi!");
        assert_eq!(spans.iter().map(|s| s.chars.len()).sum::<usize>(), 3);
    }
}
