//! The character records and word segmentation the table stage reads.
//!
//! `make_chars` turns the page's raw text into one record per character, the
//! shape `pymupdf/table.py` expects from a pdfminer page. `WordExtractor`
//! regroups those characters into words, which is what the header rules and
//! `Table.extract` read.

use super::edges::cluster_objects;
use super::span::Block;
use super::table::CharInfo;

/// `DEFAULT_X_TOLERANCE` and `DEFAULT_Y_TOLERANCE`.
pub const X_TOLERANCE: f64 = 3.0;
pub const Y_TOLERANCE: f64 = 3.0;

/// `LIGATURES`: the ligatures pymupdf expands into their components.
fn expansion(text: &str) -> &str {
    match text {
        "ﬀ" => "ff",
        "ﬃ" => "ffi",
        "ﬄ" => "ffl",
        "ﬁ" => "fi",
        "ﬂ" => "fl",
        "ﬆ" => "st",
        "ﬅ" => "st",
        _ => text,
    }
}

/// `_line_top`: the top of the text line a character belongs to.
fn line_top(c: &CharInfo) -> f64 {
    c.line_top.unwrap_or(c.doctop)
}

/// `_line_x0`: the left edge of a line of rotated text.
fn line_x0(c: &CharInfo) -> f64 {
    c.line_x0.unwrap_or(c.x0)
}

/// `objects_to_bbox` over characters.
fn chars_to_bbox(chars: &[CharInfo]) -> super::rect::Rect {
    let x0 = chars.iter().map(|c| c.x0).fold(f64::INFINITY, f64::min);
    let top = chars.iter().map(|c| c.top).fold(f64::INFINITY, f64::min);
    let x1 = chars.iter().map(|c| c.x1).fold(f64::NEG_INFINITY, f64::max);
    let bottom = chars
        .iter()
        .map(|c| c.bottom)
        .fold(f64::NEG_INFINITY, f64::max);
    (x0, top, x1, bottom)
}

/// One word, as `WordExtractor.merge_chars` reports it.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub text: String,
    pub x0: f64,
    pub x1: f64,
    pub top: f64,
    pub bottom: f64,
    pub doctop: f64,
    pub upright: bool,
    pub direction: i32,
    pub rotation: i32,
    pub line_top: Option<f64>,
    pub line_x0: Option<f64>,
    pub line_x1: Option<f64>,
}

/// `_line_top` for a word.
fn word_line_top(w: &Word) -> f64 {
    w.line_top.unwrap_or(w.doctop)
}

/// `WordExtractor`: the settings that decide where one word ends.
#[derive(Debug, Clone)]
pub struct WordExtractor {
    pub x_tolerance: f64,
    pub y_tolerance: f64,
    pub keep_blank_chars: bool,
    pub horizontal_ltr: bool,
    pub vertical_ttb: bool,
}

impl Default for WordExtractor {
    fn default() -> WordExtractor {
        WordExtractor {
            x_tolerance: X_TOLERANCE,
            y_tolerance: Y_TOLERANCE,
            keep_blank_chars: false,
            horizontal_ltr: true,
            vertical_ttb: false,
        }
    }
}

impl WordExtractor {
    /// `char_begins_new_word`: the gap or the line jump that opens a new word.
    fn begins_new_word(&self, prev: &CharInfo, curr: &CharInfo) -> bool {
        let (x, y, ay, cy, ax, bx, cx);
        if curr.upright {
            x = self.x_tolerance;
            y = self.y_tolerance;
            ay = line_top(prev);
            cy = line_top(curr);
            if self.horizontal_ltr {
                ax = prev.x0;
                bx = prev.x1;
                cx = curr.x0;
            } else {
                ax = -prev.x1;
                bx = -prev.x0;
                cx = -curr.x1;
            }
        } else {
            x = self.y_tolerance;
            y = self.x_tolerance;
            ay = line_x0(prev);
            cy = line_x0(curr);
            if self.vertical_ttb {
                ax = prev.top;
                bx = prev.bottom;
                cx = curr.top;
            } else {
                ax = -prev.bottom;
                bx = -prev.top;
                cx = -curr.bottom;
            }
        }
        // Intraline test, then interline test.
        cx < ax || cx > bx + x || cy > ay + y
    }

    /// `iter_chars_to_words`: split one line's characters into words.
    fn chars_to_words(&self, chars: &[CharInfo]) -> Vec<Vec<CharInfo>> {
        let mut out: Vec<Vec<CharInfo>> = Vec::new();
        let mut current: Vec<CharInfo> = Vec::new();
        for c in chars {
            let text = &c.text;
            if !self.keep_blank_chars && text.chars().all(char::is_whitespace) && !text.is_empty() {
                if !current.is_empty() {
                    out.push(current.clone());
                    current.clear();
                }
            } else if !current.is_empty()
                // La condición ya exige `!current.is_empty()`.
                && self.begins_new_word(
                    current.last().expect("current no está vacío"),
                    c,
                )
            {
                out.push(current.clone());
                current = vec![c.clone()];
            } else {
                current.push(c.clone());
            }
        }
        if !current.is_empty() {
            out.push(current);
        }
        out
    }

    /// `iter_sort_chars`: cluster by upright-ness, then by line, then order.
    fn sort_chars(&self, chars: &[CharInfo]) -> Vec<CharInfo> {
        let mut out: Vec<CharInfo> = Vec::new();
        let upright_key = |c: &CharInfo| -if c.upright { 1.0 } else { 0.0 };
        for cluster in cluster_objects(chars, upright_key, 0.0) {
            let upright = cluster[0].upright;
            let key = |c: &CharInfo| {
                if upright {
                    c.line_top.unwrap_or(c.doctop)
                } else {
                    c.line_x0.unwrap_or(c.x0)
                }
            };
            for sub in cluster_objects(&cluster, key, self.y_tolerance) {
                let mut sorted = sub.clone();
                sorted.sort_by(|a, b| {
                    let (ax, bx) = if upright {
                        (a.x0, b.x0)
                    } else {
                        (a.doctop, b.doctop)
                    };
                    ax.partial_cmp(&bx).unwrap_or(std::cmp::Ordering::Equal)
                });
                let ltr = if upright {
                    self.horizontal_ltr
                } else {
                    self.vertical_ttb
                };
                if !ltr {
                    sorted.reverse();
                }
                out.extend(sorted);
            }
        }
        out
    }

    /// `merge_chars`: one character run as a word.
    fn merge_chars(&self, chars: &[CharInfo]) -> Word {
        let mut chars: Vec<CharInfo> = chars.to_vec();
        let bbox = chars_to_bbox(&chars);
        let line_tops: Vec<f64> = chars.iter().filter_map(|c| c.line_top).collect();
        let line_x0s: Vec<f64> = chars.iter().filter_map(|c| c.line_x0).collect();
        let line_x1s: Vec<f64> = chars.iter().filter_map(|c| c.line_x1).collect();
        let doctop_adj = chars[0].doctop - chars[0].top;
        let upright = chars[0].upright;
        let direction = if if upright {
            self.horizontal_ltr
        } else {
            self.vertical_ttb
        } {
            1
        } else {
            -1
        };

        // `matrix` is (a, b, c, d); the rotation follows its signs.
        let (m0, m1) = (chars[0].matrix.0, chars[0].matrix.1);
        let mut rotation = 0;
        if !upright && m1 < 0.0 {
            // The characters run against the reading order.
            chars.reverse();
            rotation = 270;
        }
        if m0 < 0.0 && chars[0].matrix.3 < 0.0 {
            rotation = 180;
        } else if m1 > 0.0 {
            rotation = 90;
        }

        Word {
            text: chars
                .iter()
                .map(|c| expansion(&c.text).to_string())
                .collect(),
            x0: bbox.0,
            x1: bbox.2,
            top: bbox.1,
            bottom: bbox.3,
            doctop: bbox.1 + doctop_adj,
            upright,
            direction,
            rotation,
            line_top: line_tops
                .iter()
                .copied()
                .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)),
            line_x0: line_x0s
                .iter()
                .copied()
                .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)),
            line_x1: line_x1s
                .iter()
                .copied()
                .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)),
        }
    }

    /// `extract_words`: the page's characters as words.
    pub fn extract_words(&self, chars: &[CharInfo]) -> Vec<Word> {
        let ordered = self.sort_chars(chars);
        let mut out: Vec<Word> = Vec::new();
        // `groupby` on `upright`: the characters are already clustered by it.
        let mut i = 0;
        while i < ordered.len() {
            let upright = ordered[i].upright;
            let mut j = i + 1;
            while j < ordered.len() && ordered[j].upright == upright {
                j += 1;
            }
            for word_chars in self.chars_to_words(&ordered[i..j]) {
                out.push(self.merge_chars(&word_chars));
            }
            i = j;
        }
        out
    }
}

/// `_line_x1` for a word.
fn word_line_x1(w: &Word) -> f64 {
    w.line_x1.unwrap_or(w.x1)
}

/// `extract_text`: the characters of one cell as text, without layout.
pub fn extract_text(chars: &[CharInfo], y_tolerance: f64) -> String {
    if chars.is_empty() {
        return String::new();
    }
    let extractor = WordExtractor {
        y_tolerance,
        ..WordExtractor::default()
    };
    let mut words = extractor.extract_words(chars);
    let rotation = words.first().map(|w| w.rotation).unwrap_or(0);
    match rotation {
        90 | 270 => {
            words.sort_by(|a, b| {
                let (ax, bx) = (word_line_x1(a), word_line_x1(b));
                let (at, bt) = (a.top, b.top);
                let by_x = if rotation == 90 {
                    ax.partial_cmp(&bx)
                } else {
                    bx.partial_cmp(&ax)
                };
                let by_y = if rotation == 90 {
                    bt.partial_cmp(&at)
                } else {
                    at.partial_cmp(&bt)
                };
                by_x.unwrap_or(std::cmp::Ordering::Equal)
                    .then(by_y.unwrap_or(std::cmp::Ordering::Equal))
            });
            words
                .iter()
                .map(|w| w.text.clone())
                .collect::<Vec<String>>()
                .join(" ")
        }
        _ => {
            let lines = cluster_objects(&words, word_line_top, y_tolerance)
                .into_iter()
                .map(|line| {
                    line.iter()
                        .map(|w| w.text.clone())
                        .collect::<Vec<String>>()
                        .join(" ")
                })
                .collect::<Vec<String>>()
                .join("\n");
            if rotation == 180 {
                // The whole reading is upside down: reverse it, keeping the
                // line breaks as spaces.
                lines
                    .chars()
                    .rev()
                    .map(|c| if c == '\n' { ' ' } else { c })
                    .collect()
            } else {
                lines
            }
        }
    }
}

/// `make_chars`: one record per character of the page's raw text. `doctop_base`
/// is `page_height * page_number`, the offset that makes a page's y coordinates
/// unique across the document.
pub fn make_chars(blocks: &[Block], doctop_base: f64) -> Vec<CharInfo> {
    let mut out: Vec<CharInfo> = Vec::new();
    for block in blocks {
        for line in &block.lines {
            let ldir = (
                (line.dir.0 * 10000.0).round() / 10000.0,
                (line.dir.1 * 10000.0).round() / 10000.0,
            );
            // `matrix` is (a, b, c, d) of Matrix(cos, -sin, sin, cos, 0, 0).
            let matrix = (ldir.0, -ldir.1, ldir.1, ldir.0);
            let upright = ldir.1 == 0.0;
            let mut spans: Vec<&super::span::Span> = line.spans.iter().collect();
            spans.sort_by(|a, b| {
                a.bbox
                    .0
                    .partial_cmp(&b.bbox.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            for span in spans {
                let mut asc = span.ascender as f64;
                let mut dsc = span.descender as f64;
                if asc < 1e-3 {
                    asc = 0.9;
                    dsc = -0.1;
                }
                let line_ascent = span.size as f64
                    * if asc - dsc > 0.0 {
                        asc / (asc - dsc)
                    } else {
                        0.8
                    };
                let bold = span.flags & super::table::TEXT_FONT_BOLD != 0
                    || span.char_flags & super::table::TEXT_BOLD != 0;
                for ch in &span.chars {
                    // A vertical line stacking along x carries its own edges.
                    let (line_x0, line_x1) = if !upright && ldir.0 == 0.0 {
                        let ox = ch.origin.0;
                        let size = span.size as f64;
                        if ldir.1 > 0.0 {
                            (Some(ox - (size - line_ascent)), Some(ox + line_ascent))
                        } else {
                            (Some(ox - line_ascent), Some(ox + (size - line_ascent)))
                        }
                    } else {
                        (None, None)
                    };
                    out.push(CharInfo {
                        text: ch.c.to_string(),
                        x0: ch.bbox.0,
                        x1: ch.bbox.2,
                        top: ch.bbox.1,
                        bottom: ch.bbox.3,
                        doctop: ch.bbox.1 + doctop_base,
                        line_top: Some(ch.origin.1 - line_ascent + doctop_base),
                        line_x0,
                        line_x1,
                        upright,
                        matrix,
                        fontname: span.font.clone(),
                        // A rotated line reports the glyph box height instead.
                        size: if upright {
                            span.size
                        } else {
                            (ch.bbox.3 - ch.bbox.1) as f32
                        },
                        bold,
                    });
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::span::{Line, Span, SpanChar};
    use super::*;

    /// One character record, as `tools/probe_words.py` builds it: a 10-unit
    /// font whose ascender and descender add up to the size.
    fn ch(c: char, x0: f64, top: f64, upright: bool, matrix: (f64, f64, f64, f64)) -> CharInfo {
        let line_ascent = 10.0 * (0.8 / (0.8 - -0.2));
        CharInfo {
            text: c.to_string(),
            x0,
            x1: x0 + 5.0,
            top,
            bottom: top + 10.0,
            doctop: top,
            line_top: Some(top - line_ascent),
            line_x0: None,
            line_x1: None,
            upright,
            matrix,
            fontname: "F".into(),
            size: 10.0,
            bold: false,
        }
    }

    fn upright(c: char, x0: f64, top: f64) -> CharInfo {
        ch(c, x0, top, true, (1.0, 0.0, 0.0, 1.0))
    }

    fn words(chars: &[CharInfo]) -> Vec<String> {
        WordExtractor::default()
            .extract_words(chars)
            .iter()
            .map(|w| w.text.clone())
            .collect()
    }

    #[test]
    fn a_gap_over_the_tolerance_opens_a_new_word() {
        let close = [upright('a', 0.0, 0.0), upright('b', 4.0, 0.0)];
        assert_eq!(words(&close), vec!["ab"]);
        let gap = [upright('a', 0.0, 0.0), upright('b', 10.0, 0.0)];
        assert_eq!(words(&gap), vec!["a", "b"]);
    }

    #[test]
    fn a_blank_character_always_ends_a_word() {
        let chars = [
            upright('a', 0.0, 0.0),
            upright(' ', 4.0, 0.0),
            upright('b', 8.0, 0.0),
        ];
        assert_eq!(words(&chars), vec!["a", "b"]);
    }

    #[test]
    fn a_line_jump_ends_a_word_without_a_gap() {
        let chars = [upright('a', 0.0, 0.0), upright('b', 0.0, 20.0)];
        assert_eq!(words(&chars), vec!["a", "b"]);
    }

    #[test]
    fn a_ligature_expands_inside_the_word() {
        let chars = [
            upright('a', 0.0, 0.0),
            upright('b', 4.0, 0.0),
            upright('ﬁ', 8.0, 0.0),
        ];
        assert_eq!(words(&chars), vec!["abfi"]);
    }

    #[test]
    fn a_rotated_line_reverses_when_it_runs_against_the_order() {
        // matrix (0, 1, -1, 0) reads bottom-up: pymupdf reverses the characters
        // and reports rotation 270, so the text ends up backwards.
        let up = [
            ch('a', 0.0, 0.0, false, (0.0, 1.0, -1.0, 0.0)),
            ch('b', 0.0, 10.0, false, (0.0, 1.0, -1.0, 0.0)),
        ];
        let got = WordExtractor::default().extract_words(&up);
        assert_eq!(got[0].text, "ba");
        assert_eq!(got[0].rotation, 90);
        assert_eq!(got[0].direction, -1);

        let down = [
            ch('a', 0.0, 0.0, false, (0.0, -1.0, 1.0, 0.0)),
            ch('b', 0.0, 10.0, false, (0.0, -1.0, 1.0, 0.0)),
        ];
        let got = WordExtractor::default().extract_words(&down);
        assert_eq!(got[0].text, "ab");
        assert_eq!(got[0].rotation, 270);

        let flip = [
            ch('a', 0.0, 0.0, false, (-1.0, 0.0, 0.0, -1.0)),
            ch('b', 0.0, 10.0, false, (-1.0, 0.0, 0.0, -1.0)),
        ];
        let got = WordExtractor::default().extract_words(&flip);
        assert_eq!(got[0].text, "ba");
        assert_eq!(got[0].rotation, 180);
    }

    #[test]
    fn extract_text_joins_words_and_lines() {
        let chars = [
            upright('a', 0.0, 0.0),
            upright('b', 4.0, 0.0),
            upright('c', 0.0, 20.0),
            upright('d', 4.0, 20.0),
        ];
        assert_eq!(extract_text(&chars, Y_TOLERANCE), "ab\ncd");
        assert_eq!(extract_text(&[], Y_TOLERANCE), "");
    }

    #[test]
    fn make_chars_measures_a_line_from_its_baseline() {
        // An 0.8 ascender over a 1.0 font puts the line top 8 units above the
        // baseline, and `doctop_base` shifts the whole page.
        let bbox = (0.0, 10.0, 5.0, 20.0);
        let span = Span {
            text: "a".into(),
            chars: vec![SpanChar {
                c: 'a',
                bbox,
                origin: (0.0, 20.0),
            }],
            bbox,
            origin: (0.0, 20.0),
            size: 10.0,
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
        };
        let blocks = vec![Block {
            bbox,
            lines: vec![Line {
                bbox,
                dir: (1.0, 0.0),
                wmode: 0,
                spans: vec![span],
            }],
        }];
        let chars = make_chars(&blocks, 100.0);
        assert_eq!(chars.len(), 1);
        assert_eq!(chars[0].line_top, Some(112.0));
        assert_eq!(chars[0].doctop, 110.0);
        assert!(chars[0].upright);
        assert_eq!(chars[0].size, 10.0);
        assert!(!chars[0].bold);
    }

    #[test]
    fn a_bold_span_marks_every_its_character() {
        let bbox = (0.0, 10.0, 5.0, 20.0);
        let span = Span {
            text: "a".into(),
            chars: vec![SpanChar {
                c: 'a',
                bbox,
                origin: (0.0, 20.0),
            }],
            bbox,
            origin: (0.0, 20.0),
            size: 10.0,
            flags: super::super::table::TEXT_FONT_BOLD,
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
        let blocks = vec![Block {
            bbox,
            lines: vec![Line {
                bbox,
                dir: (1.0, 0.0),
                wmode: 0,
                spans: vec![span],
            }],
        }];
        assert!(make_chars(&blocks, 0.0)[0].bold);
    }
}
