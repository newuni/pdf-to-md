//! `IdentifyHeaders`: the font-size histogram behind Markdown header levels.
//!
//! Every non-white span of every page contributes its rounded font size plus
//! the character count of its trimmed text. The most frequent size becomes the
//! body text, and the larger sizes that remain map to `#`, `##`, ... in
//! decreasing size order.
//!
//! Port of `IdentifyHeaders` in `pymupdf4llm/helpers/pymupdf_rag.py`.

use std::collections::BTreeMap;
use std::collections::HashMap;

use crate::p4l::span::Span;
use crate::p4l::utils::{is_white, strip};

/// The rounded font sizes seen so far, mapped to their character counts.
pub type FontSizes = HashMap<i32, i32>;

/// The header levels of one document.
#[derive(Debug, Default)]
pub struct IdentifyHeaders {
    /// Text at or below this size is body text.
    pub body_limit: f64,
    /// A rounded font size mapped to its `#`*n*` ` prefix, smallest size first.
    pub header_id: BTreeMap<i32, String>,
}

impl IdentifyHeaders {
    /// Build the histogram from every page's spans.
    ///
    /// `body_limit` forces a minimum body size; `max_levels` caps the number of
    /// header levels, as the Python `max_levels` argument does.
    pub fn new(spans: &[Span], body_limit: f64, max_levels: usize) -> Self {
        let fontsizes = count_spans(spans);
        Self::from_fontsizes(&fontsizes, body_limit, max_levels)
    }

    /// Build the histogram from pre-counted font sizes.
    pub fn from_fontsizes(fontsizes: &FontSizes, body_limit: f64, max_levels: usize) -> Self {
        // The most frequent size wins, ties going to the larger one.
        let mut temp: Vec<(i32, i32)> = fontsizes.iter().map(|(k, v)| (*k, *v)).collect();
        temp.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));

        let body_limit = temp
            .last()
            .map(|t| body_limit.max(t.0 as f64))
            .unwrap_or(body_limit);

        // Up to `max_levels` sizes above the body text, largest first.
        let mut sizes: Vec<i32> = fontsizes
            .keys()
            .filter(|f| **f as f64 > body_limit)
            .copied()
            .collect();
        sizes.sort_by(|a, b| b.cmp(a));
        sizes.truncate(max_levels);

        let mut header_id = BTreeMap::new();
        for (i, size) in sizes.iter().enumerate() {
            header_id.insert(*size, "#".repeat(i + 1) + " ");
        }
        // Only sizes above the body text stay headers, so the limit drops to
        // just below the smallest header size.
        let body_limit = header_id
            .keys()
            .next()
            .map(|k| *k as f64 - 1.0)
            .unwrap_or(body_limit);

        Self {
            body_limit,
            header_id,
        }
    }

    /// `get_header_id`: the `#`*n*` ` prefix of one span, empty for body text.
    pub fn get_header_id(&self, size: f32) -> &str {
        let fontsize = py_round(size as f64);
        if fontsize as f64 <= self.body_limit {
            return "";
        }
        self.header_id
            .get(&fontsize)
            .map(String::as_str)
            .unwrap_or("")
    }
}

/// `count_spans`: add every non-white span's rounded size and trimmed length.
pub fn count_spans(spans: &[Span]) -> FontSizes {
    let mut out = FontSizes::new();
    for s in spans {
        if is_white(&s.text) {
            continue;
        }
        *out.entry(py_round(s.size as f64)).or_default() += strip(&s.text).chars().count() as i32;
    }
    out
}

/// Python's `round`: halves go to the even neighbour, unlike Rust's `round`.
pub fn py_round(v: f64) -> i32 {
    let floor = v.floor();
    let frac = v - floor;
    if frac > 0.5 {
        (floor + 1.0) as i32
    } else if frac < 0.5 {
        floor as i32
    } else {
        let f = floor as i32;
        if f % 2 == 0 {
            f
        } else {
            f + 1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p4l::span::{Span, SpanChar};

    fn span(text: &str, size: f32) -> Span {
        Span {
            chars: text
                .chars()
                .map(|c| SpanChar {
                    c,
                    bbox: (0.0, 0.0, 0.0, 0.0),
                    origin: (0.0, 10.0),
                })
                .collect(),
            text: text.to_string(),
            bbox: (0.0, 0.0, 10.0, 10.0),
            origin: (0.0, 10.0),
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

    #[test]
    fn the_most_frequent_size_becomes_the_body_text() {
        let spans = vec![
            span("body body body", 10.0),
            span("body body body", 10.0),
            span("title", 20.0),
        ];
        let h = IdentifyHeaders::new(&spans, 12.0, 6);
        // The smallest header size drops the body limit just below it.
        assert_eq!(h.body_limit, 19.0);
        assert_eq!(h.get_header_id(20.0), "# ");
        assert_eq!(h.get_header_id(10.0), "");
    }

    #[test]
    fn a_forced_body_limit_wins_over_the_histogram() {
        let spans = vec![span("title", 20.0), span("title", 20.0), span("body", 10.0)];
        let h = IdentifyHeaders::new(&spans, 25.0, 6);
        // 25 is above every size, so nothing is a header.
        assert_eq!(h.body_limit, 25.0);
        assert_eq!(h.get_header_id(20.0), "");
    }

    #[test]
    fn larger_sizes_get_more_hashes() {
        let spans = vec![
            span("body", 10.0),
            span("h2", 14.0),
            span("h1", 20.0),
            span("h3", 12.0),
        ];
        let h = IdentifyHeaders::new(&spans, 12.0, 6);
        assert_eq!(h.get_header_id(20.0), "# ");
        assert_eq!(h.get_header_id(14.0), "## ");
        // 12 is the body limit itself, so it stays body text.
        assert_eq!(h.get_header_id(12.0), "");
    }

    #[test]
    fn only_six_levels_are_kept() {
        let mut spans = Vec::new();
        for size in [30.0, 28.0, 26.0, 24.0, 22.0, 20.0, 18.0] {
            spans.push(span("x", size));
        }
        spans.push(span("body", 10.0));
        let h = IdentifyHeaders::new(&spans, 12.0, 6);
        assert_eq!(h.header_id.len(), 6);
        // The smallest kept size becomes the body limit.
        assert_eq!(h.body_limit, 19.0);
    }

    #[test]
    fn halves_round_to_the_even_neighbour() {
        assert_eq!(py_round(10.5), 10);
        assert_eq!(py_round(11.5), 12);
        assert_eq!(py_round(10.4), 10);
        assert_eq!(py_round(-10.5), -10);
    }
}
