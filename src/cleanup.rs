//! Pure text-cleanup helpers ported from `pdf_to_md/cli.py`.
//!
//! Every function here is deterministic and side-effect free, so it gets
//! direct unit tests plus golden comparisons against the Python output.

use regex::Regex;
use unicode_normalization::UnicodeNormalization;

/// Compila una regex cuyo patrón es un literal de código.
///
/// Un patrón literal que no compila es un error de programación, no del PDF, y
/// sólo puede aparecer al editar este fichero: por eso es `expect` y no `?`.
fn literal(pattern: &str) -> Regex {
    Regex::new(pattern).expect("el patrón es un literal y siempre compila")
}

/// Regexes reused across calls; compiled once per process.
static BR_RE: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| literal(r"(?i)<br\s*/?>"));
static HR_RE: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| literal(r"(?i)<hr\s*/?>"));
static EMPTY_ANCHOR_RE: std::sync::LazyLock<Regex> =
    std::sync::LazyLock::new(|| literal(r"<a[^>]*></a>"));
static INLINE_TAG_RE: std::sync::LazyLock<Regex> =
    std::sync::LazyLock::new(|| literal(r"</?(?:b|i|strong|em|u|span|font|p)[^>]*>"));
static ANY_TAG_RE: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| literal(r"<[^>]+>"));
static MULTI_SPACE_RE: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| literal(r"\s{2,}"));
static WHITESPACE_RE: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| literal(r"\s+"));
static ADVISORY_RE: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
    literal(concat!(
        r"\A\s*Consider using the pymupdf_layout package for a ",
        "greatly improved page layout analysis\\.\\s*\\n",
    ))
});

/// Port of `_cleanup_poppler_html`: strip HTML tags from `pdftohtml -i`
/// output and decode entities.
pub fn cleanup_poppler_html(raw: &str) -> String {
    let text = BR_RE.replace_all(raw, "\n").to_string();
    let text = HR_RE.replace_all(&text, "\n---\n").to_string();
    let text = EMPTY_ANCHOR_RE.replace_all(&text, "").to_string();
    let text = INLINE_TAG_RE.replace_all(&text, "").to_string();
    let text = ANY_TAG_RE.replace_all(&text, "").to_string();
    unescape_html(&text)
}

/// Port of `_cleanup_poppler_text`: form feeds become page separators.
pub fn cleanup_poppler_text(raw: &str) -> String {
    raw.replace('\u{000c}', "\n\n---\n\n")
}

/// Port of `_cleanup_common`: NFKC normalize, collapse blank lines, drop
/// isolated page numbers/footers, tidy bullets and runs of spaces.
pub fn cleanup_common(text: &str) -> String {
    let text = text.nfkc().collect::<String>();
    let mut lines: Vec<String> = Vec::new();
    let mut previous_blank = false;

    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    for line in normalized.split('\n') {
        let stripped = line.trim().to_string();
        if stripped.is_empty() {
            if !previous_blank {
                lines.push(String::new());
            }
            previous_blank = true;
            continue;
        }
        previous_blank = false;

        // Drop isolated page numbers / footers commonly produced by poppler.
        let all_digits = !stripped.is_empty() && stripped.chars().all(|c| c.is_numeric());
        if all_digits || matches!(stripped.to_lowercase().as_str(), "f" | "ff") {
            continue;
        }

        let clean = stripped.replace(['\u{2022}', '\u{2023}'], "- ");
        lines.push(MULTI_SPACE_RE.replace_all(&clean, " ").to_string());
    }

    let mut out = lines.join("\n");
    out = out.trim().to_string();
    if !out.is_empty() {
        out.push('\n');
    }
    out
}

/// Port of `_cleanup_ocr_text`: NFKC, collapse whitespace per line.
#[allow(dead_code)] // wired in the image-OCR path (phase 4)
pub fn cleanup_ocr_text(raw: &str) -> String {
    let text = raw.nfkc().collect::<String>();
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut lines: Vec<String> = Vec::new();
    let mut previous_blank = false;

    for line in text.split('\n') {
        let clean = WHITESPACE_RE.replace_all(line, " ").trim().to_string();
        if clean.is_empty() {
            if !previous_blank {
                lines.push(String::new());
            }
            previous_blank = true;
            continue;
        }
        previous_blank = false;
        lines.push(clean);
    }

    lines.join("\n").trim().to_string()
}

/// Port of `_normalize_for_match`: NFKC, lowercase, keep only a-z0-9.
pub fn normalize_for_match(text: &str) -> String {
    let normalized = text.nfkc().collect::<String>().to_lowercase();
    normalized
        .chars()
        .filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        .collect()
}

/// Port of `_alnum_count`.
#[allow(dead_code)] // wired in the image-OCR path (phase 4)
pub fn alnum_count(text: &str) -> usize {
    text.chars().filter(|c| c.is_alphanumeric()).count()
}

/// Port of `_strip_pymupdf4llm_advisory`.
#[allow(dead_code)] // wired in the pymupdf4llm backend (phase 3)
pub fn strip_pymupdf4llm_advisory(md: &str) -> String {
    ADVISORY_RE.replace(md, "").to_string()
}

/// Minimal HTML entity decoder covering the entities poppler emits plus
/// numeric references (Python's `html.unescape` parity for our inputs).
pub fn unescape_html(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(idx) = rest.find('&') {
        out.push_str(&rest[..idx]);
        let tail = &rest[idx..];
        let (decoded, consumed) = decode_entity(tail);
        out.push_str(&decoded);
        rest = &tail[consumed..];
    }
    out.push_str(rest);
    out
}

fn decode_entity(tail: &str) -> (String, usize) {
    // Numeric references: &#123; and &#x1F60;
    if let Some(semi) = tail.find(';') {
        let body = &tail[1..semi];
        if let Some(hex) = body.strip_prefix("#x").or_else(|| body.strip_prefix("#X")) {
            if let Ok(cp) = u32::from_str_radix(hex, 16) {
                if let Some(ch) = char::from_u32(cp) {
                    return (ch.to_string(), semi + 1);
                }
            }
        } else if let Some(dec) = body.strip_prefix('#') {
            if let Ok(cp) = dec.parse::<u32>() {
                if let Some(ch) = char::from_u32(cp) {
                    return (ch.to_string(), semi + 1);
                }
            }
        } else {
            let named = named_entity(body);
            if let Some((ch, _len)) = named {
                return (ch.to_string(), semi + 1);
            }
        }
    }
    ("&".to_string(), 1)
}

fn named_entity(name: &str) -> Option<(char, usize)> {
    // name excludes '&' and ';'; the returned length is len(name).
    let table: &[(&str, char)] = &[
        ("amp", '&'),
        ("lt", '<'),
        ("gt", '>'),
        ("quot", '"'),
        ("apos", '\''),
        ("nbsp", '\u{00a0}'),
        ("copy", '\u{00a9}'),
        ("reg", '\u{00ae}'),
        ("trade", '\u{2122}'),
        ("hellip", '\u{2026}'),
        ("mdash", '\u{2014}'),
        ("ndash", '\u{2013}'),
        ("lsquo", '\u{2018}'),
        ("rsquo", '\u{2019}'),
        ("ldquo", '\u{201c}'),
        ("rdquo", '\u{201d}'),
        ("bull", '\u{2022}'),
        ("middot", '\u{00b7}'),
        ("deg", '\u{00b0}'),
        ("frac12", '\u{00bd}'),
    ];
    table
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, c)| (*c, name.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poppler_html_strips_tags_and_brackets() {
        // Verified against the Python implementation:
        //   _cleanup_poppler_html(raw) == 'a\nb\n---\ncyz&'
        let raw = "a<br/>b<hr>c<a href=\"x\">y</a><p>z</p>&amp;";
        let out = cleanup_poppler_html(raw);
        assert_eq!(out, "a\nb\n---\ncyz&");
    }

    #[test]
    fn poppler_html_drops_empty_anchors() {
        let raw = "antes <a href=\"u\"></a> despues";
        let out = cleanup_poppler_html(raw);
        assert_eq!(out, "antes  despues");
    }

    #[test]
    fn poppler_text_form_feed_becomes_separator() {
        assert_eq!(cleanup_poppler_text("a\u{000c}b"), "a\n\n---\n\nb");
    }

    #[test]
    fn common_drops_page_numbers_and_collapses_blanks() {
        // Python resets previous_blank on dropped lines too, so the blank
        // after "f" is emitted again.
        let text = "hola\n\n1\nf\n\nmundo  aquí";
        let out = cleanup_common(text);
        assert_eq!(out, "hola\n\n\nmundo aquí\n");
    }

    #[test]
    fn common_replaces_bullets() {
        let out = cleanup_common("\u{2022} uno\n\u{2023} dos");
        assert_eq!(out, "- uno\n- dos\n");
    }

    #[test]
    fn normalize_for_match_keeps_ascii_only() {
        assert_eq!(normalize_for_match("AñO 2026!"), "ao2026");
    }

    #[test]
    fn advisory_strip() {
        let md = "Consider using the pymupdf_layout package for a greatly \
                  improved page layout analysis.\n# Titulo";
        assert_eq!(strip_pymupdf4llm_advisory(md), "# Titulo");
    }

    #[test]
    fn unescape_named_and_numeric() {
        assert_eq!(unescape_html("a&amp;b&#65;&#x42;c"), "a&bABc");
        assert_eq!(unescape_html("x&nbsp;y"), "x\u{00a0}y");
        assert_eq!(unescape_html("100%&"), "100%&");
    }

    #[test]
    fn ocr_text_collapses_whitespace() {
        assert_eq!(
            cleanup_ocr_text(" hola   mundo \n\n  fin "),
            "hola mundo\n\nfin"
        );
    }
}
