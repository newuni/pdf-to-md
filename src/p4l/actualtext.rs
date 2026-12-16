//! `do_extract_within_actualtext`: the marked-content metadata that replaces
//! the text it wraps.
//!
//! A `/ActualText` entry on a marked-content point tells the reader what the
//! enclosed text *means*. Producers use it for ligatures, for a bullet followed
//! by a zero-width space, and for text drawn with a font that cannot encode it.
//! MuPDF's stext device keeps the string in the device and, whenever a text span
//! is emitted inside such a block, matches the span's characters against it:
//! the shared prefix and postfix are kept, and only the middle is replaced.
//!
//! Port of `do_extract_within_actualtext`, `flush_actualtext` and `rune_index`
//! in `mupdf/source/fitz/stext-device.c`.

/// The metadata string, with the runes already matched removed from the head.
#[derive(Debug, Clone, PartialEq)]
pub struct ActualText {
    /// The whole string; `pos` is where the next rune to match sits.
    text: Vec<char>,
    /// How much of `text` has been matched so far.
    pos: usize,
}

impl ActualText {
    /// A new metadata string, decoded from its PDF string bytes.
    pub fn new(text: String) -> Self {
        Self {
            text: text.chars().collect(),
            pos: 0,
        }
    }

    /// Whether any rune is left to match.
    pub fn is_empty(&self) -> bool {
        self.pos >= self.text.len()
    }

    /// The runes still unmatched, for the flush at `EMC`.
    pub fn rest(&self) -> &[char] {
        &self.text[self.pos..]
    }

    /// Replace one span's characters by the metadata string.
    ///
    /// Mirrors `do_extract_within_actualtext`: a matching prefix is kept, a
    /// matching postfix is kept, and the middle takes the metadata's runes.
    pub fn extract(&mut self, span: &[char]) -> Vec<char> {
        let mut out: Vec<char> = Vec::new();

        // Spot a matching prefix and send it.
        let mut start = 0;
        while start < span.len() {
            let Some(&rune) = self.text.get(self.pos) else {
                break;
            };
            if rune != span[start] || rune == '\0' {
                break;
            }
            start += 1;
            self.pos += 1;
        }
        out.extend(span[..start].iter().copied());
        if start == span.len() {
            self.shorten();
            return out;
        }

        // Spot a matching postfix. It is only sent once the middle is done.
        // Both cursors walk backwards together: `end` marks how much of the
        // span the prefix and the middle consumed, so `span[end..]` is the
        // postfix that goes out at the end.
        let mut tail = self.text.len();
        let mut end = span.len();
        while end > start {
            let Some(&rune) = self.text.get(tail - 1) else {
                break;
            };
            if span[end - 1] != rune {
                break;
            }
            end -= 1;
            tail -= 1;
        }

        // The middle takes the metadata's runes, from the head.
        let mut i = start;
        while i < end {
            let rune = if (i - start) < (tail - self.pos) {
                let r = self.text[self.pos + (i - start)];
                self.pos += 1;
                r
            } else {
                // MuPDF leaves the rune at -1 here.
                '\0'
            };
            out.push(rune);
            i += 1;
        }

        if end == span.len() {
            self.shorten();
            return out;
        }

        // Send the metadata runes that neither the middle nor the postfix took.
        let count = (self.text.len() - self.pos).saturating_sub(span.len() - end);
        for _ in 0..count {
            if let Some(&rune) = self.text.get(self.pos) {
                out.push(rune);
                self.pos += 1;
            }
        }
        out.extend(span[end..].iter().copied());
        self.shorten();
        out
    }

    /// `memmove(mt->text, actualtext, z)`: drop what has been matched.
    fn shorten(&mut self) {
        self.text.drain(..self.pos);
        self.pos = 0;
    }
}

/// Decode a PDF string used as metadata: a UTF-16BE byte order mark wins, else
/// the bytes are already text.
pub fn decode(bytes: &[u8]) -> String {
    if bytes.len() >= 2 && bytes[0] == 0xFE && bytes[1] == 0xFF {
        let mut out = String::new();
        let rest = &bytes[2..];
        for pair in rest.chunks(2) {
            if pair.len() < 2 {
                break;
            }
            let unit = u16::from_be_bytes([pair[0], pair[1]]);
            out.push(char::from_u32(unit as u32).unwrap_or('\0'));
        }
        return out;
    }
    String::from_utf8_lossy(bytes).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_byte_order_mark_makes_the_string_utf16be() {
        assert_eq!(decode(&[0xFE, 0xFF, 0x20, 0x0B]), "\u{200b}");
        assert_eq!(decode(b"lie"), "lie");
    }

    #[test]
    fn a_wholly_replaced_span_takes_the_metadata() {
        // BADOK draws a bullet, then a zero-width space under an /ActualText.
        let mut at = ActualText::new("\u{200b}".to_string());
        assert_eq!(at.extract(&[' ']), vec!['\u{200b}']);
        assert!(at.is_empty());
    }

    #[test]
    fn a_shared_prefix_is_kept() {
        let mut at = ActualText::new("lie".to_string());
        assert_eq!(at.extract(&['l', 'i', 'e']), vec!['l', 'i', 'e']);
        assert!(at.is_empty());
    }

    #[test]
    fn only_the_middle_is_replaced() {
        // "lie" over a span that already starts with "li".
        let mut at = ActualText::new("lie".to_string());
        assert_eq!(at.extract(&['l', 'i', 'b']), vec!['l', 'i', 'e']);
        assert!(at.is_empty());
    }

    #[test]
    fn a_longer_metadata_keeps_its_tail_for_the_next_span() {
        let mut at = ActualText::new("abc".to_string());
        assert_eq!(at.extract(&['a']), vec!['a']);
        assert_eq!(at.rest(), ['b', 'c']);
    }

    /// La cola del span sobrevive: sólo el medio toma los runas de los metadatos.
    ///
    /// `end` nunca se decrementaba, así que `span[end..]` quedaba vacío y el
    /// ramal de la cola era código muerto: la cola del span se perdía y el
    /// medio la cubría con `'\0'`.
    #[test]
    fn a_matching_postfix_survives() {
        // "le" sobre un span "xae": la 'e' final coincide con la del span, así
        // que es cola y no medio.
        let mut at = ActualText::new("le".to_string());
        assert_eq!(at.extract(&['x', 'a', 'e']), vec!['l', '\0', 'e']);
    }
}
