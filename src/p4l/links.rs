//! Port of `page.get_links()`, filtered to the URI links the rag path keeps.
//!
//! `parms.links` is what `resolve_links` consults to turn a span into a
//! markdown link, so every `/Link` annotation carrying a URI matters. The
//! annotation rectangle lives in PDF user space; pymupdf reports it in the
//! page's own space, top-left origin.

use lopdf::{Dictionary, Document, Object};

use super::rect::Rect;

/// One URI link of a page, as `page.get_links()` reports it.
#[derive(Debug, Clone, PartialEq)]
pub struct Link {
    /// The hot area of the link, in the page's space.
    pub from: Rect,
    pub uri: String,
}

/// Every annotation of a page, resolved.
fn annots<'d>(doc: &'d Document, page: &'d Dictionary) -> Vec<&'d Dictionary> {
    let Some(array) = page
        .get(b"Annots")
        .ok()
        .and_then(|a| resolve(doc, a).and_then(|o| o.as_array().ok()))
    else {
        return Vec::new();
    };
    array
        .iter()
        .filter_map(|item| resolve(doc, item).and_then(|o| dict_of(doc, o)))
        .collect()
}

/// `parms.annot_rects`: every annotation rectangle, which keeps a background
/// path from being mistaken for a decoration.
pub fn annot_rects(doc: &Document, page: &Dictionary, height: f64) -> Vec<Rect> {
    annots(doc, page)
        .iter()
        .filter_map(|d| rect_of(d))
        .map(|(x0, y0, x1, y1)| (x0, height - y1, x1, height - y0))
        .collect()
}

/// The page's URI links, in annotation order.
pub fn page_links(doc: &Document, page: &Dictionary, height: f64) -> Vec<Link> {
    let mut out = Vec::new();
    for dict in annots(doc, page) {
        let Some(uri) = uri_of(doc, dict) else {
            continue;
        };
        let Some((x0, y0, x1, y1)) = rect_of(dict) else {
            continue;
        };
        out.push(Link {
            from: (x0, height - y1, x1, height - y0),
            uri,
        });
    }
    out
}

/// The URI whose hot area covers the middle of `bbox`, which is how pymupdf
/// decides that a span is a link.
pub fn uri_at(links: &[Link], bbox: Rect) -> Option<String> {
    let (x0, y0, x1, y1) = bbox;
    links
        .iter()
        .find(|link| {
            // Es el centro del área caliente del enlace, no el del trozo:
            // pymupdf mira si el enlace cae dentro del trozo.
            let hot = link.from;
            let middle = ((hot.0 + hot.2) / 2.0, (hot.1 + hot.3) / 2.0);
            x0 <= middle.0 && middle.0 <= x1 && y0 <= middle.1 && middle.1 <= y1
        })
        .map(|link| link.uri.clone())
}

/// The URI of one annotation, from `/URI` or from its action dictionary.
fn uri_of(doc: &Document, dict: &Dictionary) -> Option<String> {
    let value = match dict.get(b"URI") {
        Ok(u) => u.clone(),
        Err(_) => dict
            .get(b"A")
            .ok()
            .and_then(|a| dict_of(doc, a).and_then(|d| d.get(b"URI").ok()))?
            .clone(),
    };
    match resolve(doc, &value)? {
        Object::String(bytes, _) => Some(String::from_utf8_lossy(bytes).to_string()),
        _ => None,
    }
}

/// The annotation's `/Rect`, in PDF user space.
fn rect_of(dict: &Dictionary) -> Option<Rect> {
    let numbers = dict.get(b"Rect").ok()?.as_array().ok()?;
    let (a, b, c, d) = (
        number(numbers.first()?)?,
        number(numbers.get(1)?)?,
        number(numbers.get(2)?)?,
        number(numbers.get(3)?)?,
    );
    Some((a, b, c, d))
}

fn number(o: &Object) -> Option<f64> {
    match o {
        Object::Real(n) => Some(*n),
        Object::Integer(n) => Some(*n as f64),
        _ => None,
    }
}

fn resolve<'d>(doc: &'d Document, o: &'d Object) -> Option<&'d Object> {
    match o {
        Object::Reference(id) => doc.get_object(*id).ok(),
        other => Some(other),
    }
}

fn dict_of<'d>(doc: &'d Document, o: &'d Object) -> Option<&'d Dictionary> {
    match resolve(doc, o)? {
        Object::Dictionary(d) => Some(d),
        _ => None,
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use lopdf::{Dictionary, Object};

    /// A one-page document whose `/Annots` holds the given dictionaries.
    fn page_with(annots: Vec<Object>) -> (lopdf::Document, Dictionary) {
        let mut doc = lopdf::Document::new();
        let mut page = Dictionary::new();
        page.set(b"Annots", Object::Array(annots));
        let id = doc.add_object(page);
        let owned = doc
            .get_object(id)
            .expect("page object")
            .as_dict()
            .expect("page dict")
            .clone();
        (doc, owned)
    }

    fn annot(uri: Object) -> Object {
        let mut dict = Dictionary::new();
        dict.set(b"Subtype", Object::Name(b"Link".to_vec()));
        dict.set(
            b"Rect",
            Object::Array(vec![
                Object::Integer(10),
                Object::Integer(20),
                Object::Integer(110),
                Object::Integer(40),
            ]),
        );
        dict.set(b"URI", uri);
        Object::Dictionary(dict)
    }

    #[test]
    fn a_link_is_reported_in_the_pages_own_space() {
        let (doc, page) = page_with(vec![annot(Object::String(
            b"https://example.com".to_vec(),
            lopdf::StringFormat::Literal,
        ))]);
        let links = page_links(&doc, &page, 540.0);
        assert_eq!(links.len(), 1);
        // The y axis grows upwards in PDF user space, downwards on the page.
        assert_eq!(links[0].from, (10.0, 500.0, 110.0, 520.0));
        assert_eq!(links[0].uri, "https://example.com");
    }

    #[test]
    fn an_action_dictionary_carries_the_uri_too() {
        let mut action = Dictionary::new();
        action.set(b"S", Object::Name(b"URI".to_vec()));
        action.set(
            b"URI",
            Object::String(b"mailto:a@b.c".to_vec(), lopdf::StringFormat::Literal),
        );
        let mut dict = Dictionary::new();
        dict.set(b"A", Object::Dictionary(action));
        dict.set(
            b"Rect",
            Object::Array(vec![
                Object::Integer(0),
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(1),
            ]),
        );
        let (doc, page) = page_with(vec![Object::Dictionary(dict)]);
        let links = page_links(&doc, &page, 100.0);
        assert_eq!(links[0].uri, "mailto:a@b.c");
    }

    #[test]
    fn an_annotation_without_a_uri_is_not_a_link() {
        let mut dict = Dictionary::new();
        dict.set(b"Subtype", Object::Name(b"Text".to_vec()));
        dict.set(
            b"Rect",
            Object::Array(vec![
                Object::Integer(0),
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(1),
            ]),
        );
        let (doc, page) = page_with(vec![Object::Dictionary(dict)]);
        assert!(page_links(&doc, &page, 100.0).is_empty());
        // The rag path still keeps its rectangle to keep paths out of the way.
        assert_eq!(annot_rects(&doc, &page, 100.0), [(0.0, 99.0, 1.0, 100.0)]);
    }
}
