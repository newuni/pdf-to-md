//! Scratch experiment: dump embedded images of a PDF via lopdf.
use lopdf::{Document, Object};

fn main() {
    let path = std::env::args().nth(1).expect("pdf path");
    let doc = Document::load(&path).expect("load");
    let pages = doc.get_pages();
    println!("pages: {}", pages.len());

    for (pageno, page_id) in pages.iter().take(3) {
        let page = doc
            .get_object(*page_id)
            .expect("page obj")
            .as_dict()
            .unwrap();
        let xobj = page
            .get(b"Resources")
            .ok()
            .and_then(|r| r.as_dict().ok())
            .and_then(|r| r.get(b"XObject").ok())
            .and_then(|r| r.as_dict().ok());
        let Some(xobj) = xobj else {
            println!("page {pageno}: no XObject dict");
            continue;
        };
        for (name, val) in xobj.iter() {
            let id = match val {
                Object::Reference(id) => *id,
                _ => continue,
            };
            let obj = doc.get_object(id).expect("xobj obj");
            let s = match obj {
                Object::Stream(s) => s,
                _ => continue,
            };
            let dict = &s.dict;
            let subtype = dict.get(b"Subtype").ok();
            let filter = dict.get(b"Filter").ok();
            let width = dict.get(b"Width").ok();
            let height = dict.get(b"Height").ok();
            let decoded = s
                .decompressed_content()
                .map(|d| d.len())
                .unwrap_or_default();
            println!(
                "page {pageno} xobj {name:?} subtype={subtype:?} filter={filter:?} \
                 {width:?}x{height:?} raw={} decoded={decoded}",
                s.content.len()
            );
        }
    }
}
