//! Scratch experiment: print the image-OCR candidates of a PDF.
use pdf_to_md::extract;

fn main() {
    let path = std::env::args().nth(1).expect("pdf path");
    let lang = std::env::args().nth(2).unwrap_or("eng".to_string());
    let doc = lopdf::Document::load(&path).expect("load");
    for (pageno, (_, page_id)) in doc.get_pages().iter().enumerate() {
        let page = doc
            .get_object(*page_id)
            .expect("page")
            .as_dict()
            .expect("dict");
        let area = extract::page_area(page);
        let height = extract::page_height(page);
        let placements = extract::image_placements(&doc, page, height).expect("placements");
        println!(
            "page {pageno}: area={area:.0} height={height:.0} placements={}",
            placements.len()
        );
        if pageno == 0 {
            dump_xobjects(&doc, page);
        }
        for p in &placements {
            let kept = extract::keep_placement(p, area);
            println!(
                "  xref={:?} rect=({:.0},{:.0},{:.0},{:.0}) kept={kept}",
                p.xref, p.x0, p.y0, p.x1, p.y1
            );
            if !kept {
                continue;
            }
            match extract::raw_image(&doc, p.xref) {
                Ok(img) => {
                    let rgb = img.to_rgb();
                    println!(
                        "    {}x{} ch={} rgb={}",
                        img.width,
                        img.height,
                        img.channels,
                        rgb.is_some()
                    );
                }
                Err(e) => println!("    err {e}"),
            }
        }
    }
    let _ = lang;
}

/// Print the page's /XObject entries with their subtypes.
fn dump_xobjects(doc: &lopdf::Document, page: &lopdf::Dictionary) {
    let Some(res) = page.get(b"Resources").ok() else {
        println!("  no /Resources");
        return;
    };
    let Some(res) = res.as_dict().ok() else {
        println!("  /Resources is not a dict");
        return;
    };
    let Some(xobj) = res.get(b"XObject").ok().and_then(|r| r.as_dict().ok()) else {
        println!("  no /XObject");
        return;
    };
    for (name, val) in xobj.iter() {
        let id = match val {
            lopdf::Object::Reference(id) => *id,
            _ => continue,
        };
        let subtype = doc
            .get_object(id)
            .ok()
            .and_then(|o| o.as_stream().ok())
            .and_then(|s| s.dict.get(b"Subtype").ok())
            .cloned();
        println!("  xobj {name:?} -> {id:?} subtype={subtype:?}");
    }
}
