//! Temporary dump: print the Rust `get_drawings` records of one PDF in the
//! probe's format, so they can be diffed against `drawings_probe.py`.

use std::path::Path;

use anyhow::{Context, Result};
use lopdf::Document;
use pdf_to_md::p4l::drawings::{Drawing, Item, Kind};
use pdf_to_md::p4l::page::extract_drawings;

fn fmt_point(p: (f64, f64)) -> String {
    format!("({:.2}, {:.2})", p.0, p.1)
}

fn fmt_rect(r: (f64, f64, f64, f64)) -> String {
    format!("({:.2}, {:.2}, {:.2}, {:.2})", r.0, r.1, r.2, r.3)
}

fn fmt_color(c: Option<[f64; 3]>) -> String {
    match c {
        None => "None".to_string(),
        Some(c) => format!(
            "({})",
            c.iter()
                .map(|v| format!("{:.3}", v))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn fmt_item(item: &Item) -> String {
    match item {
        Item::Rect(r) => format!("re {}", fmt_rect(*r)),
        Item::Line { p0, p1 } => format!("l {} {}", fmt_point(*p0), fmt_point(*p1)),
        Item::Curve(pts) | Item::Quad(pts) => format!(
            "{} {}",
            if matches!(item, Item::Quad(_)) {
                "qu"
            } else {
                "c"
            },
            pts.iter()
                .map(|p| fmt_point(*p))
                .collect::<Vec<_>>()
                .join(" ")
        ),
    }
}

fn fmt_kind(kind: Kind) -> &'static str {
    match kind {
        Kind::Fill => "f",
        Kind::Stroke => "s",
        Kind::Both => "fs",
    }
}

fn fmt_drawing(name: &str, pno: usize, d: &Drawing) -> String {
    let close = match d.close_path {
        None => "None".to_string(),
        Some(true) => "True".to_string(),
        Some(false) => "False".to_string(),
    };
    let mut out = format!(
        "{} p{} type={} width={:.2} close={} fill={} color={}\n",
        name,
        pno,
        fmt_kind(d.kind),
        d.width,
        close,
        fmt_color(d.fill),
        fmt_color(d.color),
    );
    out.push_str(&format!("  rect {}\n", fmt_rect(d.rect)));
    for item in &d.items {
        out.push_str(&format!("  item {}\n", fmt_item(item)));
    }
    out
}

/// Volcado de depuración, no una prueba: sin `DRAWINGS_PDF` no tiene nada
/// que comparar. `cargo test -- --ignored DRAWINGS_PDF=…` lo ejecuta.
#[test]
#[ignore = "requiere DRAWINGS_PDF"]
fn dump() -> Result<()> {
    let name = std::env::var("DRAWINGS_PDF").context("DRAWINGS_PDF")?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf();
    let doc = Document::load(root.join("input").join(&name))?;
    let pages = doc.get_pages();
    for (pno, (_, id)) in pages.iter().enumerate() {
        let page = doc
            .get_object(*id)
            .context("page object")?
            .as_dict()
            .context("page dictionary")?;

        for d in extract_drawings(&doc, page)? {
            print!("{}", fmt_drawing(&format!("input/{}", name), pno, &d));
        }
    }
    Ok(())
}
