//! OCR block injection ported from `_inject_image_ocr_into_markdown` and
//! friends. Pure string logic, fully unit-testable.

use regex::Regex;

/// Port of the `ImageOcrBlock` dataclass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageOcrBlock {
    pub page: usize,
    pub order: usize,
    pub text: String,
}

fn image_anchor_re() -> Regex {
    Regex::new(
        r"(?i)(^<!--\s*image\s*-->$|captura de pantalla|screenshot|\.(?:png|jpe?g|webp)\b)",
    )
    .unwrap()
}

fn pymupdf_page_end_re() -> Regex {
    Regex::new(r"(?i)^---\s*end of page=(\d+)\s*---\s*$").unwrap()
}

/// Port of `_is_page_separator`.
pub fn is_page_separator(line: &str, backend: &str) -> bool {
    let stripped = line.trim();
    match backend {
        "pymupdf4llm" => pymupdf_page_end_re().is_match(stripped),
        "poppler" => stripped == "---",
        _ => false,
    }
}

/// Port of `_format_ocr_block`.
pub fn format_ocr_block(block: &ImageOcrBlock) -> Vec<String> {
    vec![
        format!("[OCR_IMAGE page={} index={}]", block.page + 1, block.order),
        block.text.clone(),
        "[/OCR_IMAGE]".to_string(),
    ]
}

/// Port of `_inject_image_ocr_into_markdown`.
pub fn inject_image_ocr_into_markdown(
    md: &str,
    blocks: &[ImageOcrBlock],
    backend: &str,
) -> (String, usize) {
    if md.trim().is_empty() || blocks.is_empty() {
        return (md.to_string(), 0);
    }

    let source_norm = crate::cleanup::normalize_for_match(md);
    let filtered: Vec<&ImageOcrBlock> = blocks
        .iter()
        .filter(|b| {
            let block_norm = crate::cleanup::normalize_for_match(&b.text);
            if block_norm.len() < 120 {
                return false;
            }
            let probe = &block_norm[..block_norm.len().min(240)];
            !(probe.is_empty() || source_norm.contains(probe))
        })
        .collect();

    if filtered.is_empty() {
        return (md.to_string(), 0);
    }

    let lines: Vec<&str> = md.split('\n').collect();
    let mut anchors: Vec<(usize, usize)> = Vec::new(); // (line idx, page)
    let mut current_page = 0usize;
    let anchor_re = image_anchor_re();
    for (i, line) in lines.iter().enumerate() {
        if anchor_re.is_match(line.trim()) {
            anchors.push((i, current_page));
        }
        if is_page_separator(line, backend) {
            current_page += 1;
        }
    }

    if std::env::var_os("PDF_TO_MD_OCR_DEBUG").is_some() {
        eprintln!("  anchors={anchors:?} filtered={}", filtered.len());
    }

    let mut insert_after: std::collections::HashMap<usize, Vec<usize>> =
        std::collections::HashMap::new();
    let mut used_anchor_idx: std::collections::HashSet<usize> =
        std::collections::HashSet::new();
    let mut leftovers_by_page: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();

    let mut blocks_by_page: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (bi, b) in filtered.iter().enumerate() {
        blocks_by_page.entry(b.page).or_default().push(bi);
    }

    for (page, page_blocks) in &blocks_by_page {
        let page_anchor_idxs: Vec<usize> = anchors
            .iter()
            .filter(|(_, page_n)| *page_n == *page)
            .filter(|(line_idx, _)| !used_anchor_idx.contains(line_idx))
            .map(|(line_idx, _)| *line_idx)
            .collect();
        let mut page_anchor_idxs = page_anchor_idxs;
        for bi in page_blocks {
            if let Some(anchor_idx) = page_anchor_idxs.first().copied() {
                used_anchor_idx.insert(anchor_idx);
                page_anchor_idxs.remove(0);
                insert_after.entry(anchor_idx).or_default().push(*bi);
            } else {
                leftovers_by_page.entry(*page).or_default().push(*bi);
            }
        }
    }

    let mut free_anchors: Vec<usize> = anchors
        .iter()
        .filter(|(line_idx, _)| !used_anchor_idx.contains(line_idx))
        .map(|(line_idx, _)| *line_idx)
        .collect();

    for (page, still_left) in leftovers_by_page.iter_mut() {
        let _ = page;
        let mut rest = std::mem::take(still_left);
        let mut kept = Vec::new();
        for bi in rest.drain(..) {
            if let Some(anchor_idx) = free_anchors.first().copied() {
                free_anchors.remove(0);
                insert_after.entry(anchor_idx).or_default().push(bi);
            } else {
                kept.push(bi);
            }
        }
        *still_left = kept;
    }

    if std::env::var_os("PDF_TO_MD_OCR_DEBUG").is_some() {
        eprintln!("  insert_after={insert_after:?}");
    }

    let mut out: Vec<String> = Vec::new();
    let mut inserted_count = 0usize;
    let mut emitted_leftovers: std::collections::HashSet<usize> =
        std::collections::HashSet::new();
    let mut current_page = 0usize;

    let emit_leftovers = |page: usize,
                              leftovers: &std::collections::BTreeMap<
                                usize,
                                Vec<usize>,
                              >,
                              filtered: &[&ImageOcrBlock],
                              out: &mut Vec<String>,
                              inserted_count: &mut usize,
                              emitted: &mut std::collections::HashSet<usize>| {
        if emitted.contains(&page) {
            return;
        }
        emitted.insert(page);
        for bi in leftovers.get(&page).unwrap_or(&Vec::new()) {
            out.push(String::new());
            out.extend(format_ocr_block(filtered[*bi]));
            out.push(String::new());
            *inserted_count += 1;
        }
    };

    for (i, line) in lines.iter().enumerate() {
        if is_page_separator(line, backend) {
            emit_leftovers(
                current_page,
                &leftovers_by_page,
                &filtered,
                &mut out,
                &mut inserted_count,
                &mut emitted_leftovers,
            );
        }

        out.push(line.to_string());
        for bi in insert_after.get(&i).unwrap_or(&Vec::new()) {
            out.push(String::new());
            out.extend(format_ocr_block(filtered[*bi]));
            out.push(String::new());
            inserted_count += 1;
        }

        if is_page_separator(line, backend) {
            current_page += 1;
        }
    }

    emit_leftovers(
        current_page,
        &leftovers_by_page,
        &filtered,
        &mut out,
        &mut inserted_count,
        &mut emitted_leftovers,
    );
    for page in leftovers_by_page.keys() {
        emit_leftovers(
            *page,
            &leftovers_by_page,
            &filtered,
            &mut out,
            &mut inserted_count,
            &mut emitted_leftovers,
        );
    }

    let mut rendered = out.join("\n");
    rendered = rendered.trim().to_string();
    if !rendered.is_empty() {
        rendered.push('\n');
    }
    (rendered, inserted_count)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(page: usize, order: usize, text: &str) -> ImageOcrBlock {
        ImageOcrBlock {
            page,
            order,
            text: text.to_string(),
        }
    }

    const LONG: &str = "texto suficientemente largo para superar el filtro de \
                        cien veinte caracteres normalizados del inyectador de \
                        bloques OCR de este proyecto de migracion a rust";

    #[test]
    fn no_blocks_is_identity() {
        let (out, n) = inject_image_ocr_into_markdown("hola", &[], "poppler");
        assert_eq!(out, "hola");
        assert_eq!(n, 0);
    }

    #[test]
    fn duplicate_text_is_skipped() {
        let md = format!("contenido {LONG}");
        let (out, n) = inject_image_ocr_into_markdown(
            &md,
            &[block(0, 1, LONG)],
            "poppler",
        );
        assert_eq!(out, md);
        assert_eq!(n, 0);
    }

    #[test]
    fn block_appended_without_anchors() {
        let md = "intro";
        let (out, n) = inject_image_ocr_into_markdown(
            md,
            &[block(0, 1, LONG)],
            "poppler",
        );
        assert_eq!(n, 1);
        assert!(out.contains("[OCR_IMAGE page=1 index=1]"));
        assert!(out.ends_with("[/OCR_IMAGE]\n"));
    }

    #[test]
    fn anchor_key_is_the_line_index() {
        let mut lines = vec!["titulo", "algo", "image.png", "mas texto"];
        let (out, n) = inject_image_ocr_into_markdown(
            &lines.join("\n"),
            &[block(0, 1, LONG)],
            "poppler",
        );
        assert_eq!(n, 1);
        let rendered = out.lines().collect::<Vec<_>>();
        let img = rendered
            .iter()
            .position(|l| *l == "image.png")
            .expect("anchor kept");
        let marker = rendered
            .iter()
            .position(|l| l.starts_with("[OCR_IMAGE"))
            .expect("block inserted");
        assert_eq!(
            marker,
            img + 2,
            "the block must follow its anchor line, got {rendered:?}"
        );
        let _ = lines.remove(0);
    }

    #[test]
    fn page_separator_detection() {
        assert!(is_page_separator("---", "poppler"));
        assert!(!is_page_separator("texto", "poppler"));
        assert!(is_page_separator(
            "--- end of page=3 ---",
            "pymupdf4llm"
        ));
        assert!(!is_page_separator("---", "docling"));
    }
}