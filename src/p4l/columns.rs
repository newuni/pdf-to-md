//! `column_boxes`: group a page's text blocks into column-sized rectangles.
//!
//! Blocks that touch horizontally and share a background are merged, then the
//! result is sorted so that text reads left to right, top to bottom.
//!
//! Port of `column_boxes` in `pymupdf4llm/helpers/multi_column.py`. The rag
//! path always passes its own paths and textpage, so the `footer_margin` and
//! `header_margin` arguments only feed defaults that never apply here.

use crate::p4l::rect::{are_disjoint, contains, intersect, is_empty, join, Rect};
use crate::p4l::text::{Block, Line};
use crate::p4l::utils::is_white;

/// One vector graphic, as `column_boxes` sees it.
pub struct Drawing {
    /// Bounding box of the path.
    pub rect: Rect,
    /// Stroke width, when the path is stroked.
    pub width: Option<f64>,
}

/// Everything `column_boxes` needs beyond the page's text blocks.
pub struct Page<'a> {
    /// The page's mediabox, with rotation removed.
    pub rect: Rect,
    /// The text blocks, in MuPDF's own order.
    pub blocks: &'a [Block],
    /// Vector graphics on the page.
    pub paths: &'a [Drawing],
    /// Areas to treat as images: tables and vector graphics clusters.
    pub avoid: &'a [Rect],
    /// Image rectangles found on the page.
    pub images: &'a [Rect],
    /// Ignore text written upon images.
    pub no_image_text: bool,
    /// Ignore the page's images altogether.
    pub ignore_images: bool,
}

/// `in_bbox`: the 1-based index of the first box containing `bb`, else 0.
fn in_bbox(bb: Rect, bboxes: &[Rect]) -> usize {
    bboxes
        .iter()
        .position(|b| contains(*b, bb))
        .map(|i| i + 1)
        .unwrap_or(0)
}

/// `are_disjoint` with `strict=True`: shared edges count as touching.
fn are_disjoint_strict(a: Rect, b: Rect) -> bool {
    a.0 > b.2 || a.2 < b.0 || a.1 > b.3 || a.3 < b.1
}

/// `intersects_bboxes`: does `bb` touch any of `bboxes`?
fn intersects_bboxes(bb: Rect, bboxes: &[Rect]) -> bool {
    bboxes.iter().any(|b| !are_disjoint_strict(bb, *b))
}

/// `can_extend`: may `temp` grow by `bb` without hitting anything in
/// `bboxlist` or `vert_bboxes`?
fn can_extend(temp: Rect, bb: Rect, bboxlist: &[Option<Rect>], vert_bboxes: &[Rect]) -> bool {
    let touches = intersects_bboxes(temp, vert_bboxes);
    bboxlist.iter().all(|b| {
        touches
            || match b {
                None => true,
                Some(b) => *b == bb || is_empty(intersect(temp, *b)),
            }
    })
}

/// Sort `nblocks[from..to]` by left coordinate, as `clean_nblocks` does.
fn sort_by_x0(nblocks: &mut [Rect], from: usize, to: usize) {
    nblocks[from..to].sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
}

/// `clean_nblocks`: drop duplicates, then sort near-bottom segments by x.
fn clean_nblocks(nblocks: &mut Vec<Rect>) {
    if nblocks.len() < 2 {
        return;
    }
    // Remove duplicates, walking backwards. Python indexes nblocks[i - 1],
    // which wraps to the last item at i == 0.
    let mut i = nblocks.len();
    while i > 0 {
        i -= 1;
        if nblocks.is_empty() {
            break;
        }
        let idx = i.min(nblocks.len() - 1);
        let bb1 = nblocks[idx];
        let prev = if idx == 0 { nblocks.len() - 1 } else { idx - 1 };
        if nblocks[prev] == bb1 {
            nblocks.remove(idx);
        }
    }
    if nblocks.is_empty() {
        return;
    }

    // Sort each run of blocks with almost the same bottom by left coordinate.
    let mut y1 = nblocks[0].3;
    let mut i0 = 0;
    let mut i1 = 0;
    for i in 1..nblocks.len() {
        if (nblocks[i].3 - y1).abs() > 3.0 {
            if i1 > i0 {
                sort_by_x0(nblocks, i0, i1 + 1);
            }
            y1 = nblocks[i].3;
            i0 = i;
        }
        i1 = i;
    }
    if i1 > i0 {
        sort_by_x0(nblocks, i0, i1 + 1);
    }
}

/// `join_rects_phase2`: even out the left and right borders, then join the
/// blocks that sit directly above one another.
fn join_rects_phase2(bboxes: &[Rect]) -> Vec<Rect> {
    let mut prects: Vec<Rect> = bboxes.to_vec();
    for i in 0..prects.len() {
        let b = prects[i];
        let x0 = prects
            .iter()
            .filter(|bb| (bb.0 - b.0).abs() <= 3.0)
            .map(|bb| bb.0)
            .fold(f64::INFINITY, f64::min);
        let x1 = prects
            .iter()
            .filter(|bb| (bb.2 - b.2).abs() <= 3.0)
            .map(|bb| bb.2)
            .fold(f64::NEG_INFINITY, f64::max);
        prects[i] = (x0, b.1, x1, b.3);
    }

    prects.sort_by(|a, b| {
        (a.0, a.1)
            .partial_cmp(&(b.0, b.1))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut new_rects = vec![prects[0]];
    for r in prects.iter().skip(1) {
        // `new_rects` arranca con `prects[0]`, así que nunca está vacío.
        let r0 = new_rects
            .last_mut()
            .expect("new_rects arranca con un rectángulo");
        let joins =
            (r.0 - r0.0).abs() <= 3.0 && (r.2 - r0.2).abs() <= 3.0 && (r0.3 - r.1).abs() <= 10.0;
        if joins {
            // `join` sólo devuelve `None` con un slice vacío, y éste tiene dos.
            *r0 = join(&[*r0, *r]).expect("el slice tiene dos rectángulos");
            continue;
        }
        new_rects.push(*r);
    }
    new_rects
}

/// The distinct rects among `rects` that touch `temp`.
fn touching_set(rects: &[Rect], temp: Rect) -> Vec<Rect> {
    let mut out: Vec<Rect> = Vec::new();
    for r in rects {
        if !are_disjoint(temp, *r) && !out.contains(r) {
            out.push(*r);
        }
    }
    out
}

/// `join_rects_phase3`: merge blocks whose overlap hides no third block, as
/// long as they share a background and their columns line up.
fn join_rects_phase3(bboxes: &[Rect], path_rects: &[Rect]) -> Vec<Rect> {
    let mut prects: Vec<Rect> = bboxes.to_vec();
    let mut new_rects: Vec<Rect> = Vec::new();

    while !prects.is_empty() {
        let mut prect0 = prects[0];
        let mut repeat = true;
        while repeat {
            repeat = false;
            let mut i = prects.len().saturating_sub(1);
            while i > 0 {
                let prect1 = prects[i];
                // Do not join across columns.
                if prect1.0 > prect0.2 || prect1.2 < prect0.0 {
                    i -= 1;
                    continue;
                }
                // Do not join different backgrounds.
                if in_bbox(prect0, path_rects) != in_bbox(prect1, path_rects) {
                    i -= 1;
                    continue;
                }
                // `join` sólo devuelve `None` con un slice vacío, y éste tiene dos.
                let temp = join(&[prect0, prect1]).expect("el slice tiene dos rectángulos");
                let mut all = prects.clone();
                all.extend_from_slice(&new_rects);
                let test = touching_set(&all, temp);
                let mut expected = vec![prect0, prect1];
                expected.dedup_by(|a, b| a == b);
                if test == expected {
                    prect0 = temp;
                    prects[0] = temp;
                    prects.remove(i);
                    repeat = true;
                }
                i -= 1;
            }
        }
        new_rects.push(prect0);
        prects.remove(0);
    }

    // Sort by the left-most rect that overlaps like a "P" above this one.
    let mut sort_rects: Vec<(Rect, (f64, f64))> = Vec::new();
    for box_ in &new_rects {
        let left_rects: Vec<Rect> = new_rects
            .iter()
            .filter(|r| {
                r.2 < box_.0
                    && ((box_.1 <= r.1 && r.1 <= box_.3) || (box_.1 <= r.3 && r.3 <= box_.3))
            })
            .copied()
            .collect();
        let key = match left_rects
            .iter()
            .max_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal))
        {
            Some(last) => (last.1, box_.0),
            None => (box_.1, box_.0),
        };
        sort_rects.push((*box_, key));
    }
    sort_rects.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    sort_rects.iter().map(|(r, _)| *r).collect()
}

/// Group the page's text blocks into column rectangles.
pub fn column_boxes(page: &Page) -> Vec<Rect> {
    // Path rectangles, with degenerate ones given a small extent.
    let mut path_rects: Vec<Rect> = page
        .paths
        .iter()
        .map(|p| {
            let lwidth = p.width.map(|w| w * 0.5).unwrap_or(0.5);
            let mut r = p.rect;
            if r.2 == r.0 {
                r.0 -= lwidth;
                r.2 += lwidth;
            }
            if r.3 == r.1 {
                r.1 -= lwidth;
                r.3 += lwidth;
            }
            r
        })
        .collect();
    path_rects.sort_by(|a, b| {
        (a.1, a.0)
            .partial_cmp(&(b.1, b.0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Image bboxes: the avoid list plus, when relevant, the page's images.
    let mut img_bboxes: Vec<Rect> = page.avoid.to_vec();
    if !page.ignore_images {
        img_bboxes.extend_from_slice(page.images);
    }

    // Text bboxes, skipping vertical text and text upon images.
    let mut vert_bboxes: Vec<Rect> = Vec::new();
    let mut bboxes: Vec<Rect> = Vec::new();
    for b in page.blocks {
        let bbox = block_bbox(b);
        if page.no_image_text && in_bbox(bbox, &img_bboxes) > 0 {
            continue;
        }
        let line0 = match b.lines.first() {
            Some(l) => l,
            None => continue,
        };
        if (1.0 - line0.dir.0).abs() > 1e-3 {
            vert_bboxes.push(bbox);
            continue;
        }
        let mut srect: Option<Rect> = None;
        for line in &b.lines {
            let text: String = line.chars.iter().map(|c| c.c).collect();
            if is_white(&text) {
                continue;
            }
            let lbbox = line_bbox(line);
            srect = Some(match srect {
                Some(s) => join(&[s, lbbox]).expect("el slice tiene dos rectángulos"),
                None => lbbox,
            });
        }
        if let Some(srect) = srect {
            if !is_empty(srect) {
                bboxes.push(srect);
            }
        }
    }

    // Sort by background, then top, then left.
    bboxes.sort_by(|a, b| {
        let (ia, ib) = (in_bbox(*a, &path_rects), in_bbox(*b, &path_rects));
        (ia, a.1, a.0)
            .partial_cmp(&(ib, b.1, b.0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if std::env::var_os("PDF_TO_MD_RAG_COLUMNS").is_some() {
        eprintln!("  cols bboxes={:?}", bboxes);
    }
    if bboxes.is_empty() {
        return vec![];
    }

    // Join blocks into columns. `rest` holds the not-yet-visited blocks; the
    // Python loop nulls out each one it consumes, so `can_extend` sees the
    // remaining blocks plus holes for the consumed ones.
    let mut nblocks = vec![bboxes[0]];
    let rest = &bboxes[1..];
    for (i, bb) in rest.iter().enumerate() {
        let mut check = false;
        let mut temp = *bb;
        let mut j = 0;
        for (kj, nbb) in nblocks.iter().enumerate() {
            if nbb.2 < bb.0 || bb.2 < nbb.0 {
                continue;
            }
            if in_bbox(*nbb, &path_rects) != in_bbox(*bb, &path_rects) {
                continue;
            }
            // `join` sólo devuelve `None` con un slice vacío, y éste tiene dos.
            let joined = join(&[*bb, *nbb]).expect("el slice tiene dos rectángulos");
            let list: Vec<Option<Rect>> = nblocks.iter().map(|r| Some(*r)).collect();
            // `can_extend` skips the block being extended, so pass `nbb`: the
            // candidate `bb` is not among `nblocks` and would never match.
            if can_extend(joined, *nbb, &list, &vert_bboxes) {
                check = true;
                temp = joined;
                j = kj;
                break;
            }
        }
        if !check {
            nblocks.push(*bb);
            j = nblocks.len() - 1;
            temp = nblocks[j];
        }
        let mut all: Vec<Option<Rect>> = vec![None; i + 1];
        all.extend(rest[i + 1..].iter().map(|r| Some(*r)));
        if !can_extend(temp, *bb, &all, &vert_bboxes) {
            nblocks.push(*bb);
        } else {
            nblocks[j] = temp;
        }
    }

    clean_nblocks(&mut nblocks);
    if nblocks.is_empty() {
        return nblocks;
    }
    let nblocks = join_rects_phase2(&nblocks);
    if std::env::var_os("PDF_TO_MD_RAG_COLUMNS").is_some() {
        eprintln!("  cols phase2={:?}", nblocks);
    }
    join_rects_phase3(&nblocks, &path_rects)
}

/// The bbox of one MuPDF block.
pub fn block_bbox(b: &Block) -> Rect {
    let mut out = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    for line in &b.lines {
        let lbbox = line_bbox(line);
        out.0 = out.0.min(lbbox.0);
        out.1 = out.1.min(lbbox.1);
        out.2 = out.2.max(lbbox.2);
        out.3 = out.3.max(lbbox.3);
    }
    out
}

/// The bbox of one MuPDF line.
pub fn line_bbox(line: &Line) -> Rect {
    let mut out = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    for c in &line.chars {
        out.0 = out.0.min(c.bbox.0);
        out.1 = out.1.min(c.bbox.1);
        out.2 = out.2.max(c.bbox.2);
        out.3 = out.3.max(c.bbox.3);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p4l::text::Char;

    fn line(chars: &[(char, f64, f64, f64, f64)]) -> Line {
        Line {
            chars: chars
                .iter()
                .map(|(c, x0, y0, x1, y1)| Char {
                    c: *c,
                    origin: (*x0, *y0),
                    bbox: (*x0, *y0, *x1, *y1),
                    size: 10.0,
                    font: "Font".to_string(),
                    flags: 4,
                    char_flags: 16,
                    color: 0,
                    ascender: 1.0,
                    descender: -0.2,
                })
                .collect(),
            dir: (1.0, 0.0),
            wmode: 0,
            bidi: 0,
        }
    }

    fn block(lines: Vec<Line>) -> Block {
        Block { lines }
    }

    #[test]
    fn white_blocks_are_dropped_and_vertical_text_is_avoided() {
        let blocks = vec![
            block(vec![line(&[(' ', 0.0, 0.0, 10.0, 10.0)])]),
            block(vec![Line {
                chars: vec![Char {
                    c: 'x',
                    origin: (0.0, 20.0),
                    bbox: (0.0, 20.0, 10.0, 30.0),
                    size: 10.0,
                    font: "F".to_string(),
                    flags: 4,
                    char_flags: 16,
                    color: 0,
                    ascender: 1.0,
                    descender: -0.2,
                }],
                dir: (0.0, 1.0),
                wmode: 1,
                bidi: 0,
            }]),
            block(vec![line(&[('a', 0.0, 40.0, 10.0, 50.0)])]),
        ];
        let page = Page {
            rect: (0.0, 0.0, 600.0, 800.0),
            blocks: &blocks,
            paths: &[],
            avoid: &[],
            images: &[],
            no_image_text: false,
            ignore_images: true,
        };
        let out = column_boxes(&page);
        // The vertical block is avoided, the white one is empty.
        assert_eq!(out, [(0.0, 40.0, 10.0, 50.0)]);
    }

    #[test]
    fn blocks_in_one_column_join_into_a_single_rect() {
        let blocks = vec![
            block(vec![line(&[('a', 100.0, 100.0, 200.0, 110.0)])]),
            block(vec![line(&[('b', 100.0, 200.0, 200.0, 210.0)])]),
        ];
        let page = Page {
            rect: (0.0, 0.0, 600.0, 800.0),
            blocks: &blocks,
            paths: &[],
            avoid: &[],
            images: &[],
            no_image_text: false,
            ignore_images: true,
        };
        let out = column_boxes(&page);
        assert_eq!(out, [(100.0, 100.0, 200.0, 210.0)]);
    }

    #[test]
    fn side_by_side_blocks_stay_separate() {
        let blocks = vec![
            block(vec![line(&[('a', 50.0, 100.0, 150.0, 110.0)])]),
            block(vec![line(&[('b', 300.0, 100.0, 400.0, 110.0)])]),
        ];
        let page = Page {
            rect: (0.0, 0.0, 600.0, 800.0),
            blocks: &blocks,
            paths: &[],
            avoid: &[],
            images: &[],
            no_image_text: false,
            ignore_images: true,
        };
        let out = column_boxes(&page);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0], (50.0, 100.0, 150.0, 110.0));
        assert_eq!(out[1], (300.0, 100.0, 400.0, 110.0));
    }
}
