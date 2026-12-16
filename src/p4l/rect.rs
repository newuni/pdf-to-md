//! Rectangle predicates shared by the pymupdf4llm stages.
//!
//! Each function mirrors one helper in `pymupdf4llm/helpers/utils.py` and keeps
//! its comparison operators verbatim, because the boundary cases (touching
//! edges, empty boxes) decide where lines and tables get split.

/// A rectangle as `(x0, y0, x1, y1)` in page coordinates, y growing downwards.
pub type Rect = (f64, f64, f64, f64);

/// `bbox_is_empty`: pymupdf treats degenerate boxes as empty.
pub fn is_empty(r: Rect) -> bool {
    r.0 >= r.2 || r.1 >= r.3
}

/// `are_disjoint` with `strict=False`: shared edges still count as outside.
pub fn are_disjoint(a: Rect, b: Rect) -> bool {
    a.0 >= b.2 || a.2 <= b.0 || a.1 >= b.3 || a.3 <= b.1
}

/// `bbox_in_bbox`.
pub fn contains(outer: Rect, inner: Rect) -> bool {
    outer.0 <= inner.0 && outer.1 <= inner.1 && outer.2 >= inner.2 && outer.3 >= inner.3
}

/// `intersect_rects`.
pub fn intersect(a: Rect, b: Rect) -> Rect {
    (a.0.max(b.0), a.1.max(b.1), a.2.min(b.2), a.3.min(b.3))
}

/// `Rect.intersects`: the two boxes share a non-empty area.
pub fn intersects(a: Rect, b: Rect) -> bool {
    let i = intersect(a, b);
    i.0 < i.2 && i.1 < i.3
}

/// `almost_in_bbox`: the intersection covers `portion` of the box area.
pub fn almost_in(rect: Rect, clip: Rect, portion: f64) -> bool {
    let inter = intersect(rect, clip);
    let inter_area = (inter.2 - inter.0).max(0.0) * (inter.3 - inter.1).max(0.0);
    let box_area = (rect.2 - rect.0) * (rect.3 - rect.1);
    inter_area >= box_area * portion
}

/// `join_rects`: the bounding box of every input.
pub fn join(rects: &[Rect]) -> Option<Rect> {
    let first = rects.first()?;
    Some((
        first
            .0
            .min(rects.iter().map(|r| r.0).fold(f64::INFINITY, f64::min)),
        first
            .1
            .min(rects.iter().map(|r| r.1).fold(f64::INFINITY, f64::min)),
        first
            .2
            .max(rects.iter().map(|r| r.2).fold(f64::NEG_INFINITY, f64::max)),
        first
            .3
            .max(rects.iter().map(|r| r.3).fold(f64::NEG_INFINITY, f64::max)),
    ))
}

/// `refine_boxes`: join rectangles with a pairwise non-empty overlap.
///
/// `enlarge` grows every rectangle in all directions before the sweep, which
/// the vector-graphics stage uses to merge clusters that nearly touch.
pub fn refine_boxes(boxes: &[Rect], enlarge: f64) -> Vec<Rect> {
    let delta = (-enlarge, -enlarge, enlarge, enlarge);
    let mut prects: Vec<Rect> = boxes.to_vec();
    let mut out = Vec::new();
    while !prects.is_empty() {
        let head = prects.remove(0);
        let mut r = (
            head.0 + delta.0,
            head.1 + delta.1,
            head.2 + delta.2,
            head.3 + delta.3,
        );
        let mut repeat = true;
        while repeat {
            repeat = false;
            let mut i = prects.len();
            while i > 0 {
                i -= 1;
                let other = prects[i];
                if !are_disjoint(r, other) {
                    r = join(&[r, other]).unwrap_or(r);
                    prects.remove(i);
                    repeat = true;
                }
            }
        }
        out.push(r);
    }
    out.sort_by(|a, b| {
        (a.0, a.1)
            .partial_cmp(&(b.0, b.1))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out.dedup_by(|a, b| (a.0, a.1, a.2, a.3) == (b.0, b.1, b.2, b.3));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn touching_edges_stay_disjoint() {
        assert!(are_disjoint(
            (0.0, 0.0, 10.0, 10.0),
            (10.0, 0.0, 20.0, 10.0)
        ));
        assert!(!are_disjoint(
            (0.0, 0.0, 10.0, 10.0),
            (5.0, 0.0, 20.0, 10.0)
        ));
    }

    #[test]
    fn almost_in_uses_the_box_area_not_the_clip() {
        // Half of the box lies outside the clip.
        assert!(almost_in(
            (0.0, 0.0, 10.0, 10.0),
            (0.0, 0.0, 6.0, 10.0),
            0.51
        ));
        assert!(!almost_in(
            (0.0, 0.0, 10.0, 10.0),
            (0.0, 0.0, 4.0, 10.0),
            0.51
        ));
    }

    #[test]
    fn refine_boxes_merges_overlaps_and_keeps_touching_apart() {
        let boxes = [
            (0.0, 0.0, 10.0, 10.0),
            (5.0, 5.0, 15.0, 15.0),
            (20.0, 20.0, 30.0, 30.0),
        ];
        let out = refine_boxes(&boxes, 0.0);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0], (0.0, 0.0, 15.0, 15.0));
        assert_eq!(out[1], (20.0, 20.0, 30.0, 30.0));
    }
}
