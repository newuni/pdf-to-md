//! Edge helpers of the table detector, ported from `pymupdf/table.py`.
//!
//! An edge is one line segment of a candidate table: a drawn rule, a
//! rectangle side, or a user-specified line. `join_edge_group` merges the
//! edges that lie on the same infinite line and are close enough to touch,
//! which is what turns a page's rules into the long lines the cell finder
//! later intersects.

/// `DEFAULT_JOIN_TOLERANCE`.
pub const DEFAULT_JOIN_TOLERANCE: f64 = 3.0;

/// `DEFAULT_SNAP_TOLERANCE`.
pub const DEFAULT_SNAP_TOLERANCE: f64 = 3.0;

/// The two orientations an edge can have, as `line_to_edge` decides them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Orientation {
    /// Horizontal: `x0`/`x1` are the extent, `top == bottom`.
    H,
    /// Vertical: `top`/`bottom` are the extent, `x0 == x1`.
    V,
}

/// The drawing an edge came from, as `object_type` records it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectType {
    /// A straight `l` item of a content stream.
    Line,
    /// One side of a rectangle decomposed by `rect_to_edges`.
    RectEdge,
    /// One segment of a curve decomposed by `curve_to_edges`.
    CurveEdge,
}

/// One edge, mirroring the edge dicts of `table.py`.
#[derive(Debug, Clone, PartialEq)]
pub struct Edge {
    pub x0: f64,
    pub x1: f64,
    pub top: f64,
    pub bottom: f64,
    pub width: f64,
    pub height: f64,
    pub orientation: Orientation,
    pub object_type: ObjectType,
    /// The top coordinate in doctop space (page height times page number added).
    pub doctop: f64,
    /// PDF-native (bottom-up) y coordinates, when the edge carries them.
    pub y0: Option<f64>,
    pub y1: Option<f64>,
}

/// The coordinate `resize_object` moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeKey {
    X0,
    X1,
    Top,
    Bottom,
}

/// `resize_object`: move one coordinate of an edge, keeping the derived
/// fields (`width`, `height`, `doctop`, `y0`, `y1`) consistent.
pub fn resize_object(obj: &Edge, key: EdgeKey, value: f64) -> Edge {
    let mut out = obj.clone();
    match key {
        EdgeKey::X0 => {
            out.width = obj.x1 - value;
            out.x0 = value;
        }
        EdgeKey::X1 => {
            out.width = value - obj.x0;
            out.x1 = value;
        }
        EdgeKey::Top => {
            let diff = value - obj.top;
            out.doctop = obj.doctop + diff;
            out.height = obj.height - diff;
            if let Some(y1) = obj.y1 {
                out.y1 = Some(y1 - diff);
            }
            out.top = value;
        }
        EdgeKey::Bottom => {
            let diff = value - obj.bottom;
            out.height = obj.height + diff;
            if let Some(y0) = obj.y0 {
                out.y0 = Some(y0 - diff);
            }
            out.bottom = value;
        }
    }
    out
}

/// `join_edge_group`: join the edges along one infinite line that are
/// within `tolerance` pixels of one another.
///
/// Panics on an empty slice, as Python's `sorted_edges[0]` does.
pub fn join_edge_group(edges: &[Edge], orientation: Orientation, tolerance: f64) -> Vec<Edge> {
    let mut sorted = edges.to_vec();
    sorted.sort_by(|a, b| {
        min_prop(a, orientation)
            .partial_cmp(&min_prop(b, orientation))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut joined = vec![sorted[0].clone()];
    for e in &sorted[1..] {
        let last = joined.last_mut().expect("joined holds one edge");
        if min_prop(e, orientation) <= max_prop(last, orientation) + tolerance {
            if max_prop(e, orientation) > max_prop(last, orientation) {
                *last = resize_object(last, max_key(orientation), max_prop(e, orientation));
            }
        } else {
            joined.push(e.clone());
        }
    }
    joined
}

fn min_prop(e: &Edge, o: Orientation) -> f64 {
    match o {
        Orientation::H => e.x0,
        Orientation::V => e.top,
    }
}

fn max_prop(e: &Edge, o: Orientation) -> f64 {
    match o {
        Orientation::H => e.x1,
        Orientation::V => e.bottom,
    }
}

fn max_key(o: Orientation) -> EdgeKey {
    match o {
        Orientation::H => EdgeKey::X1,
        Orientation::V => EdgeKey::Bottom,
    }
}

/// The axis an attribute moves along, as `snap_objects` reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    H,
    V,
}

/// The attribute `snap_objects` clusters and moves by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Attr {
    X0,
    X1,
    Top,
    Bottom,
}

impl Attr {
    fn axis(self) -> Axis {
        match self {
            Attr::X0 | Attr::X1 => Axis::H,
            Attr::Top | Attr::Bottom => Axis::V,
        }
    }

    fn get(self, e: &Edge) -> f64 {
        match self {
            Attr::X0 => e.x0,
            Attr::X1 => e.x1,
            Attr::Top => e.top,
            Attr::Bottom => e.bottom,
        }
    }
}

/// `cluster_list`: group sorted values so that each one is within `tolerance`
/// of the previous one.
fn cluster_list(xs: &[f64], tolerance: f64) -> Vec<Vec<f64>> {
    let mut sorted: Vec<f64> = xs.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    sorted.dedup();
    if tolerance == 0.0 || sorted.len() < 2 {
        return sorted.iter().map(|x| vec![*x]).collect();
    }
    let mut groups: Vec<Vec<f64>> = Vec::new();
    let mut current = vec![sorted[0]];
    let mut last = sorted[0];
    for &x in &sorted[1..] {
        if x <= last + tolerance {
            current.push(x);
        } else {
            groups.push(current.clone());
            current = vec![x];
        }
        last = x;
    }
    groups.push(current);
    groups
}

/// `make_cluster_dict`: every distinct value with the index of the cluster it
/// belongs to, sorted by value.
fn cluster_index(values: &[f64], tolerance: f64) -> Vec<(f64, usize)> {
    let mut out = Vec::new();
    for (i, group) in cluster_list(values, tolerance).into_iter().enumerate() {
        for val in group {
            out.push((val, i));
        }
    }
    out
}

/// The cluster of `value`, looked up by exact equality as the Python dict does.
fn cluster_of(index: &[(f64, usize)], value: f64) -> usize {
    index
        .iter()
        .find(|(v, _)| v.partial_cmp(&value) == Some(std::cmp::Ordering::Equal))
        .expect("every value comes from the same set")
        .1
}

/// `cluster_objects`: group the objects by their key, keeping the order of
/// the input inside each group.
pub fn cluster_objects<T: Clone>(xs: &[T], key: impl Fn(&T) -> f64, tolerance: f64) -> Vec<Vec<T>> {
    let keys: Vec<f64> = xs.iter().map(&key).collect();
    let index = cluster_index(&keys, tolerance);
    let mut tuples: Vec<(&T, usize)> = xs.iter().map(|x| (x, cluster_of(&index, key(x)))).collect();
    tuples.sort_by_key(|(_, idx)| *idx);
    let mut groups: Vec<(usize, Vec<T>)> = Vec::new();
    for (x, idx) in tuples {
        match groups.last_mut() {
            Some((ci, g)) if *ci == idx => g.push(x.clone()),
            _ => groups.push((idx, vec![x.clone()])),
        }
    }
    groups.into_iter().map(|(_, g)| g).collect()
}

/// `move_object`: shift an edge along one axis, keeping `doctop` and the
/// PDF-native y coordinates consistent.
pub fn move_object(obj: &Edge, axis: Axis, value: f64) -> Edge {
    let mut out = obj.clone();
    match axis {
        Axis::H => {
            out.x0 += value;
            out.x1 += value;
        }
        Axis::V => {
            out.top += value;
            out.bottom += value;
            out.doctop += value;
            if let Some(y0) = out.y0 {
                out.y0 = Some(y0 - value);
            }
            if let Some(y1) = out.y1 {
                out.y1 = Some(y1 - value);
            }
        }
    }
    out
}

/// `snap_objects`: move every object of a cluster so that it sits on the
/// cluster's average.
pub fn snap_objects(objs: &[Edge], attr: Attr, tolerance: f64) -> Vec<Edge> {
    let axis = attr.axis();
    let mut out = Vec::new();
    for cluster in cluster_objects(objs, |e| attr.get(e), tolerance) {
        let avg = cluster.iter().map(|e| attr.get(e)).sum::<f64>() / cluster.len() as f64;
        for e in &cluster {
            out.push(move_object(e, axis, avg - attr.get(e)));
        }
    }
    out
}

/// `filter_edges`: keep the edges of one orientation, of one object type, and
/// long enough along their own axis.
pub fn filter_edges(
    edges: &[Edge],
    orientation: Option<Orientation>,
    edge_type: Option<ObjectType>,
    min_length: f64,
) -> Vec<Edge> {
    edges
        .iter()
        .filter(|e| {
            let dim = match e.orientation {
                Orientation::V => e.height,
                Orientation::H => e.width,
            };
            let et_correct = edge_type.map(|t| e.object_type == t).unwrap_or(true);
            let orient_correct = orientation.map(|o| e.orientation == o).unwrap_or(true);
            et_correct && orient_correct && dim >= min_length
        })
        .cloned()
        .collect()
}

/// `obj_to_bbox`: an edge as the rectangle it spans.
pub fn obj_to_bbox(e: &Edge) -> super::rect::Rect {
    (e.x0, e.top, e.x1, e.bottom)
}

/// A crossing of one vertical and one horizontal edge.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vertex {
    pub x: f64,
    pub top: f64,
}

/// One edge of each kind meeting at a vertex.
#[derive(Debug, Clone, PartialEq)]
pub struct Cross {
    pub v: Vec<Edge>,
    pub h: Vec<Edge>,
}

/// `edges_to_intersections`: the points where a vertical and a horizontal
/// edge come within `tolerance` pixels of one another, in the order they are
/// first met.
pub fn edges_to_intersections(
    edges: &[Edge],
    x_tolerance: f64,
    y_tolerance: f64,
) -> Vec<(Vertex, Cross)> {
    let v_edges: Vec<Edge> = edges
        .iter()
        .filter(|e| e.orientation == Orientation::V)
        .cloned()
        .collect();
    let h_edges: Vec<Edge> = edges
        .iter()
        .filter(|e| e.orientation == Orientation::H)
        .cloned()
        .collect();
    let mut v_sorted = v_edges.clone();
    v_sorted.sort_by(|a, b| {
        (a.x0, a.top)
            .partial_cmp(&(b.x0, b.top))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut h_sorted = h_edges.clone();
    h_sorted.sort_by(|a, b| {
        (a.top, a.x0)
            .partial_cmp(&(b.top, b.x0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut out: Vec<(Vertex, Cross)> = Vec::new();
    for v in &v_sorted {
        for h in &h_sorted {
            if v.top <= h.top + y_tolerance
                && v.bottom >= h.top - y_tolerance
                && v.x0 >= h.x0 - x_tolerance
                && v.x0 <= h.x1 + x_tolerance
            {
                let vertex = Vertex {
                    x: v.x0,
                    top: h.top,
                };
                match out.iter_mut().find(|(k, _)| *k == vertex) {
                    Some((_, cross)) => {
                        cross.v.push(v.clone());
                        cross.h.push(h.clone());
                    }
                    None => out.push((
                        vertex,
                        Cross {
                            v: vec![v.clone()],
                            h: vec![h.clone()],
                        },
                    )),
                }
            }
        }
    }
    out
}

/// `snap_edges`: snap the vertical edges on `x0` and the horizontal ones on
/// `top`, verticals first.
pub fn snap_edges(edges: &[Edge], x_tolerance: f64, y_tolerance: f64) -> Vec<Edge> {
    let mut v: Vec<Edge> = Vec::new();
    let mut h: Vec<Edge> = Vec::new();
    for e in edges {
        match e.orientation {
            Orientation::V => v.push(e.clone()),
            Orientation::H => h.push(e.clone()),
        }
    }
    let mut snapped = snap_objects(&v, Attr::X0, x_tolerance);
    snapped.extend(snap_objects(&h, Attr::Top, y_tolerance));
    snapped
}

/// The group `merge_edges` clusters edges into: their orientation plus the
/// coordinate that makes them lie on the same infinite line.
fn group_key(e: &Edge) -> (u8, f64) {
    match e.orientation {
        Orientation::H => (0, e.top),
        Orientation::V => (1, e.x0),
    }
}

/// `merge_edges`: snap the edges, then join the ones lying on the same line.
pub fn merge_edges(
    edges: &[Edge],
    snap_x_tolerance: f64,
    snap_y_tolerance: f64,
    join_x_tolerance: f64,
    join_y_tolerance: f64,
) -> Vec<Edge> {
    let mut edges = if snap_x_tolerance > 0.0 || snap_y_tolerance > 0.0 {
        snap_edges(edges, snap_x_tolerance, snap_y_tolerance)
    } else {
        edges.to_vec()
    };
    edges.sort_by(|a, b| {
        group_key(a)
            .partial_cmp(&group_key(b))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut out: Vec<Edge> = Vec::new();
    let mut i = 0;
    while i < edges.len() {
        let key = group_key(&edges[i]);
        let mut j = i + 1;
        while j < edges.len() && group_key(&edges[j]) == key {
            j += 1;
        }
        let orientation = match key.0 {
            0 => Orientation::H,
            _ => Orientation::V,
        };
        let tolerance = if orientation == Orientation::H {
            join_x_tolerance
        } else {
            join_y_tolerance
        };
        out.extend(join_edge_group(&edges[i..j], orientation, tolerance));
        i = j;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h_edge(x0: f64, x1: f64) -> Edge {
        Edge {
            x0,
            x1,
            top: 0.0,
            bottom: 0.0,
            width: x1 - x0,
            height: 0.0,
            orientation: Orientation::H,
            object_type: ObjectType::Line,
            doctop: 0.0,
            y0: Some(0.0),
            y1: Some(0.0),
        }
    }

    fn h_edge_at(x0: f64, x1: f64, top: f64) -> Edge {
        Edge {
            top,
            bottom: top,
            doctop: top,
            ..h_edge(x0, x1)
        }
    }

    fn v_edge(top: f64, bottom: f64) -> Edge {
        Edge {
            x0: 0.0,
            x1: 0.0,
            top,
            bottom,
            width: 0.0,
            height: bottom - top,
            orientation: Orientation::V,
            object_type: ObjectType::Line,
            doctop: top,
            y0: Some(0.0),
            y1: Some(bottom - top),
        }
    }

    fn v_edge_at(x: f64, top: f64, bottom: f64) -> Edge {
        Edge {
            x0: x,
            x1: x,
            ..v_edge(top, bottom)
        }
    }

    #[test]
    fn horizontal_edges_within_tolerance_join() {
        let edges = vec![h_edge(0.0, 10.0), h_edge(12.0, 20.0)];
        let out = join_edge_group(&edges, Orientation::H, 3.0);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].x0, 0.0);
        assert_eq!(out[0].x1, 20.0);
        assert_eq!(out[0].width, 20.0);
    }

    #[test]
    fn horizontal_edges_beyond_tolerance_stay_separate() {
        let edges = vec![h_edge(0.0, 10.0), h_edge(20.0, 30.0)];
        let out = join_edge_group(&edges, Orientation::H, 3.0);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].x1, 10.0);
        assert_eq!(out[1].x0, 20.0);
    }

    #[test]
    fn tolerance_boundary_is_inclusive() {
        // A gap of exactly `tolerance` still joins: the comparison is `<=`.
        let edges = vec![h_edge(0.0, 10.0), h_edge(13.0, 20.0)];
        let out = join_edge_group(&edges, Orientation::H, 3.0);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].x1, 20.0);
    }

    #[test]
    fn vertical_edges_join_by_top_bottom() {
        let edges = vec![v_edge(0.0, 10.0), v_edge(12.0, 20.0)];
        let out = join_edge_group(&edges, Orientation::V, 3.0);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].top, 0.0);
        assert_eq!(out[0].bottom, 20.0);
        assert_eq!(out[0].height, 20.0);
    }

    #[test]
    fn overlapping_edge_does_not_shrink_the_joined_one() {
        // The second edge ends inside the first: it joins without extending.
        let edges = vec![h_edge(0.0, 20.0), h_edge(5.0, 10.0)];
        let out = join_edge_group(&edges, Orientation::H, 3.0);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].x1, 20.0);
    }

    #[test]
    fn sorting_is_stable_by_min_prop() {
        // Unsorted input: the join walks them left to right.
        let edges = vec![h_edge(12.0, 20.0), h_edge(0.0, 10.0)];
        let out = join_edge_group(&edges, Orientation::H, 3.0);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].x0, 0.0);
        assert_eq!(out[0].x1, 20.0);
    }

    #[test]
    fn resize_object_moves_one_coordinate() {
        let e = Edge {
            x0: 2.0,
            x1: 10.0,
            top: 5.0,
            bottom: 8.0,
            width: 8.0,
            height: 3.0,
            orientation: Orientation::H,
            object_type: ObjectType::Line,
            doctop: 700.0,
            y0: Some(100.0),
            y1: Some(103.0),
        };
        let r = resize_object(&e, EdgeKey::X1, 15.0);
        assert_eq!(r.x1, 15.0);
        assert_eq!(r.width, 13.0);

        let r = resize_object(&e, EdgeKey::Top, 3.0);
        assert_eq!(r.top, 3.0);
        assert_eq!(r.height, 5.0);
        assert_eq!(r.doctop, 698.0);
        assert_eq!(r.y1, Some(105.0));

        let r = resize_object(&e, EdgeKey::Bottom, 12.0);
        assert_eq!(r.bottom, 12.0);
        assert_eq!(r.height, 7.0);
        assert_eq!(r.y0, Some(96.0));
    }

    #[test]
    fn cluster_list_chains_the_tolerance() {
        // 5 and 6 are 1 apart from each other, not from 1: the gap to the
        // previous value is what counts.
        let groups = cluster_list(&[0.0, 1.0, 5.0, 6.0, 10.0], 1.0);
        assert_eq!(groups, vec![vec![0.0, 1.0], vec![5.0, 6.0], vec![10.0]]);
    }

    #[test]
    fn cluster_list_without_tolerance_yields_singletons() {
        let groups = cluster_list(&[3.0, 1.0, 2.0], 0.0);
        assert_eq!(groups, vec![vec![1.0], vec![2.0], vec![3.0]]);
    }

    #[test]
    fn cluster_objects_keeps_the_input_order_inside_a_group() {
        let objs = vec![(10.0, "a"), (2.0, "b"), (11.0, "c")];
        let groups = cluster_objects(&objs, |o| o.0, 1.0);
        assert_eq!(
            groups,
            vec![vec![(2.0, "b")], vec![(10.0, "a"), (11.0, "c")]]
        );
    }

    #[test]
    fn move_object_shifts_horizontal_edges_only_on_x() {
        let e = h_edge(0.0, 10.0);
        let m = move_object(&e, Axis::H, 5.0);
        assert_eq!(m.x0, 5.0);
        assert_eq!(m.x1, 15.0);
        assert_eq!(m.top, 0.0);
        assert_eq!(m.bottom, 0.0);
        assert_eq!(m.doctop, 0.0);
    }

    #[test]
    fn move_object_shifts_vertical_edges_on_y_and_flips_the_pdf_ys() {
        let e = v_edge(0.0, 10.0);
        let m = move_object(&e, Axis::V, 4.0);
        assert_eq!(m.top, 4.0);
        assert_eq!(m.bottom, 14.0);
        assert_eq!(m.height, 10.0);
        assert_eq!(m.doctop, 4.0);
        assert_eq!(m.y0, Some(-4.0));
        assert_eq!(m.y1, Some(6.0));
    }

    #[test]
    fn snap_objects_moves_each_edge_to_the_cluster_average() {
        let edges = vec![h_edge(0.0, 1.0), h_edge(2.0, 3.0), h_edge(100.0, 101.0)];
        let out = snap_objects(&edges, Attr::X0, 3.0);
        // Both x0 land on the average of 0 and 2; the lone edge stays put.
        assert_eq!(out[0].x0, 1.0);
        assert_eq!(out[1].x0, 1.0);
        assert_eq!(out[2].x0, 100.0);
        // Snapping on x leaves the vertical extent alone.
        assert_eq!(out[0].top, 0.0);
    }

    #[test]
    fn snap_edges_returns_verticals_before_horizontals() {
        let edges = vec![h_edge(0.0, 10.0), v_edge(0.0, 10.0)];
        let out = snap_edges(&edges, 3.0, 3.0);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].orientation, Orientation::V);
        assert_eq!(out[1].orientation, Orientation::H);
    }

    #[test]
    fn merge_edges_joins_only_inside_a_group() {
        // Two horizontal lines on different tops, each made of two segments.
        let edges = vec![
            h_edge(0.0, 10.0),
            h_edge(12.0, 20.0),
            Edge {
                top: 50.0,
                ..h_edge(0.0, 10.0)
            },
            Edge {
                top: 50.0,
                ..h_edge(12.0, 20.0)
            },
        ];
        let out = merge_edges(&edges, 0.0, 0.0, 3.0, 3.0);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].x1, 20.0);
        assert_eq!(out[1].x1, 20.0);
        assert_eq!(out[0].top, 0.0);
        assert_eq!(out[1].top, 50.0);
    }

    #[test]
    fn filter_edges_measures_length_along_the_own_axis() {
        // A vertical edge is measured by its height, a horizontal one by its
        // width, so the short vertical survives a 5pt floor.
        let edges = vec![v_edge(0.0, 10.0), h_edge_at(0.0, 2.0, 0.0)];
        let out = filter_edges(&edges, None, None, 5.0);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].orientation, Orientation::V);
    }

    #[test]
    fn filter_edges_keeps_only_the_requested_object_type() {
        let mut rect = h_edge(0.0, 10.0);
        rect.object_type = ObjectType::RectEdge;
        let edges = vec![rect, h_edge(0.0, 10.0)];
        let out = filter_edges(&edges, None, Some(ObjectType::Line), 1.0);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].object_type, ObjectType::Line);
    }

    #[test]
    fn edges_to_intersections_reports_one_vertex_per_crossing() {
        // One vertical crossing two horizontals: two vertices, each holding
        // both horizontals.
        let v = v_edge_at(50.0, 0.0, 100.0);
        let h1 = h_edge_at(0.0, 100.0, 10.0);
        let h2 = h_edge_at(0.0, 100.0, 90.0);
        let out = edges_to_intersections(&[v.clone(), h1.clone(), h2.clone()], 1.0, 1.0);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].0, Vertex { x: 50.0, top: 10.0 });
        assert_eq!(out[0].1.h.len(), 1);
        assert_eq!(out[1].0, Vertex { x: 50.0, top: 90.0 });
    }

    #[test]
    fn edges_to_intersections_tolerates_a_miss_of_one_pixel() {
        // The vertical stops 0.5pt above the horizontal: within tolerance.
        let v = v_edge_at(50.0, 0.0, 9.5);
        let h = h_edge_at(0.0, 100.0, 10.0);
        let out = edges_to_intersections(&[v, h.clone()], 1.0, 1.0);
        assert_eq!(out.len(), 1);
        // And 1.5pt misses.
        let v = v_edge_at(50.0, 0.0, 8.5);
        let out = edges_to_intersections(&[v, h], 1.0, 1.0);
        assert_eq!(out.len(), 0);
    }

    #[test]
    fn edges_to_intersections_groups_repeated_crossings_at_one_vertex() {
        // Two verticals on the same x0 meet one horizontal: a single vertex.
        // Each crossing appends its own pair, so the horizontal is listed once
        // per vertical, exactly as the Python dict does.
        let v1 = v_edge_at(50.0, 0.0, 100.0);
        let v2 = v_edge_at(50.0, 0.0, 100.0);
        let h = h_edge_at(0.0, 100.0, 10.0);
        let out = edges_to_intersections(&[v1, v2, h], 1.0, 1.0);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].1.v.len(), 2);
        assert_eq!(out[0].1.h.len(), 2);
    }

    #[test]
    fn merge_edges_snaps_before_joining() {
        // Tops 2pt apart snap onto their average, which lands both edges in
        // the same group; only then can they join.
        let edges = vec![h_edge_at(0.0, 10.0, 0.0), h_edge_at(12.0, 20.0, 2.0)];
        let out = merge_edges(&edges, 3.0, 3.0, 3.0, 3.0);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].top, 1.0);
        assert_eq!(out[0].x0, 0.0);
        assert_eq!(out[0].x1, 20.0);
    }
}
