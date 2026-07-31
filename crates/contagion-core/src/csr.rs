//! Compressed sparse row adjacency.
//!
//! The contact network is built once and then read every tick for the rest of
//! the run, so the layout is chosen entirely for read performance. A
//! `Vec<Vec<u32>>` would put every agent's neighbour list in a separate heap
//! allocation; walking one costs a pointer chase to a cold cache line before a
//! single neighbour is read, and the transmission loop does nothing but walk
//! neighbour lists. CSR flattens all of them into one contiguous `targets`
//! array indexed by a `offsets` array, so a traversal is a linear scan over
//! memory the prefetcher can see coming.
//!
//! The structure is immutable after construction. Interventions never rewire
//! the graph — they attenuate layer weights or mark agents as isolated, both of
//! which are cheap array writes. That is what allows the adjacency to be built
//! once and shared.

/// An immutable undirected graph in compressed sparse row form.
///
/// Each undirected edge appears twice in `targets`, once in each endpoint's
/// row. Rows are sorted ascending, which makes [`Csr::has_edge`] a binary
/// search and gives the structure a canonical form that tests can compare.
#[derive(Clone, Debug, Default)]
pub struct Csr {
    /// Row boundaries; length `node_count + 1`, monotonically non-decreasing.
    offsets: Vec<u32>,
    /// Concatenated neighbour lists.
    targets: Vec<u32>,
}

impl Csr {
    /// Builds a graph with `nodes` vertices and no edges.
    pub fn empty(nodes: usize) -> Self {
        Csr {
            offsets: vec![0; nodes + 1],
            targets: Vec::new(),
        }
    }

    /// Builds a graph from an undirected edge list.
    ///
    /// Self-loops are dropped and duplicate edges are collapsed. Both are
    /// routine outputs of the generators — preferential attachment can select
    /// the same target twice, and the configuration model pairs stubs blind —
    /// so the alternative to collapsing them here is a graph whose realised
    /// degree distribution silently differs from the one that was requested.
    /// The erasure is reported by comparing [`Csr::edge_count`] against the
    /// input length where it matters.
    pub fn from_edges(nodes: usize, edges: &[(u32, u32)]) -> Self {
        debug_assert!(nodes <= u32::MAX as usize);

        // Canonicalise to (low, high), drop self-loops, then sort and dedup so
        // that each undirected edge is counted exactly once.
        let mut canonical: Vec<(u32, u32)> = edges
            .iter()
            .filter(|(a, b)| a != b)
            .map(|&(a, b)| if a < b { (a, b) } else { (b, a) })
            .collect();
        canonical.sort_unstable();
        canonical.dedup();

        debug_assert!(
            canonical.iter().all(|&(_, b)| (b as usize) < nodes),
            "edge endpoint out of range"
        );

        let mut offsets = vec![0u32; nodes + 1];
        for &(a, b) in &canonical {
            offsets[a as usize + 1] += 1;
            offsets[b as usize + 1] += 1;
        }
        for i in 0..nodes {
            offsets[i + 1] += offsets[i];
        }

        let mut targets = vec![0u32; offsets[nodes] as usize];
        let mut cursor = offsets.clone();
        for &(a, b) in &canonical {
            targets[cursor[a as usize] as usize] = b;
            cursor[a as usize] += 1;
            targets[cursor[b as usize] as usize] = a;
            cursor[b as usize] += 1;
        }

        // Rows are filled in edge order, not sorted order; sort each one so the
        // representation is canonical and searchable.
        let mut csr = Csr { offsets, targets };
        for i in 0..nodes {
            let (start, end) = csr.row_bounds(i as u32);
            csr.targets[start..end].sort_unstable();
        }
        csr
    }

    #[inline]
    fn row_bounds(&self, node: u32) -> (usize, usize) {
        let start = self.offsets[node as usize] as usize;
        let end = self.offsets[node as usize + 1] as usize;
        (start, end)
    }

    /// Number of vertices.
    #[inline]
    pub fn node_count(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Number of undirected edges.
    #[inline]
    pub fn edge_count(&self) -> usize {
        self.targets.len() / 2
    }

    /// Neighbours of `node`, ascending. Contiguous in memory.
    #[inline]
    pub fn neighbors(&self, node: u32) -> &[u32] {
        let (start, end) = self.row_bounds(node);
        &self.targets[start..end]
    }

    /// Degree of `node`.
    #[inline]
    pub fn degree(&self, node: u32) -> u32 {
        self.offsets[node as usize + 1] - self.offsets[node as usize]
    }

    /// Whether `a` and `b` are adjacent. `O(log d)`.
    pub fn has_edge(&self, a: u32, b: u32) -> bool {
        self.neighbors(a).binary_search(&b).is_ok()
    }

    /// Degrees of every vertex, in index order.
    pub fn degrees(&self) -> Vec<u32> {
        (0..self.node_count() as u32)
            .map(|i| self.degree(i))
            .collect()
    }

    /// First and second moments of the degree distribution, `(⟨k⟩, ⟨k²⟩)`.
    ///
    /// The epidemic threshold on a configuration-model network is set by the
    /// ratio of these two, not by the mean alone — which is the formal statement
    /// of why network shape matters and the subject of validation test 2.
    pub fn degree_moments(&self) -> (f64, f64) {
        let n = self.node_count();
        if n == 0 {
            return (0.0, 0.0);
        }
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for i in 0..n as u32 {
            let k = self.degree(i) as f64;
            sum += k;
            sum_sq += k * k;
        }
        (sum / n as f64, sum_sq / n as f64)
    }

    /// Mean degree `⟨k⟩`.
    pub fn mean_degree(&self) -> f64 {
        self.degree_moments().0
    }

    /// Mean excess degree, `(⟨k²⟩ − ⟨k⟩) / ⟨k⟩`.
    ///
    /// The expected number of *further* edges reachable by following a random
    /// edge. This, not `⟨k⟩`, is the branching factor of an epidemic on a
    /// network: arriving along an edge biases you towards high-degree vertices.
    pub fn mean_excess_degree(&self) -> f64 {
        let (k, k2) = self.degree_moments();
        if k == 0.0 { 0.0 } else { (k2 - k) / k }
    }

    /// Average local clustering coefficient.
    ///
    /// For each vertex of degree ≥ 2, the fraction of its neighbour pairs that
    /// are themselves adjacent, averaged over vertices. Vertices of degree < 2
    /// contribute zero, following the Watts–Strogatz convention.
    ///
    /// Uses a neighbour-marking pass rather than pairwise `has_edge` queries,
    /// giving `O(Σ_u Σ_{v ∈ N(u)} d(v))` instead of an `O(d² log d)` term that
    /// would be painful on hub-dominated graphs.
    pub fn average_clustering(&self) -> f64 {
        let n = self.node_count();
        if n == 0 {
            return 0.0;
        }
        let mut marked = vec![false; n];
        let mut total = 0.0;
        for u in 0..n as u32 {
            let neighbours = self.neighbors(u);
            let d = neighbours.len();
            if d < 2 {
                continue;
            }
            for &v in neighbours {
                marked[v as usize] = true;
            }
            let mut links = 0usize;
            for &v in neighbours {
                links += self
                    .neighbors(v)
                    .iter()
                    .filter(|&&w| marked[w as usize])
                    .count();
            }
            for &v in neighbours {
                marked[v as usize] = false;
            }
            // `links` counts each triangle edge from both ends.
            total += links as f64 / (d * (d - 1)) as f64;
        }
        total / n as f64
    }

    /// Mean shortest-path length, estimated by breadth-first search from
    /// `sources` evenly spaced starting vertices.
    ///
    /// Exact all-pairs BFS is `O(nm)` and unnecessary: the quantity is a smooth
    /// average and a few hundred sources pin it down well past the precision the
    /// Watts–Strogatz crossover needs. Unreachable pairs are excluded, so on a
    /// disconnected graph this is the mean over the reachable set.
    pub fn average_path_length_sampled(&self, sources: usize) -> f64 {
        let n = self.node_count();
        if n < 2 || sources == 0 {
            return 0.0;
        }
        let sources = sources.min(n);
        let stride = (n / sources).max(1);

        let mut depth = vec![u32::MAX; n];
        let mut queue: Vec<u32> = Vec::with_capacity(n);
        let mut total = 0.0f64;
        let mut pairs = 0u64;

        for s in (0..n).step_by(stride).take(sources) {
            depth.fill(u32::MAX);
            queue.clear();
            depth[s] = 0;
            queue.push(s as u32);
            let mut head = 0usize;
            while head < queue.len() {
                let u = queue[head];
                head += 1;
                let du = depth[u as usize];
                for &v in self.neighbors(u) {
                    if depth[v as usize] == u32::MAX {
                        depth[v as usize] = du + 1;
                        total += (du + 1) as f64;
                        pairs += 1;
                        queue.push(v);
                    }
                }
            }
        }

        if pairs == 0 {
            0.0
        } else {
            total / pairs as f64
        }
    }

    /// Sizes of the connected components, descending.
    pub fn component_sizes(&self) -> Vec<usize> {
        let n = self.node_count();
        let mut seen = vec![false; n];
        let mut queue: Vec<u32> = Vec::new();
        let mut sizes = Vec::new();
        for s in 0..n {
            if seen[s] {
                continue;
            }
            seen[s] = true;
            queue.clear();
            queue.push(s as u32);
            let mut head = 0usize;
            while head < queue.len() {
                let u = queue[head];
                head += 1;
                for &v in self.neighbors(u) {
                    if !seen[v as usize] {
                        seen[v as usize] = true;
                        queue.push(v);
                    }
                }
            }
            sizes.push(queue.len());
        }
        sizes.sort_unstable_by(|a, b| b.cmp(a));
        sizes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_graph_has_no_edges() {
        let g = Csr::empty(10);
        assert_eq!(g.node_count(), 10);
        assert_eq!(g.edge_count(), 0);
        assert!(g.neighbors(3).is_empty());
        assert_eq!(g.degree(3), 0);
    }

    #[test]
    fn builds_a_triangle() {
        let g = Csr::from_edges(3, &[(0, 1), (1, 2), (2, 0)]);
        assert_eq!(g.edge_count(), 3);
        assert_eq!(g.neighbors(0), &[1, 2]);
        assert_eq!(g.neighbors(1), &[0, 2]);
        assert_eq!(g.neighbors(2), &[0, 1]);
        assert!((g.average_clustering() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn drops_self_loops_and_duplicates() {
        // (1,0) is the same undirected edge as (0,1); (2,2) is a self-loop.
        let g = Csr::from_edges(3, &[(0, 1), (1, 0), (0, 1), (2, 2)]);
        assert_eq!(g.edge_count(), 1);
        assert_eq!(g.degree(0), 1);
        assert_eq!(g.degree(1), 1);
        assert_eq!(g.degree(2), 0);
    }

    #[test]
    fn rows_are_sorted_and_searchable() {
        let g = Csr::from_edges(5, &[(4, 0), (2, 0), (3, 0), (1, 0)]);
        assert_eq!(g.neighbors(0), &[1, 2, 3, 4]);
        assert!(g.has_edge(0, 3));
        assert!(g.has_edge(3, 0));
        assert!(!g.has_edge(1, 2));
    }

    #[test]
    fn every_edge_is_symmetric() {
        let edges: Vec<(u32, u32)> = (0..200u32).map(|i| (i, (i * 7 + 3) % 200)).collect();
        let g = Csr::from_edges(200, &edges);
        for u in 0..200u32 {
            for &v in g.neighbors(u) {
                assert!(g.has_edge(v, u), "edge {u}->{v} not mirrored");
            }
        }
    }

    #[test]
    fn degree_moments_on_a_known_graph() {
        // Star: centre has degree 4, four leaves have degree 1.
        let g = Csr::from_edges(5, &[(0, 1), (0, 2), (0, 3), (0, 4)]);
        let (k, k2) = g.degree_moments();
        assert!((k - 8.0 / 5.0).abs() < 1e-12);
        assert!((k2 - (16.0 + 4.0) / 5.0).abs() < 1e-12);
        // (⟨k²⟩ − ⟨k⟩)/⟨k⟩ = (4 − 1.6)/1.6 = 1.5
        assert!((g.mean_excess_degree() - 1.5).abs() < 1e-12);
    }

    #[test]
    fn path_length_on_a_path_graph() {
        // 0—1—2—3—4: mean distance from vertex 0 is (1+2+3+4)/4 = 2.5
        let g = Csr::from_edges(5, &[(0, 1), (1, 2), (2, 3), (3, 4)]);
        let all = g.average_path_length_sampled(5);
        // Mean over all ordered reachable pairs of a 5-path is 2.0.
        assert!((all - 2.0).abs() < 1e-12, "got {all}");
    }

    #[test]
    fn components_are_counted() {
        let g = Csr::from_edges(6, &[(0, 1), (1, 2), (3, 4)]);
        assert_eq!(g.component_sizes(), vec![3, 2, 1]);
    }
}
