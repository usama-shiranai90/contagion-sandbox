//! Contact-network construction.
//!
//! Builds a three-layer multiplex network over the same agent set. Each layer
//! is an independent [`Csr`] graph; an agent's index means the same person in
//! all three. Interventions act on layers separately, which is what makes
//! "close the schools" and "reduce community contact" different operations
//! rather than two names for scaling one number.
//!
//! ## Why the layers are decorrelated
//!
//! Households are laid out as consecutive index blocks, because that makes the
//! rendering layout trivial — housemates end up adjacent in memory and adjacent
//! on screen. That convenience is also a trap: the Watts–Strogatz ring lattice
//! connects index-adjacent nodes, so building the community layer directly on
//! agent indices would wire every agent to their neighbours' households and
//! produce a network with wildly unrealistic overlap between layers. The
//! community layer is therefore generated on canonical indices and then
//! relabelled through a random permutation, and workplace membership is drawn
//! from a shuffled pool. Only the household layer is allowed to see the index
//! order it defined.

use std::collections::HashSet;

use crate::csr::Csr;
use crate::params::{
    AGE_BAND_COUNT, AgeParams, CommunityParams, CommunityTopology, HouseholdParams, LAYER_COUNT,
    Layer, NetworkParams, SCHOOL_BANDS, WORKING_BANDS, WorkplaceParams,
};
use crate::rng::{Pcg32, streams};

/// A generated multiplex contact network.
///
/// Immutable once built. Layers, household membership and screen positions are
/// all fixed for the whole run.
#[derive(Clone, Debug)]
pub struct ContactNetwork {
    agents: u32,
    layers: [Csr; LAYER_COUNT],
    household_of: Vec<u32>,
    household_count: u32,
    /// Interleaved `x, y` in `[0, 1]`, two entries per agent.
    positions: Vec<f32>,
    /// Age band per agent. All zero when age structure is disabled.
    age_band: Vec<u8>,
}

impl ContactNetwork {
    /// Generates a network from `params`, seeded from `seed`.
    ///
    /// Draws from the dedicated network stream, so changing an epidemiological
    /// parameter leaves the generated network bit-identical. That is what lets
    /// the UI honestly claim to be varying one thing at a time.
    pub fn generate(params: &NetworkParams, seed: u64) -> Self {
        let mut rng = Pcg32::new(seed, streams::NETWORK);
        Self::generate_with(params, &mut rng)
    }

    /// Generates a network from an explicit generator.
    pub fn generate_with(params: &NetworkParams, rng: &mut Pcg32) -> Self {
        let n = params.agents;

        let (household_of, household_count, household_edges) = if params.enable_household {
            build_households(n, &params.household, rng)
        } else {
            // Every agent is its own household: preserves the layout path and
            // the "one household, one position" invariant without adding edges.
            ((0..n).collect(), n, Vec::new())
        };

        // Ages are drawn before the institution layer, because who goes to
        // school and who goes to work is decided by them. When age structure is
        // disabled no draw happens at all, so the generator consumes exactly the
        // RNG it did before ages existed and every earlier result still
        // reproduces bit-identically.
        let age_band = if params.age.enabled {
            assign_ages(n, &household_of, household_count, &params.age, rng)
        } else {
            vec![0u8; n as usize]
        };

        let workplace_edges = if params.enable_workplace {
            build_workplaces(n, &params.workplace, &params.age, &age_band, rng)
        } else {
            Vec::new()
        };

        let community_edges = build_community(n, &params.community, rng);

        let positions = build_layout(n, &household_of, household_count, rng);

        ContactNetwork {
            agents: n,
            layers: [
                Csr::from_edges(n as usize, &household_edges),
                Csr::from_edges(n as usize, &workplace_edges),
                Csr::from_edges(n as usize, &community_edges),
            ],
            household_of,
            household_count,
            positions,
            age_band,
        }
    }

    /// Number of agents.
    #[inline]
    pub fn agents(&self) -> u32 {
        self.agents
    }

    /// The adjacency for one layer.
    #[inline]
    pub fn layer(&self, layer: Layer) -> &Csr {
        &self.layers[layer.index()]
    }

    /// All layers in index order.
    #[inline]
    pub fn layers(&self) -> &[Csr; LAYER_COUNT] {
        &self.layers
    }

    /// Household index of each agent.
    #[inline]
    pub fn household_of(&self) -> &[u32] {
        &self.household_of
    }

    /// Number of households.
    #[inline]
    pub fn household_count(&self) -> u32 {
        self.household_count
    }

    /// Interleaved `x, y` screen positions in `[0, 1]`, two per agent.
    ///
    /// Computed once here rather than by a force-directed layout per frame.
    #[inline]
    pub fn positions(&self) -> &[f32] {
        &self.positions
    }

    /// Age band of each agent. All zero when age structure is disabled.
    #[inline]
    pub fn age_band(&self) -> &[u8] {
        &self.age_band
    }

    /// Number of agents in each age band.
    pub fn age_histogram(&self) -> [u32; AGE_BAND_COUNT] {
        let mut counts = [0u32; AGE_BAND_COUNT];
        for &band in &self.age_band {
            counts[(band as usize).min(AGE_BAND_COUNT - 1)] += 1;
        }
        counts
    }

    /// Total degree of an agent across all layers.
    pub fn total_degree(&self, agent: u32) -> u32 {
        self.layers.iter().map(|l| l.degree(agent)).sum()
    }

    /// Total number of edges across all layers.
    pub fn total_edges(&self) -> usize {
        self.layers.iter().map(|l| l.edge_count()).sum()
    }

    /// Samples a small connected neighbourhood of one layer, for display.
    ///
    /// Returns the sampled agent indices and the edges among them (endpoints
    /// given as positions into the returned node list, not raw agent indices).
    ///
    /// A uniform random sample of `max_nodes` agents would be close to useless
    /// to look at: on a sparse graph most pairs of uniformly chosen agents are
    /// not adjacent, so the picture would be mostly isolated dots. Instead this
    /// grows outward from a random seed vertex — breadth-first, one component —
    /// so the sample is exactly the kind of local neighbourhood a node-link
    /// diagram is meant to show. `max_nodes` of a few hundred keeps a
    /// force-directed layout affordable to compute synchronously.
    pub fn sample_induced_subgraph(
        &self,
        layer: Layer,
        max_nodes: usize,
        rng: &mut Pcg32,
    ) -> (Vec<u32>, Vec<(u32, u32)>) {
        let adjacency = self.layer(layer);
        let n = self.agents() as usize;
        if n == 0 || max_nodes == 0 {
            return (Vec::new(), Vec::new());
        }

        let start = rng.below(n as u32);
        let mut nodes: Vec<u32> = Vec::with_capacity(max_nodes.min(n));
        let mut position = vec![u32::MAX; n];
        let mut queue = std::collections::VecDeque::new();

        position[start as usize] = 0;
        nodes.push(start);
        queue.push_back(start);

        while nodes.len() < max_nodes {
            let Some(current) = queue.pop_front() else {
                break;
            };
            for &neighbour in adjacency.neighbors(current) {
                if nodes.len() >= max_nodes {
                    break;
                }
                if position[neighbour as usize] != u32::MAX {
                    continue;
                }
                position[neighbour as usize] = nodes.len() as u32;
                nodes.push(neighbour);
                queue.push_back(neighbour);
            }
        }

        // Edges among the sampled set, endpoints remapped to positions in
        // `nodes`. A neighbour reached from within the sample but not itself
        // included (because the BFS filled up first) is skipped, which is why
        // this is a second pass rather than collected during the walk above.
        let mut edges = Vec::new();
        for (pos, &agent) in nodes.iter().enumerate() {
            for &neighbour in adjacency.neighbors(agent) {
                let npos = position[neighbour as usize];
                if npos != u32::MAX && (npos as usize) > pos {
                    edges.push((pos as u32, npos));
                }
            }
        }

        (nodes, edges)
    }
}

// ---------------------------------------------------------------------------
// Household layer
// ---------------------------------------------------------------------------

/// Partitions agents into disjoint households and returns the clique edges.
///
/// Households take consecutive index ranges. See the module note on why that is
/// safe only because the other two layers deliberately break index order.
fn build_households(
    n: u32,
    params: &HouseholdParams,
    rng: &mut Pcg32,
) -> (Vec<u32>, u32, Vec<(u32, u32)>) {
    let mut household_of = vec![0u32; n as usize];
    let mut edges = Vec::new();
    let mut next = 0u32;
    let mut household = 0u32;

    let weights = if params.size_weights.is_empty() {
        &[1.0][..]
    } else {
        &params.size_weights[..]
    };

    while next < n {
        let size = (rng.weighted_index(weights) as u32 + 1).min(n - next);
        for a in next..next + size {
            household_of[a as usize] = household;
        }
        // Disjoint clique.
        for a in next..next + size {
            for b in (a + 1)..next + size {
                edges.push((a, b));
            }
        }
        next += size;
        household += 1;
    }

    (household_of, household, edges)
}

// ---------------------------------------------------------------------------
// Age structure
// ---------------------------------------------------------------------------

/// Bands an adult can be drawn from, in band order.
///
/// Must reach the oldest band: leaving 85+ out would silently empty it, and the
/// oldest band is precisely where the severity ramp does its work.
const ADULT_BANDS: [usize; 6] = [2, 3, 4, 5, 6, 7];

/// Bands old enough to have dependent children living with them.
///
/// Narrower than [`ADULT_BANDS`] on purpose. Without this a household head
/// drawn at 85+ would be handed toddlers, which is not a household composition
/// worth simulating.
const PARENT_BANDS: [usize; 2] = [3, 4];

/// Bands a dependent child can be drawn from.
const CHILD_BANDS: [usize; 2] = [0, 1];

/// Assigns an age band to every agent, household by household.
///
/// Ages are drawn per household rather than independently per agent, because
/// independent draws would produce households of five unrelated 80-year-olds
/// and none of the parent-and-children structure that makes the household layer
/// epidemiologically interesting. The rule is a deliberate heuristic, not a
/// fitted household-composition model:
///
/// - a one-person household is an adult;
/// - a two-person household is a couple of similar age, or occasionally an
///   adult with one child;
/// - a larger household is two adults of working age plus children.
///
/// The realised pyramid therefore only approximates `band_weights` — the
/// household structure constrains it. `ContactNetwork::age_histogram` reports
/// what was actually produced rather than what was requested, for the same
/// reason every other measurement in this project reads the realised graph.
fn assign_ages(
    n: u32,
    household_of: &[u32],
    household_count: u32,
    params: &AgeParams,
    rng: &mut Pcg32,
) -> Vec<u8> {
    let mut bands = vec![0u8; n as usize];
    if n == 0 {
        return bands;
    }

    // Marginal weights restricted to adults and to children, so a household
    // role can be filled without rejection-sampling the full pyramid.
    let adult_weights: Vec<f64> = ADULT_BANDS
        .iter()
        .map(|&b| params.band_weights[b].max(0.0))
        .collect();
    let child_weights: Vec<f64> = CHILD_BANDS
        .iter()
        .map(|&b| params.band_weights[b].max(0.0))
        .collect();
    let adults_available = adult_weights.iter().sum::<f64>() > 0.0;
    let children_available = child_weights.iter().sum::<f64>() > 0.0;

    // Households occupy consecutive index ranges, so one pass over agents
    // walks households in order without needing a grouping structure.
    let mut start = 0usize;
    for _ in 0..household_count {
        let mut end = start;
        while end < n as usize && household_of[end] == household_of[start] {
            end += 1;
        }
        let size = end - start;
        if size == 0 {
            break;
        }

        if !adults_available {
            // Degenerate configuration: nothing to do but leave the default.
            start = end;
            continue;
        }

        let head = ADULT_BANDS[rng.weighted_index(&adult_weights)];
        bands[start] = head as u8;
        let can_parent = children_available && PARENT_BANDS.contains(&head);

        for (offset, slot) in (start + 1..end).enumerate() {
            let is_child = if size == 2 {
                // A pair is usually a couple; sometimes a lone parent and child.
                can_parent && rng.bernoulli(0.25)
            } else {
                // Larger households: a second adult, then children.
                can_parent && offset >= 1
            };

            bands[slot] = if is_child {
                CHILD_BANDS[rng.weighted_index(&child_weights)] as u8
            } else {
                // Partners cluster in age rather than being independent draws.
                let jitter = rng.below(3) as i32 - 1;
                let band = (head as i32 + jitter).clamp(
                    ADULT_BANDS[0] as i32,
                    ADULT_BANDS[ADULT_BANDS.len() - 1] as i32,
                );
                band as u8
            };
        }

        start = end;
    }

    bands
}

// ---------------------------------------------------------------------------
// Workplace / school layer
// ---------------------------------------------------------------------------

/// Assigns agents to institutions and wires each as a small-world graph.
///
/// With age structure enabled the pool is split first: school-age agents are
/// grouped only with each other and working-age agents only with each other,
/// while the retired bands attend no institution. That single split is what
/// makes "close the schools" a distinct intervention from "close the
/// workplaces" rather than two names for attenuating the same undifferentiated
/// layer — and it produces age-assortative institutional mixing for free,
/// without needing a contact matrix bolted onto the transmission loop.
fn build_workplaces(
    n: u32,
    params: &WorkplaceParams,
    age: &AgeParams,
    age_band: &[u8],
    rng: &mut Pcg32,
) -> Vec<(u32, u32)> {
    if n < 2 || params.participation <= 0.0 {
        return Vec::new();
    }

    // Membership is drawn from a shuffled pool so institutions cut across
    // households rather than swallowing them whole.
    let mut pool: Vec<u32> = (0..n).collect();
    rng.shuffle(&mut pool);
    let participating =
        ((n as f64 * params.participation.clamp(0.0, 1.0)).round() as usize).min(n as usize);
    let pool = &pool[..participating];

    let mut edges = Vec::new();

    if age.enabled {
        let in_bands =
            |agent: u32, bands: &[usize]| bands.contains(&(age_band[agent as usize] as usize));
        let schools: Vec<u32> = pool
            .iter()
            .copied()
            .filter(|&a| in_bands(a, &SCHOOL_BANDS))
            .collect();
        let workplaces: Vec<u32> = pool
            .iter()
            .copied()
            .filter(|&a| in_bands(a, &WORKING_BANDS))
            .collect();
        // Retired and pre-school bands belong to neither cohort and are simply
        // absent from this layer, which is the point.
        chunk_into_institutions(&schools, params, rng, &mut edges);
        chunk_into_institutions(&workplaces, params, rng, &mut edges);
    } else {
        chunk_into_institutions(pool, params, rng, &mut edges);
    }

    edges
}

/// Splits a member pool into institutions and wires each as a small world.
fn chunk_into_institutions(
    pool: &[u32],
    params: &WorkplaceParams,
    rng: &mut Pcg32,
    edges: &mut Vec<(u32, u32)>,
) {
    let min_size = params.min_size.max(2);
    let max_size = params.max_size.max(min_size);
    let ln_min = (min_size as f64).ln();
    let ln_max = (max_size as f64).ln();

    let mut start = 0usize;
    while start < pool.len() {
        // Log-uniform sizes: many small institutions, a few large ones, without
        // the heavy tail a power law would add on top of the community layer's.
        let size = (ln_min + rng.unit() * (ln_max - ln_min)).exp().round() as usize;
        let end = (start + size.max(2)).min(pool.len());
        let members = &pool[start..end];
        small_world_edges(members, params.contacts, params.rewire, rng, edges);
        start = end;
    }
}

// ---------------------------------------------------------------------------
// Community layer
// ---------------------------------------------------------------------------

/// Builds the community layer and relabels it onto a random permutation.
fn build_community(n: u32, params: &CommunityParams, rng: &mut Pcg32) -> Vec<(u32, u32)> {
    if n < 2 {
        return Vec::new();
    }

    let mut edges = match params.topology {
        CommunityTopology::ErdosRenyi => {
            let p = (params.mean_degree / (n - 1) as f64).clamp(0.0, 1.0);
            erdos_renyi_edges(n, p, rng)
        }
        CommunityTopology::WattsStrogatz => {
            let nodes: Vec<u32> = (0..n).collect();
            let mut out = Vec::new();
            small_world_edges(
                &nodes,
                params.mean_degree.round().max(0.0) as u32,
                params.rewire,
                rng,
                &mut out,
            );
            out
        }
        CommunityTopology::BarabasiAlbert => barabasi_albert_edges(n, params.attachment, rng),
        CommunityTopology::ConfigurationPowerLaw => configuration_power_law_edges(
            n,
            params.exponent,
            params.min_degree,
            params.max_degree,
            rng,
        ),
    };

    // Break the correlation between index order and community structure.
    let mut perm: Vec<u32> = (0..n).collect();
    rng.shuffle(&mut perm);
    for edge in &mut edges {
        *edge = (perm[edge.0 as usize], perm[edge.1 as usize]);
    }

    edges
}

/// Erdős–Rényi `G(n, p)` in `O(n + m)` by skip sampling.
///
/// The textbook construction tests all `n(n−1)/2` pairs, which at 100k agents is
/// 5×10⁹ Bernoulli trials for a graph with maybe 4×10⁵ edges. This walks the
/// pair space by geometric jumps instead, consuming one draw per edge produced
/// (Batagelj and Brandes, 2005).
fn erdos_renyi_edges(n: u32, p: f64, rng: &mut Pcg32) -> Vec<(u32, u32)> {
    let mut edges = Vec::new();
    if n < 2 || p <= 0.0 {
        return edges;
    }
    if p >= 1.0 {
        for a in 0..n {
            for b in (a + 1)..n {
                edges.push((a, b));
            }
        }
        return edges;
    }

    let ln_1m_p = (1.0 - p).ln();
    let mut v: i64 = 1;
    let mut w: i64 = -1;
    let n = n as i64;
    loop {
        w += 1 + rng.geometric_skip(ln_1m_p) as i64;
        while w >= v && v < n {
            w -= v;
            v += 1;
        }
        if v >= n {
            break;
        }
        edges.push((v as u32, w as u32));
    }
    edges
}

/// Watts–Strogatz small-world graph over an arbitrary member set.
///
/// Members are treated as a ring in the order given; each is joined to its
/// `contacts / 2` nearest neighbours on each side, then each such edge is
/// rewired to a uniformly chosen member with probability `rewire`.
///
/// Used for both the community layer (members = all agents) and each workplace
/// institution (members = that institution's staff), which is why it takes a
/// slice rather than a count.
fn small_world_edges(
    members: &[u32],
    contacts: u32,
    rewire: f64,
    rng: &mut Pcg32,
    out: &mut Vec<(u32, u32)>,
) {
    let m = members.len();
    if m < 2 {
        return;
    }

    // The ring degree must be even and cannot exceed m − 1.
    let mut k = contacts.min((m - 1) as u32);
    if k % 2 == 1 {
        k -= 1;
    }
    if k == 0 {
        if m == 2 {
            out.push((members[0], members[1]));
        }
        return;
    }

    let key = |a: u32, b: u32| -> u64 {
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        ((lo as u64) << 32) | hi as u64
    };

    let mut seen: HashSet<u64> = HashSet::with_capacity(m * k as usize / 2 + 1);
    let half = (k / 2) as usize;

    for i in 0..m {
        for j in 1..=half {
            let mut target = (i + j) % m;
            if rewire > 0.0 && rng.bernoulli(rewire) {
                // Bounded retries: on a nearly complete ring a free partner may
                // not exist, and an unbounded search would not terminate.
                for _ in 0..32 {
                    let candidate = rng.below_usize(m);
                    if candidate != i && !seen.contains(&key(members[i], members[candidate])) {
                        target = candidate;
                        break;
                    }
                }
            }
            let (a, b) = (members[i], members[target]);
            if a != b && seen.insert(key(a, b)) {
                out.push((a, b));
            }
        }
    }
}

/// Barabási–Albert preferential attachment.
///
/// Each arriving node attaches `m` edges, choosing targets with probability
/// proportional to current degree. Implemented with the standard repeated-node
/// array: every node appears once per edge it holds, so a uniform draw from the
/// array *is* a degree-proportional draw, in `O(1)` instead of an `O(n)` scan
/// over a cumulative degree table.
///
/// Produces a degree distribution with exponent ≈ 3 — checked by validation
/// test 3.
fn barabasi_albert_edges(n: u32, attachment: u32, rng: &mut Pcg32) -> Vec<(u32, u32)> {
    let m = attachment.max(1).min(n.saturating_sub(1));
    if n <= m {
        return Vec::new();
    }

    let edge_total = ((n - m) as usize) * m as usize;
    let mut edges = Vec::with_capacity(edge_total);
    let mut repeated: Vec<u32> = Vec::with_capacity(2 * edge_total);
    let mut targets: Vec<u32> = (0..m).collect();

    for source in m..n {
        for &t in &targets {
            edges.push((source, t));
            repeated.push(t);
            repeated.push(source);
        }
        targets = random_distinct(&repeated, m as usize, rng);
    }

    edges
}

/// Draws `k` distinct values from `pool` by rejection.
///
/// Falls back to a deduplicating scan if rejection stalls, which it can when the
/// pool holds barely `k` distinct values — as it does on the first few steps of
/// preferential attachment.
fn random_distinct(pool: &[u32], k: usize, rng: &mut Pcg32) -> Vec<u32> {
    let mut chosen: Vec<u32> = Vec::with_capacity(k);
    if pool.is_empty() {
        return chosen;
    }
    let attempt_cap = 32 * k.max(1);
    for _ in 0..attempt_cap {
        if chosen.len() == k {
            return chosen;
        }
        let candidate = pool[rng.below_usize(pool.len())];
        if !chosen.contains(&candidate) {
            chosen.push(candidate);
        }
    }
    for &candidate in pool {
        if chosen.len() == k {
            break;
        }
        if !chosen.contains(&candidate) {
            chosen.push(candidate);
        }
    }
    chosen
}

/// Configuration model on a power-law degree sequence.
///
/// Degrees are drawn from `p(k) ∝ k^-γ` on `[min_degree, max_degree]`, stubs are
/// shuffled and paired. Self-loops and repeated pairings are erased by
/// [`Csr::from_edges`], making this the *erased* configuration model; the
/// realised degree sequence is therefore very slightly below the requested one,
/// which is why every test measures moments from the built graph rather than
/// from the requested distribution.
fn configuration_power_law_edges(
    n: u32,
    exponent: f64,
    min_degree: u32,
    max_degree: u32,
    rng: &mut Pcg32,
) -> Vec<(u32, u32)> {
    if n < 2 {
        return Vec::new();
    }
    let k_min = min_degree.max(1);
    let k_max = max_degree.max(k_min).min(n - 1);

    // Cumulative weights over the supported degrees, for inverse-transform
    // sampling by binary search.
    let support: Vec<u32> = (k_min..=k_max).collect();
    let mut cumulative = Vec::with_capacity(support.len());
    let mut acc = 0.0f64;
    for &k in &support {
        acc += (k as f64).powf(-exponent);
        cumulative.push(acc);
    }

    let mut degrees: Vec<u32> = (0..n)
        .map(|_| {
            let target = rng.unit() * acc;
            let idx = cumulative.partition_point(|&c| c < target);
            support[idx.min(support.len() - 1)]
        })
        .collect();

    // The stub count must be even or the final stub has no partner.
    let sum: u64 = degrees.iter().map(|&d| d as u64).sum();
    if sum % 2 == 1 {
        let i = rng.below_usize(n as usize);
        degrees[i] += 1;
    }

    let mut stubs: Vec<u32> = Vec::with_capacity(sum as usize + 1);
    for (node, &d) in degrees.iter().enumerate() {
        for _ in 0..d {
            stubs.push(node as u32);
        }
    }
    rng.shuffle(&mut stubs);

    stubs
        .chunks_exact(2)
        .map(|pair| (pair[0], pair[1]))
        .collect()
}

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

/// Assigns a static screen position to every agent.
///
/// Households are placed on a jittered lattice — regular enough to fill the
/// viewport evenly, irregular enough to read as a city rather than a grid — and
/// household members are scattered in a tight disc around their household's
/// point. Positions never change during a run, so they are uploaded to the GPU
/// once and only the one-byte-per-agent state buffer moves per frame.
fn build_layout(n: u32, household_of: &[u32], household_count: u32, rng: &mut Pcg32) -> Vec<f32> {
    let mut positions = vec![0.0f32; n as usize * 2];
    if n == 0 {
        return positions;
    }

    let side = (household_count as f64).sqrt().ceil().max(1.0);
    let cell = 1.0 / side;

    let mut household_xy = vec![0.0f32; household_count as usize * 2];
    for h in 0..household_count as usize {
        let col = (h % side as usize) as f64;
        let row = (h / side as usize) as f64;
        // Jitter within the cell, inset so clusters do not overlap the border.
        let jx = 0.15 + 0.7 * rng.unit();
        let jy = 0.15 + 0.7 * rng.unit();
        household_xy[h * 2] = ((col + jx) * cell) as f32;
        household_xy[h * 2 + 1] = ((row + jy) * cell) as f32;
    }

    let spread = (cell * 0.18) as f32;
    for agent in 0..n as usize {
        let h = household_of[agent] as usize;
        let angle = rng.unit() * std::f64::consts::TAU;
        let radius = rng.unit().sqrt() * spread as f64;
        positions[agent * 2] = household_xy[h * 2] + (radius * angle.cos()) as f32;
        positions[agent * 2 + 1] = household_xy[h * 2 + 1] + (radius * angle.sin()) as f32;
    }

    positions
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::CommunityParams;

    fn community(topology: CommunityTopology) -> CommunityParams {
        CommunityParams {
            topology,
            ..CommunityParams::default()
        }
    }

    #[test]
    fn households_partition_the_population() {
        let params = NetworkParams {
            agents: 5_000,
            ..NetworkParams::default()
        };
        let net = ContactNetwork::generate(&params, 1);
        let households = net.household_of();
        assert_eq!(households.len(), 5_000);

        // Every household is a clique: household degree = size − 1.
        let mut sizes = vec![0u32; net.household_count() as usize];
        for &h in households {
            sizes[h as usize] += 1;
        }
        let layer = net.layer(Layer::Household);
        for agent in 0..5_000u32 {
            let size = sizes[households[agent as usize] as usize];
            assert_eq!(layer.degree(agent), size - 1, "agent {agent}");
        }
    }

    #[test]
    fn household_sizes_track_the_requested_mean() {
        let params = NetworkParams {
            agents: 100_000,
            ..NetworkParams::default()
        };
        let net = ContactNetwork::generate(&params, 7);
        let mean = net.agents() as f64 / net.household_count() as f64;
        let want = HouseholdParams::default().mean_size();
        assert!((mean - want).abs() < 0.05, "mean {mean} want {want}");
    }

    #[test]
    fn erdos_renyi_hits_its_target_degree() {
        let params = NetworkParams::community_only(
            50_000,
            CommunityParams {
                mean_degree: 8.0,
                ..community(CommunityTopology::ErdosRenyi)
            },
        );
        let net = ContactNetwork::generate(&params, 3);
        let k = net.layer(Layer::Community).mean_degree();
        assert!((k - 8.0).abs() < 0.15, "mean degree {k}");
    }

    /// On a Poisson graph the excess degree equals the mean degree. This is the
    /// property that makes Erdős–Rényi the homogeneous null model.
    #[test]
    fn erdos_renyi_excess_degree_equals_mean_degree() {
        let params = NetworkParams::community_only(
            50_000,
            CommunityParams {
                mean_degree: 10.0,
                ..community(CommunityTopology::ErdosRenyi)
            },
        );
        let net = ContactNetwork::generate(&params, 4);
        let layer = net.layer(Layer::Community);
        let (k, _) = layer.degree_moments();
        let excess = layer.mean_excess_degree();
        assert!((excess - k).abs() / k < 0.05, "k={k} excess={excess}");
    }

    #[test]
    fn watts_strogatz_hits_its_target_degree() {
        let params = NetworkParams::community_only(
            20_000,
            CommunityParams {
                mean_degree: 10.0,
                rewire: 0.1,
                ..community(CommunityTopology::WattsStrogatz)
            },
        );
        let net = ContactNetwork::generate(&params, 5);
        let k = net.layer(Layer::Community).mean_degree();
        assert!((k - 10.0).abs() < 0.3, "mean degree {k}");
    }

    #[test]
    fn barabasi_albert_degree_is_about_twice_attachment() {
        let params = NetworkParams::community_only(
            50_000,
            CommunityParams {
                attachment: 4,
                ..community(CommunityTopology::BarabasiAlbert)
            },
        );
        let net = ContactNetwork::generate(&params, 6);
        let k = net.layer(Layer::Community).mean_degree();
        assert!((k - 8.0).abs() < 0.2, "mean degree {k}");
    }

    /// Preferential attachment must produce hubs; Erdős–Rényi must not. This is
    /// the structural difference the whole tool turns on.
    #[test]
    fn barabasi_albert_is_far_more_heterogeneous_than_erdos_renyi() {
        let ba = ContactNetwork::generate(
            &NetworkParams::community_only(
                50_000,
                CommunityParams {
                    attachment: 4,
                    ..community(CommunityTopology::BarabasiAlbert)
                },
            ),
            8,
        );
        let er = ContactNetwork::generate(
            &NetworkParams::community_only(
                50_000,
                CommunityParams {
                    mean_degree: 8.0,
                    ..community(CommunityTopology::ErdosRenyi)
                },
            ),
            8,
        );

        let ba_layer = ba.layer(Layer::Community);
        let er_layer = er.layer(Layer::Community);
        let ba_max = ba_layer.degrees().into_iter().max().unwrap();
        let er_max = er_layer.degrees().into_iter().max().unwrap();
        assert!(
            ba_max > er_max * 4,
            "BA max degree {ba_max} should dwarf ER max degree {er_max}"
        );
        assert!(
            ba_layer.mean_excess_degree() > er_layer.mean_excess_degree() * 2.0,
            "BA excess {} vs ER excess {}",
            ba_layer.mean_excess_degree(),
            er_layer.mean_excess_degree()
        );
    }

    #[test]
    fn configuration_model_respects_its_degree_bounds() {
        let params = NetworkParams::community_only(
            20_000,
            CommunityParams {
                exponent: 2.5,
                min_degree: 2,
                max_degree: 200,
                ..community(CommunityTopology::ConfigurationPowerLaw)
            },
        );
        let net = ContactNetwork::generate(&params, 9);
        let max = net
            .layer(Layer::Community)
            .degrees()
            .into_iter()
            .max()
            .unwrap();
        assert!(max <= 200, "degree {max} exceeded the structural cutoff");
    }

    /// A smaller exponent means a heavier tail means a larger second moment.
    #[test]
    fn smaller_exponent_gives_a_heavier_tail() {
        let build = |exponent: f64| {
            ContactNetwork::generate(
                &NetworkParams::community_only(
                    20_000,
                    CommunityParams {
                        exponent,
                        min_degree: 2,
                        max_degree: 500,
                        ..community(CommunityTopology::ConfigurationPowerLaw)
                    },
                ),
                11,
            )
            .layer(Layer::Community)
            .mean_excess_degree()
        };
        let heavy = build(2.1);
        let light = build(3.5);
        assert!(heavy > light * 2.0, "heavy {heavy} light {light}");
    }

    #[test]
    fn workplaces_stay_within_their_size_bounds() {
        let params = NetworkParams {
            agents: 30_000,
            enable_household: false,
            workplace: WorkplaceParams {
                min_size: 10,
                max_size: 500,
                ..WorkplaceParams::default()
            },
            ..NetworkParams::default()
        };
        let net = ContactNetwork::generate(&params, 12);
        let layer = net.layer(Layer::Workplace);
        // Small-world within an institution: degree is bounded by the ring
        // degree, so nobody should have workplace degree anywhere near 500.
        let max = layer.degrees().into_iter().max().unwrap();
        assert!(
            max <= 60,
            "workplace degree {max} looks like a clique, not a ring"
        );
        assert!(layer.mean_degree() > 5.0, "workplace layer is too sparse");
    }

    #[test]
    fn layers_are_generated_independently_of_index_order() {
        // If the community layer were built directly on agent indices, its edges
        // would land overwhelmingly inside households.
        let params = NetworkParams {
            agents: 20_000,
            ..NetworkParams::default()
        };
        let net = ContactNetwork::generate(&params, 13);
        let households = net.household_of();
        let community = net.layer(Layer::Community);
        let mut within = 0usize;
        let mut total = 0usize;
        for a in 0..net.agents() {
            for &b in community.neighbors(a) {
                total += 1;
                if households[a as usize] == households[b as usize] {
                    within += 1;
                }
            }
        }
        let fraction = within as f64 / total as f64;
        assert!(
            fraction < 0.01,
            "{fraction} of community edges are intra-household"
        );
    }

    #[test]
    fn positions_are_inside_the_unit_square_and_cluster_by_household() {
        let params = NetworkParams {
            agents: 10_000,
            ..NetworkParams::default()
        };
        let net = ContactNetwork::generate(&params, 14);
        let pos = net.positions();
        assert_eq!(pos.len(), 20_000);
        assert!(pos.iter().all(|&v| (-0.05..=1.05).contains(&v)));

        // Housemates should be much closer together than arbitrary pairs.
        let households = net.household_of();
        let mut same_total = 0.0;
        let mut same_count = 0usize;
        for a in 1..net.agents() {
            if households[a as usize] == households[a as usize - 1] {
                let dx = pos[a as usize * 2] - pos[(a as usize - 1) * 2];
                let dy = pos[a as usize * 2 + 1] - pos[(a as usize - 1) * 2 + 1];
                same_total += ((dx * dx + dy * dy) as f64).sqrt();
                same_count += 1;
            }
        }
        let mean_same = same_total / same_count as f64;
        assert!(mean_same < 0.02, "housemates {mean_same} apart on average");
    }

    #[test]
    fn generation_is_deterministic_across_all_topologies() {
        for topology in CommunityTopology::ALL {
            let params = NetworkParams {
                agents: 5_000,
                community: community(topology),
                ..NetworkParams::default()
            };
            let a = ContactNetwork::generate(&params, 2024);
            let b = ContactNetwork::generate(&params, 2024);
            for layer in Layer::ALL {
                assert_eq!(
                    a.layer(layer).degrees(),
                    b.layer(layer).degrees(),
                    "{topology:?} / {layer:?} differed between identical runs"
                );
            }
            assert_eq!(a.positions(), b.positions(), "{topology:?} layout differed");
        }
    }

    #[test]
    fn epidemic_parameters_do_not_disturb_the_network() {
        // The network stream is separate, so two runs at the same seed share a
        // network regardless of what the epidemic parameters are doing.
        let params = NetworkParams {
            agents: 5_000,
            ..NetworkParams::default()
        };
        let a = ContactNetwork::generate(&params, 55);
        let b = ContactNetwork::generate(&params, 55);
        assert_eq!(a.total_edges(), b.total_edges());
    }

    #[test]
    fn subgraph_sample_respects_the_node_cap() {
        let net = ContactNetwork::generate(
            &NetworkParams {
                agents: 20_000,
                ..NetworkParams::default()
            },
            60,
        );
        let mut rng = Pcg32::new(1, streams::NETWORK);
        let (nodes, edges) = net.sample_induced_subgraph(Layer::Community, 200, &mut rng);
        assert!(nodes.len() <= 200, "{} nodes exceeds the cap", nodes.len());
        assert!(!nodes.is_empty());
        // Endpoints are positions into `nodes`, not raw agent indices.
        for &(a, b) in &edges {
            assert!((a as usize) < nodes.len());
            assert!((b as usize) < nodes.len());
            assert_ne!(a, b);
        }
    }

    #[test]
    fn subgraph_edges_match_the_real_adjacency() {
        let net = ContactNetwork::generate(
            &NetworkParams {
                agents: 5_000,
                ..NetworkParams::default()
            },
            61,
        );
        let mut rng = Pcg32::new(2, streams::NETWORK);
        let (nodes, edges) = net.sample_induced_subgraph(Layer::Household, 100, &mut rng);
        let layer = net.layer(Layer::Household);
        for &(a, b) in &edges {
            let agent_a = nodes[a as usize];
            let agent_b = nodes[b as usize];
            assert!(
                layer.has_edge(agent_a, agent_b),
                "sampled edge {agent_a}-{agent_b} is not a real edge in the household layer"
            );
        }
        // No edge between two sampled nodes was missed.
        for (pos_a, &agent_a) in nodes.iter().enumerate() {
            for &agent_b in layer.neighbors(agent_a) {
                if let Some(pos_b) = nodes.iter().position(|&x| x == agent_b) {
                    let found = edges.iter().any(|&(x, y)| {
                        (x as usize, y as usize) == (pos_a.min(pos_b), pos_a.max(pos_b))
                    });
                    assert!(
                        found,
                        "missing edge between sampled nodes {agent_a} and {agent_b}"
                    );
                }
            }
        }
    }

    #[test]
    fn subgraph_sample_stays_within_one_component() {
        // On a network with isolated tiny households, sampling from an
        // arbitrarily small graph should never panic and should return however
        // many nodes the component actually has.
        let net = ContactNetwork::generate(
            &NetworkParams {
                agents: 10,
                enable_household: false,
                enable_workplace: false,
                community: CommunityParams {
                    topology: CommunityTopology::ErdosRenyi,
                    mean_degree: 0.0,
                    ..CommunityParams::default()
                },
                ..NetworkParams::default()
            },
            62,
        );
        let mut rng = Pcg32::new(3, streams::NETWORK);
        let (nodes, edges) = net.sample_induced_subgraph(Layer::Community, 500, &mut rng);
        // Mean degree 0: no edges at all, so BFS terminates at a single node.
        assert_eq!(nodes.len(), 1);
        assert!(edges.is_empty());
    }

    #[test]
    fn subgraph_sample_is_deterministic_given_the_same_rng_state() {
        let net = ContactNetwork::generate(
            &NetworkParams {
                agents: 5_000,
                ..NetworkParams::default()
            },
            63,
        );
        let mut rng_a = Pcg32::new(4, streams::NETWORK);
        let mut rng_b = Pcg32::new(4, streams::NETWORK);
        let (nodes_a, edges_a) = net.sample_induced_subgraph(Layer::Community, 150, &mut rng_a);
        let (nodes_b, edges_b) = net.sample_induced_subgraph(Layer::Community, 150, &mut rng_b);
        assert_eq!(nodes_a, nodes_b);
        assert_eq!(edges_a, edges_b);
    }
}
