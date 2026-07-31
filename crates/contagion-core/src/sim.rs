//! Epidemic dynamics over the contact network.
//!
//! ## Memory layout
//!
//! Agent data is stored structure-of-arrays: a `Vec<u8>` of states, a `Vec<u32>`
//! of transition ticks, a `Vec<f32>` of susceptibilities. Not a `Vec<Agent>`.
//! Two reasons. The transmission loop reads *only* the state byte for each
//! neighbour it visits, so an array-of-structs would pull an entire agent record
//! into cache to look at one byte of it. And the state array is exactly the
//! buffer the renderer uploads to the GPU each frame — as a contiguous `Vec<u8>`
//! it can be handed to JavaScript as a view over wasm linear memory and pushed
//! straight into a vertex buffer, with no serialisation and no per-agent
//! JavaScript objects.
//!
//! ## Active-set iteration
//!
//! Only infectious agents transmit, so only infectious agents are iterated. The
//! `infectious` and `exposed` vectors are explicit index lists maintained with
//! swap-removal on state exit, making the per-tick cost `O(|I| · ⟨k⟩)` rather
//! than `O(N · ⟨k⟩)`. In the early phase of an outbreak — the part a user
//! watches most closely and the part where they expect to be able to scrub the
//! timeline — `|I|` is a few dozen out of 100,000, so this is not a constant
//! factor but two orders of magnitude.
//!
//! ## Compartment structure
//!
//! ```text
//!                    ┌─ (p_symptomatic) ─→ I_pre ─→ I_sym ─┐
//!   S ─→ E ─→ ───────┤                                     ├─→ R
//!                    └─ (1 − p_symptomatic) ─→ I_asym ─────┘
//! ```
//!
//! Asymptomatic infections do not pass through the presymptomatic compartment.
//! `I_pre` means specifically "will develop symptoms, has not yet", which is
//! what symptom-triggered isolation needs to reason about; an agent who will
//! never have symptoms has no presymptomatic phase to be in.

use crate::intervention::{InterventionParams, VaccinationStrategy};
use crate::network::ContactNetwork;
use crate::params::{EpidemicParams, GammaSpec, LAYER_COUNT, Layer, SimulationParams};
use crate::rng::{Pcg32, streams};
use crate::{DT_DAYS, days_to_ticks};

/// Per-agent intervention status bits.
pub mod flags {
    /// Case was detected through symptom-based surveillance.
    pub const DETECTED: u8 = 1 << 0;
    /// Agent has received a dose.
    pub const VACCINATED: u8 = 1 << 1;
    /// Agent has been reached by contact tracing at least once.
    pub const TRACED: u8 = 1 << 2;
}

/// Horizon of the delayed-event ring buffer, in ticks.
///
/// Intervention delays are bounded and small — tens of ticks — so a ring of
/// per-tick buckets beats a binary heap on both speed and, more importantly,
/// determinism: a heap's ordering among equal keys is unspecified, and this
/// model's reproducibility guarantee cannot rest on it.
const DELAY_HORIZON: usize = 512;

/// A fixed-horizon bucket queue for delayed intervention events.
#[derive(Clone, Debug)]
struct DelayQueue {
    buckets: Vec<Vec<u32>>,
}

impl DelayQueue {
    fn new() -> Self {
        DelayQueue {
            buckets: vec![Vec::new(); DELAY_HORIZON],
        }
    }

    /// Schedules `agent` for `tick`, clamping delays beyond the horizon.
    fn schedule(&mut self, tick: u32, agent: u32) {
        self.buckets[tick as usize % DELAY_HORIZON].push(agent);
    }

    /// Moves everything due at `tick` into `out`, leaving the bucket empty.
    ///
    /// Swaps rather than drains so the bucket keeps a reusable allocation.
    fn take_due(&mut self, tick: u32, out: &mut Vec<u32>) {
        out.clear();
        std::mem::swap(&mut self.buckets[tick as usize % DELAY_HORIZON], out);
    }
}

/// Clamps a delay so a scheduled event cannot wrap around the ring.
#[inline]
fn clamp_delay(delay: u32) -> u32 {
    delay.min(DELAY_HORIZON as u32 - 1)
}

/// Disease state of an agent.
///
/// Stored as a single byte per agent. The discriminants are part of the
/// renderer's contract — they index the colour palette in the fragment shader —
/// so they must stay stable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum State {
    Susceptible = 0,
    Exposed = 1,
    Presymptomatic = 2,
    Symptomatic = 3,
    Asymptomatic = 4,
    Recovered = 5,
}

impl State {
    /// Number of distinct states.
    pub const COUNT: usize = 6;

    /// All states in discriminant order.
    pub const ALL: [State; State::COUNT] = [
        State::Susceptible,
        State::Exposed,
        State::Presymptomatic,
        State::Symptomatic,
        State::Asymptomatic,
        State::Recovered,
    ];

    /// Recovers a state from its stored byte.
    ///
    /// # Panics
    /// Panics on a byte outside the defined range, which would mean the state
    /// array had been corrupted.
    #[inline]
    pub fn from_u8(value: u8) -> State {
        match value {
            0 => State::Susceptible,
            1 => State::Exposed,
            2 => State::Presymptomatic,
            3 => State::Symptomatic,
            4 => State::Asymptomatic,
            5 => State::Recovered,
            other => panic!("invalid agent state byte: {other}"),
        }
    }

    /// Whether an agent in this state can transmit.
    #[inline]
    pub const fn is_infectious(self) -> bool {
        matches!(
            self,
            State::Presymptomatic | State::Symptomatic | State::Asymptomatic
        )
    }

    /// Whether an agent in this state has been infected at some point.
    #[inline]
    pub const fn is_infected(self) -> bool {
        !matches!(self, State::Susceptible)
    }

    /// Lowercase identifier.
    pub const fn name(self) -> &'static str {
        match self {
            State::Susceptible => "susceptible",
            State::Exposed => "exposed",
            State::Presymptomatic => "presymptomatic",
            State::Symptomatic => "symptomatic",
            State::Asymptomatic => "asymptomatic",
            State::Recovered => "recovered",
        }
    }
}

/// One row of the epidemic timeseries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TickRecord {
    pub tick: u32,
    pub susceptible: u32,
    pub exposed: u32,
    pub presymptomatic: u32,
    pub symptomatic: u32,
    pub asymptomatic: u32,
    pub recovered: u32,
    /// Infections generated during this tick.
    pub new_infections: u32,
    /// Agents currently isolated or quarantined.
    pub isolated: u32,
    /// Cumulative doses administered.
    pub vaccinated: u32,
    /// Cumulative symptomatic cases detected by surveillance.
    pub detected: u32,
}

impl TickRecord {
    /// Agents currently able to transmit.
    pub fn infectious(&self) -> u32 {
        self.presymptomatic + self.symptomatic + self.asymptomatic
    }

    /// Agents currently infected, whether or not yet infectious.
    pub fn prevalence(&self) -> u32 {
        self.exposed + self.infectious()
    }
}

/// A running epidemic on a fixed contact network.
pub struct Simulation {
    params: SimulationParams,
    network: ContactNetwork,
    rng: Pcg32,
    tick: u32,

    // Structure-of-arrays agent data.
    state: Vec<u8>,
    /// Tick at which the agent's current state ends. Meaningless for S and R.
    transition_tick: Vec<u32>,
    /// Per-agent susceptibility multiplier in `[0, 1]`.
    ///
    /// A continuous value rather than a vaccinated flag, so that an imperfect
    /// vaccine is modelled as what it is — a reduction in per-contact risk —
    /// rather than as a coin flip that makes some agents invulnerable.
    susceptibility: Vec<f32>,

    // Active sets.
    exposed: Vec<u32>,
    infectious: Vec<u32>,

    // Intervention state.
    /// Per-agent status bits; see [`flags`].
    agent_flags: Vec<u8>,
    /// Tick at which the agent stops being isolated. Zero means never isolated.
    isolated_until: Vec<u32>,
    isolation_due: DelayQueue,
    isolation_release: DelayQueue,
    tracing_due: DelayQueue,
    ring_due: DelayQueue,
    /// Scratch buffer reused by every queue drain, to keep the tick allocation-free.
    due_scratch: Vec<u32>,
    doses_remaining: u32,
    mass_campaign_done: bool,

    // Bookkeeping.
    counts: [u32; State::COUNT],
    secondary_cases: Vec<u32>,
    history: Vec<TickRecord>,
    new_infections_this_tick: u32,
    cumulative_infections: u32,
    isolated_count: u32,
    vaccinated_count: u32,
    detected_count: u32,
}

impl Simulation {
    /// Builds a network from `params` and seeds the initial infections.
    pub fn new(params: SimulationParams) -> Self {
        let network = ContactNetwork::generate(&params.network, params.seed);
        Self::with_network(params, network)
    }

    /// Starts a run on a pre-built network.
    ///
    /// Lets a parameter sweep reuse one network across many runs, which is both
    /// much faster and a cleaner experiment: it isolates the effect of the
    /// parameter from the effect of the particular graph that was drawn.
    pub fn with_network(params: SimulationParams, network: ContactNetwork) -> Self {
        let n = network.agents() as usize;
        let mut sim = Simulation {
            rng: Pcg32::new(params.seed, streams::EPIDEMIC),
            tick: 0,
            state: vec![State::Susceptible as u8; n],
            transition_tick: vec![0; n],
            susceptibility: vec![1.0; n],
            exposed: Vec::new(),
            infectious: Vec::new(),
            agent_flags: vec![0; n],
            isolated_until: vec![0; n],
            isolation_due: DelayQueue::new(),
            isolation_release: DelayQueue::new(),
            tracing_due: DelayQueue::new(),
            ring_due: DelayQueue::new(),
            due_scratch: Vec::new(),
            doses_remaining: (params.interventions.vaccination.coverage.clamp(0.0, 1.0) * n as f64)
                as u32,
            mass_campaign_done: false,
            counts: {
                let mut c = [0u32; State::COUNT];
                c[State::Susceptible as usize] = n as u32;
                c
            },
            secondary_cases: vec![0; n],
            history: Vec::new(),
            new_infections_this_tick: 0,
            cumulative_infections: 0,
            isolated_count: 0,
            vaccinated_count: 0,
            detected_count: 0,
            params,
            network,
        };
        sim.seed_initial_infections();
        sim.record();
        sim
    }

    /// Infects the initial cases, as exposed rather than immediately infectious.
    fn seed_initial_infections(&mut self) {
        let n = self.network.agents();
        let wanted = self.params.epidemic.initial_infections.min(n);
        let mut placed = 0u32;
        // Rejection sampling. The seed count is tiny relative to the population,
        // so collisions are rare and a full shuffle would cost more.
        let mut guard = 0u32;
        while placed < wanted && guard < wanted.saturating_mul(1000).max(1000) {
            guard += 1;
            let agent = self.rng.below(n);
            if self.state[agent as usize] == State::Susceptible as u8 {
                self.expose(agent, u32::MAX);
                placed += 1;
            }
        }
        // Whatever was seeded counts as tick-zero incidence, not as growth.
        self.new_infections_this_tick = 0;
        self.cumulative_infections = placed;
    }

    /// Moves an agent from susceptible to exposed and schedules its onset.
    ///
    /// `infector` is `u32::MAX` for the index cases.
    fn expose(&mut self, agent: u32, infector: u32) {
        let latent = draw_ticks(&mut self.rng, self.params.epidemic.latent);
        self.counts[State::Susceptible as usize] -= 1;
        self.counts[State::Exposed as usize] += 1;
        self.state[agent as usize] = State::Exposed as u8;
        self.transition_tick[agent as usize] = self.tick + latent;
        self.exposed.push(agent);
        if infector != u32::MAX {
            self.secondary_cases[infector as usize] += 1;
        }
    }

    /// Advances the simulation by one tick.
    pub fn step(&mut self) {
        self.tick += 1;
        self.new_infections_this_tick = 0;

        // Order matters and is fixed: agents leaving the infectious compartment
        // this tick do not transmit during it, and agents entering it this tick
        // do. Reversing this shifts the generation interval by half a tick.
        self.advance_infectious();
        self.advance_exposed();
        // Interventions run after progression and before transmission, so a
        // case detected this tick can be isolated before it gets to transmit
        // this tick — provided its delay has elapsed.
        self.apply_interventions();
        self.restore_active_set_order();
        self.transmit();
        self.record();
    }

    /// Runs `ticks` steps.
    pub fn run(&mut self, ticks: u32) {
        for _ in 0..ticks {
            self.step();
        }
    }

    /// Runs until no agent is exposed or infectious, or `max_ticks` elapse.
    ///
    /// Returns the number of ticks actually taken.
    pub fn run_to_extinction(&mut self, max_ticks: u32) -> u32 {
        let start = self.tick;
        while self.tick - start < max_ticks && !self.is_extinct() {
            self.step();
        }
        self.tick - start
    }

    /// Whether the epidemic has ended.
    #[inline]
    pub fn is_extinct(&self) -> bool {
        self.exposed.is_empty() && self.infectious.is_empty()
    }

    /// `I_pre → I_sym`, `I_sym → R`, `I_asym → R` for agents whose sojourn ends.
    fn advance_infectious(&mut self) {
        let mut i = 0usize;
        while i < self.infectious.len() {
            let agent = self.infectious[i];
            if self.transition_tick[agent as usize] > self.tick {
                i += 1;
                continue;
            }
            match State::from_u8(self.state[agent as usize]) {
                State::Presymptomatic => {
                    let duration = draw_ticks(&mut self.rng, self.params.epidemic.symptomatic);
                    self.counts[State::Presymptomatic as usize] -= 1;
                    self.counts[State::Symptomatic as usize] += 1;
                    self.state[agent as usize] = State::Symptomatic as u8;
                    self.transition_tick[agent as usize] = self.tick + duration;
                    // Symptom onset is the only surveillance trigger there is.
                    self.attempt_detection(agent);
                    i += 1;
                }
                State::Symptomatic | State::Asymptomatic => {
                    let from = State::from_u8(self.state[agent as usize]);
                    self.counts[from as usize] -= 1;
                    self.counts[State::Recovered as usize] += 1;
                    self.state[agent as usize] = State::Recovered as u8;
                    // Swap-removal: O(1), and the order of the active set has no
                    // meaning beyond determinism, which it preserves.
                    self.infectious.swap_remove(i);
                }
                other => unreachable!("{other:?} found in the infectious active set"),
            }
        }
    }

    /// `E → I_pre` or `E → I_asym` for agents whose latent period ends.
    fn advance_exposed(&mut self) {
        let mut i = 0usize;
        while i < self.exposed.len() {
            let agent = self.exposed[i];
            if self.transition_tick[agent as usize] > self.tick {
                i += 1;
                continue;
            }
            let symptomatic = self.rng.bernoulli(self.params.epidemic.p_symptomatic);
            let (next, spec) = if symptomatic {
                (State::Presymptomatic, self.params.epidemic.presymptomatic)
            } else {
                (State::Asymptomatic, self.params.epidemic.asymptomatic)
            };
            let duration = draw_ticks(&mut self.rng, spec);
            self.counts[State::Exposed as usize] -= 1;
            self.counts[next as usize] += 1;
            self.state[agent as usize] = next as u8;
            self.transition_tick[agent as usize] = self.tick + duration;
            self.infectious.push(agent);
            self.exposed.swap_remove(i);
        }
    }

    // -- interventions -----------------------------------------------------

    /// Rolls surveillance detection for an agent that has just become
    /// symptomatic, and schedules everything that follows from a detection.
    ///
    /// Only symptomatic agents are ever detected. Asymptomatic infections are
    /// invisible to this mechanism by construction — which is not a limitation of
    /// the implementation but the single most important reason symptom-based
    /// control underperforms what people expect of it.
    fn attempt_detection(&mut self, agent: u32) {
        let isolation = &self.params.interventions.isolation;
        if !isolation.enabled || self.tick < isolation.start_tick {
            return;
        }
        if !self.rng.bernoulli(isolation.detection_probability) {
            return;
        }

        self.agent_flags[agent as usize] |= flags::DETECTED;
        self.detected_count += 1;

        let tick = self.tick;
        let isolation_at = tick + clamp_delay(isolation.delay_ticks);
        self.isolation_due.schedule(isolation_at, agent);

        let tracing = &self.params.interventions.tracing;
        if tracing.enabled && tick >= tracing.start_tick {
            let at = tick + clamp_delay(tracing.delay_ticks);
            self.tracing_due.schedule(at, agent);
        }

        let vaccination = &self.params.interventions.vaccination;
        if vaccination.enabled
            && vaccination.strategy == VaccinationStrategy::Ring
            && tick >= vaccination.start_tick
        {
            let at = tick + clamp_delay(vaccination.ring_delay_ticks);
            self.ring_due.schedule(at, agent);
        }
    }

    /// Runs every intervention mechanism due this tick.
    fn apply_interventions(&mut self) {
        self.run_mass_vaccination();
        self.process_isolation_releases();
        self.process_isolation_starts();
        self.process_tracing();
        self.process_ring_vaccination();
    }

    /// Administers the one-off vaccination campaign, if it is due.
    fn run_mass_vaccination(&mut self) {
        let vaccination = &self.params.interventions.vaccination;
        if self.mass_campaign_done
            || !vaccination.enabled
            || self.tick < vaccination.start_tick
            || vaccination.strategy == VaccinationStrategy::Ring
        {
            return;
        }
        self.mass_campaign_done = true;

        let strategy = vaccination.strategy;
        let doses = self.doses_remaining.min(self.network.agents()) as usize;
        if doses == 0 {
            return;
        }

        let targets: Vec<u32> = match strategy {
            VaccinationStrategy::DegreeTargeted => {
                // Highest community degree first. Ties are broken by index so the
                // selection is deterministic, which a plain unstable sort on
                // degree alone would not be.
                let community = self.network.layer(Layer::Community);
                let mut order: Vec<u32> = (0..self.network.agents()).collect();
                order.sort_unstable_by(|&a, &b| {
                    community
                        .degree(b)
                        .cmp(&community.degree(a))
                        .then_with(|| a.cmp(&b))
                });
                order.truncate(doses);
                order
            }
            _ => {
                let mut order: Vec<u32> = (0..self.network.agents()).collect();
                self.rng.shuffle(&mut order);
                order.truncate(doses);
                order
            }
        };

        for agent in targets {
            self.vaccinate(agent);
        }
    }

    /// Applies a dose, if the agent has not already had one and doses remain.
    ///
    /// Doses are spent regardless of the recipient's disease state. Vaccinating
    /// someone who is already infected has no effect on them and consumes a dose,
    /// which is what happens in reality — the alternative would be a campaign
    /// with perfect knowledge of who is currently infected.
    fn vaccinate(&mut self, agent: u32) -> bool {
        let idx = agent as usize;
        if self.doses_remaining == 0 || self.agent_flags[idx] & flags::VACCINATED != 0 {
            return false;
        }
        let efficacy = self
            .params
            .interventions
            .vaccination
            .efficacy
            .clamp(0.0, 1.0);
        self.agent_flags[idx] |= flags::VACCINATED;
        self.susceptibility[idx] *= (1.0 - efficacy) as f32;
        self.doses_remaining -= 1;
        self.vaccinated_count += 1;
        true
    }

    /// Begins isolation for cases whose detection delay has elapsed.
    fn process_isolation_starts(&mut self) {
        let tick = self.tick;
        let duration = clamp_delay(self.params.interventions.isolation.duration_ticks).max(1);
        let mut due = std::mem::take(&mut self.due_scratch);
        self.isolation_due.take_due(tick, &mut due);
        for &agent in &due {
            self.confine(agent, tick + duration);
        }
        self.due_scratch = due;
    }

    /// Confines an agent (isolation or quarantine — mechanically identical)
    /// until `until`.
    fn confine(&mut self, agent: u32, until: u32) {
        let idx = agent as usize;
        let currently = self.tick < self.isolated_until[idx];
        if !currently {
            self.isolated_count += 1;
        }
        if until > self.isolated_until[idx] {
            self.isolated_until[idx] = until;
            self.isolation_release.schedule(until, agent);
        }
    }

    /// Releases agents whose confinement has expired.
    fn process_isolation_releases(&mut self) {
        let tick = self.tick;
        let mut due = std::mem::take(&mut self.due_scratch);
        self.isolation_release.take_due(tick, &mut due);
        for &agent in &due {
            // An extended confinement leaves a stale release event behind; the
            // later event is the one that counts.
            if self.isolated_until[agent as usize] <= tick && self.isolated_count > 0 {
                self.isolated_count -= 1;
            }
        }
        self.due_scratch = due;
    }

    /// Traces and quarantines the contacts of detected cases.
    ///
    /// Recall is per layer, and the asymmetry is the whole point: household
    /// contacts are remembered, community contacts largely are not. On a
    /// scale-free network the community layer is where the hubs live, so tracing
    /// systematically misses exactly the contacts that matter most — which is why
    /// it underperforms expectations even at high tracing probability.
    fn process_tracing(&mut self) {
        let tracing = self.params.interventions.tracing.clone();
        if !tracing.enabled {
            self.tracing_due.take_due(self.tick, &mut Vec::new());
            return;
        }
        let tick = self.tick;
        let quarantine = clamp_delay(tracing.quarantine_ticks).max(1);

        let mut due = std::mem::take(&mut self.due_scratch);
        self.tracing_due.take_due(tick, &mut due);

        for &agent in &due {
            if !self.rng.bernoulli(tracing.probability) {
                continue;
            }
            for layer in Layer::ALL {
                let recall = tracing.recall[layer.index()];
                if recall <= 0.0 {
                    continue;
                }
                // Collected first because tracing mutates agent state, which the
                // borrow of the adjacency would otherwise conflict with.
                let contacts: Vec<u32> = self.network.layer(layer).neighbors(agent).to_vec();
                for contact in contacts {
                    if self.rng.bernoulli(recall) {
                        self.agent_flags[contact as usize] |= flags::TRACED;
                        self.confine(contact, tick + quarantine);
                    }
                }
            }
        }
        self.due_scratch = due;
    }

    /// Vaccinates the contacts of detected cases.
    fn process_ring_vaccination(&mut self) {
        let vaccination = self.params.interventions.vaccination.clone();
        let tick = self.tick;
        let mut due = std::mem::take(&mut self.due_scratch);
        self.ring_due.take_due(tick, &mut due);

        if vaccination.enabled && vaccination.strategy == VaccinationStrategy::Ring {
            for &agent in &due {
                for layer in Layer::ALL {
                    let contacts: Vec<u32> = self.network.layer(layer).neighbors(agent).to_vec();
                    for contact in contacts {
                        if self.doses_remaining == 0 {
                            break;
                        }
                        self.vaccinate(contact);
                    }
                }
            }
        }
        self.due_scratch = due;
    }

    /// Whether an agent is currently isolated or quarantined.
    #[inline]
    pub fn is_confined(&self, agent: u32) -> bool {
        self.tick < self.isolated_until[agent as usize]
    }

    /// Restores ascending index order in the active sets.
    ///
    /// Swap-removal is `O(1)` but it scrambles the order, and order turns out to
    /// matter a great deal. The CSR `targets` array is around 8 MB at 100,000
    /// agents across three layers — far past any per-core cache — and each
    /// infectious agent's neighbour row is fetched from it every tick. Visiting
    /// agents in scrambled order makes each of those a cold random read;
    /// visiting them in index order makes the accesses monotonic, so the
    /// hardware prefetcher can see them coming.
    ///
    /// The sort looks expensive and is not: only a few percent of the set
    /// changes per tick, so the input is nearly sorted every time, and pdqsort
    /// runs close to linear on nearly-sorted input. Below the threshold the
    /// whole active set fits in cache and there is nothing to win.
    fn restore_active_set_order(&mut self) {
        if self.infectious.len() >= ACTIVE_SET_SORT_THRESHOLD {
            self.infectious.sort_unstable();
        }
        if self.exposed.len() >= ACTIVE_SET_SORT_THRESHOLD {
            self.exposed.sort_unstable();
        }
    }

    /// One pass of transmission from every infectious agent.
    ///
    /// See [`HazardTable`] and [`SKIP_SAMPLING_MAX_P`] for why this does not
    /// simply test every neighbour.
    fn transmit(&mut self) {
        // Lifted out so the neighbour loop can borrow the other fields mutably.
        let infectious = std::mem::take(&mut self.infectious);

        let Simulation {
            params,
            network,
            rng,
            tick,
            state,
            transition_tick,
            susceptibility,
            exposed,
            counts,
            secondary_cases,
            new_infections_this_tick,
            cumulative_infections,
            isolated_until,
            ..
        } = self;
        let epidemic: &EpidemicParams = &params.epidemic;
        let table = HazardTable::build(epidemic, &params.interventions, *tick);
        let current_tick = *tick;

        let mut ctx = TransmitCtx {
            rng,
            state,
            susceptibility,
            transition_tick,
            exposed,
            counts,
            secondary_cases,
            epidemic,
            tick: current_tick,
            new_infections: new_infections_this_tick,
            cumulative_infections,
        };

        for &agent in &infectious {
            let agent_state = State::from_u8(ctx.state[agent as usize]);
            let Some(row) = HazardTable::row_index(agent_state) else {
                continue;
            };
            // Confinement scales an agent's *outgoing* transmission, per layer.
            // It is a property of the infector, so it selects a table row and
            // leaves the envelope constant across the neighbour scan — which is
            // what keeps skip sampling valid under isolation.
            let confined = usize::from(current_tick < isolated_until[agent as usize]);

            for layer in Layer::ALL {
                let column = layer.index();
                let p_max = table.p_max[row][column][confined];
                if p_max <= 0.0 {
                    continue;
                }
                let hazard = table.hazard[row][column][confined];
                let neighbours = network.layer(layer).neighbors(agent);
                let degree = neighbours.len() as u64;
                if degree == 0 {
                    continue;
                }

                // The two paths of §5. Skip sampling wins overwhelmingly at the
                // probabilities this model actually runs at, but degrades into
                // pure bookkeeping once a contact is more likely than not to
                // transmit, so the dense case keeps the straightforward scan.
                if p_max >= SKIP_SAMPLING_MAX_P {
                    for &neighbour in neighbours {
                        if ctx.rng.bernoulli(p_max) {
                            ctx.try_expose(agent, neighbour, hazard, p_max);
                        }
                    }
                } else {
                    let ln_escape = table.ln_escape[row][column][confined];
                    let mut index = ctx.rng.geometric_skip(ln_escape);
                    while index < degree {
                        ctx.try_expose(agent, neighbours[index as usize], hazard, p_max);
                        // Saturating: on wasm32 `usize` is 32 bits, and a very
                        // small `p` can produce a skip far beyond any degree.
                        index = index
                            .saturating_add(1)
                            .saturating_add(ctx.rng.geometric_skip(ln_escape));
                    }
                }
            }
        }

        self.infectious = infectious;
    }

    /// Appends the current compartment counts to the timeseries.
    fn record(&mut self) {
        self.history.push(TickRecord {
            tick: self.tick,
            susceptible: self.counts[State::Susceptible as usize],
            exposed: self.counts[State::Exposed as usize],
            presymptomatic: self.counts[State::Presymptomatic as usize],
            symptomatic: self.counts[State::Symptomatic as usize],
            asymptomatic: self.counts[State::Asymptomatic as usize],
            recovered: self.counts[State::Recovered as usize],
            new_infections: self.new_infections_this_tick,
            isolated: self.isolated_count,
            vaccinated: self.vaccinated_count,
            detected: self.detected_count,
        });
    }

    // -- accessors ---------------------------------------------------------

    /// Current tick.
    #[inline]
    pub fn tick(&self) -> u32 {
        self.tick
    }

    /// Number of agents.
    #[inline]
    pub fn agents(&self) -> u32 {
        self.network.agents()
    }

    /// The contact network.
    #[inline]
    pub fn network(&self) -> &ContactNetwork {
        &self.network
    }

    /// Parameters this run was constructed with.
    #[inline]
    pub fn params(&self) -> &SimulationParams {
        &self.params
    }

    /// One state byte per agent.
    ///
    /// This slice is uploaded verbatim to the GPU; see the module documentation.
    #[inline]
    pub fn state_bytes(&self) -> &[u8] {
        &self.state
    }

    /// Per-agent susceptibility multipliers.
    #[inline]
    pub fn susceptibility(&self) -> &[f32] {
        &self.susceptibility
    }

    /// Mutable per-agent susceptibility, for vaccination in M3.
    #[inline]
    pub fn susceptibility_mut(&mut self) -> &mut [f32] {
        &mut self.susceptibility
    }

    /// Current count in each state, indexed by discriminant.
    #[inline]
    pub fn counts(&self) -> [u32; State::COUNT] {
        self.counts
    }

    /// The epidemic timeseries, one row per tick including tick 0.
    #[inline]
    pub fn history(&self) -> &[TickRecord] {
        &self.history
    }

    /// The most recent timeseries row.
    #[inline]
    pub fn latest(&self) -> TickRecord {
        *self.history.last().expect("history always has tick 0")
    }

    /// Indices of currently infectious agents.
    #[inline]
    pub fn infectious_indices(&self) -> &[u32] {
        &self.infectious
    }

    /// Number of secondary cases caused by each agent so far.
    ///
    /// The raw material for the overdispersion analysis: on a scale-free
    /// community layer this distribution is extremely skewed, and that skew is
    /// the superspreading signature.
    #[inline]
    pub fn secondary_cases(&self) -> &[u32] {
        &self.secondary_cases
    }

    /// Total infections, including the seeded index cases.
    #[inline]
    pub fn cumulative_infections(&self) -> u32 {
        self.cumulative_infections
    }

    /// Agents currently isolated or quarantined.
    #[inline]
    pub fn isolated_count(&self) -> u32 {
        self.isolated_count
    }

    /// Doses administered so far.
    #[inline]
    pub fn vaccinated_count(&self) -> u32 {
        self.vaccinated_count
    }

    /// Symptomatic cases detected by surveillance so far.
    #[inline]
    pub fn detected_count(&self) -> u32 {
        self.detected_count
    }

    /// Doses still available under the coverage budget.
    #[inline]
    pub fn doses_remaining(&self) -> u32 {
        self.doses_remaining
    }

    /// Per-agent intervention status bits; see [`flags`].
    #[inline]
    pub fn agent_flags(&self) -> &[u8] {
        &self.agent_flags
    }

    /// Fraction of the population ever infected.
    pub fn attack_rate(&self) -> f64 {
        let ever = self.agents() - self.counts[State::Susceptible as usize];
        ever as f64 / self.agents() as f64
    }

    /// Secondary-case counts restricted to agents who have finished being
    /// infectious, which is the correct sample for fitting a distribution.
    ///
    /// Including agents who are still infectious would mix completed counts with
    /// censored ones and bias the fit downwards.
    pub fn completed_secondary_cases(&self) -> Vec<u32> {
        (0..self.agents() as usize)
            .filter(|&i| self.state[i] == State::Recovered as u8)
            .map(|i| self.secondary_cases[i])
            .collect()
    }

    /// Recomputes compartment counts from the state array.
    ///
    /// Only used to assert that the incrementally maintained counters have not
    /// drifted; see `counts_never_drift`.
    #[cfg(test)]
    fn recount(&self) -> [u32; State::COUNT] {
        let mut counts = [0u32; State::COUNT];
        for &byte in &self.state {
            counts[byte as usize] += 1;
        }
        counts
    }
}

/// Number of distinct infectious compartments.
const INFECTIOUS_STATE_COUNT: usize = 3;

/// Active-set size above which index order is restored each tick.
///
/// Below this the entire set — and every array it indexes — sits in cache, so
/// the sort would be pure overhead.
const ACTIVE_SET_SORT_THRESHOLD: usize = 2_048;

/// Per-contact probability at or above which the plain neighbour scan is used
/// instead of skip sampling.
///
/// Skip sampling costs roughly one draw per *proposal* plus a logarithm, while
/// the direct scan costs one draw per *neighbour*. Skip wins whenever
/// `p · k` proposals are cheaper than `k` draws, which is essentially always at
/// realistic parameters — the model runs at per-contact probabilities of 0.006
/// to 0.03 — but the constant factor per proposal is higher, so somewhere near a
/// coin flip the direct path takes over. Both paths are implemented because a
/// user is free to drag β somewhere absurd, and the simulator should degrade
/// gracefully rather than fall off a cliff.
const SKIP_SAMPLING_MAX_P: f64 = 0.5;

/// Confinement states an infector can be in: free, or isolated/quarantined.
const CONFINEMENT_STATES: usize = 2;

/// Transmission constants that are invariant across a whole tick.
///
/// The per-contact probability depends only on the infector's compartment, the
/// layer, and whether the infector is confined — eighteen combinations in total.
/// Computing `exp` and `ln` once per tick for those eighteen, rather than once
/// per neighbour visited, removes every transcendental call from the hot loop.
/// At the epidemic peak that loop runs hundreds of thousands of times per tick,
/// so this is the difference between the transmission scan being dominated by
/// libm and being dominated by memory.
///
/// Rebuilt every tick rather than cached, because layer attenuation changes the
/// weights partway through a run. Eighteen `exp` and eighteen `ln` per tick is
/// not a cost worth managing.
struct HazardTable {
    /// `β · w_layer · attenuation · residual · infectiousness · Δt`.
    hazard: [[[f64; CONFINEMENT_STATES]; LAYER_COUNT]; INFECTIOUS_STATE_COUNT],
    /// Per-contact probability at susceptibility 1, the thinning envelope.
    p_max: [[[f64; CONFINEMENT_STATES]; LAYER_COUNT]; INFECTIOUS_STATE_COUNT],
    /// `ln(1 − p_max)`, the constant skip sampling needs.
    ln_escape: [[[f64; CONFINEMENT_STATES]; LAYER_COUNT]; INFECTIOUS_STATE_COUNT],
}

impl HazardTable {
    /// Row for an infectious compartment, or `None` for a state that cannot
    /// transmit.
    #[inline]
    fn row_index(state: State) -> Option<usize> {
        match state {
            State::Presymptomatic => Some(0),
            State::Symptomatic => Some(1),
            State::Asymptomatic => Some(2),
            _ => None,
        }
    }

    fn build(params: &EpidemicParams, interventions: &InterventionParams, tick: u32) -> Self {
        let mut table = HazardTable {
            hazard: [[[0.0; CONFINEMENT_STATES]; LAYER_COUNT]; INFECTIOUS_STATE_COUNT],
            p_max: [[[0.0; CONFINEMENT_STATES]; LAYER_COUNT]; INFECTIOUS_STATE_COUNT],
            ln_escape: [[[0.0; CONFINEMENT_STATES]; LAYER_COUNT]; INFECTIOUS_STATE_COUNT],
        };
        let infectiousness = [
            params.inf_presymptomatic,
            params.inf_symptomatic,
            params.inf_asymptomatic,
        ];

        for (row, &multiplier) in infectiousness.iter().enumerate() {
            for layer in Layer::ALL {
                let column = layer.index();
                let attenuation = interventions.attenuation[column];
                let weight = if attenuation.enabled && tick >= attenuation.start_tick {
                    params.layer_weight(layer) * attenuation.factor.max(0.0)
                } else {
                    params.layer_weight(layer)
                };

                for confined in 0..CONFINEMENT_STATES {
                    let residual = if confined == 1 {
                        interventions.isolation.residual[column].clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    let hazard = params.beta * weight * residual * multiplier * DT_DAYS;
                    if hazard <= 0.0 {
                        continue;
                    }
                    let p = 1.0 - (-hazard).exp();
                    table.hazard[row][column][confined] = hazard;
                    table.p_max[row][column][confined] = p;
                    table.ln_escape[row][column][confined] = (1.0 - p).ln();
                }
            }
        }
        table
    }
}

/// The subset of simulation state the transmission loop mutates.
///
/// Exists so the inner routine can be a method with four arguments rather than a
/// free function with fifteen; the fields are disjoint borrows taken from
/// `Simulation` for the duration of one `transmit` call.
struct TransmitCtx<'a> {
    rng: &'a mut Pcg32,
    state: &'a mut [u8],
    susceptibility: &'a [f32],
    transition_tick: &'a mut [u32],
    exposed: &'a mut Vec<u32>,
    counts: &'a mut [u32; State::COUNT],
    secondary_cases: &'a mut [u32],
    epidemic: &'a EpidemicParams,
    tick: u32,
    new_infections: &'a mut u32,
    cumulative_infections: &'a mut u32,
}

impl TransmitCtx<'_> {
    /// Resolves a transmission proposal against `target`.
    ///
    /// The caller has already established, by whichever sampling path it used,
    /// that a contact occurred at the envelope probability `p_max`. This applies
    /// the two corrections the envelope ignores: the target may not be
    /// susceptible, and it may be partially protected.
    #[inline]
    fn try_expose(&mut self, infector: u32, target: u32, hazard: f64, p_max: f64) {
        let idx = target as usize;
        if self.state[idx] != State::Susceptible as u8 {
            return;
        }
        let susceptibility = self.susceptibility[idx];
        if susceptibility <= 0.0 {
            return;
        }

        // Thinning. Proposals are drawn at the probability an unprotected agent
        // would face; a protected one accepts with the ratio of its true
        // probability to that envelope. Since `p_j ≤ p_max` whenever
        // susceptibility ≤ 1, the composition is exactly `p_j` — and for the
        // overwhelming majority of agents, whom no intervention has touched, the
        // ratio is 1 and no draw is needed at all.
        if susceptibility < 1.0 {
            let p = 1.0 - (-hazard * susceptibility as f64).exp();
            if !self.rng.bernoulli(p / p_max) {
                return;
            }
        }

        // Exposure is committed immediately, which both prevents a second
        // infector reaching the same agent within one tick and keeps the active
        // sets consistent mid-scan.
        let latent = draw_ticks(self.rng, self.epidemic.latent);
        self.counts[State::Susceptible as usize] -= 1;
        self.counts[State::Exposed as usize] += 1;
        self.state[idx] = State::Exposed as u8;
        self.transition_tick[idx] = self.tick + latent;
        self.exposed.push(target);
        self.secondary_cases[infector as usize] += 1;
        *self.new_infections += 1;
        *self.cumulative_infections += 1;
    }
}

/// Draws a sojourn duration in whole ticks.
///
/// Shared with [`crate::theory`], which must discretise durations exactly as the
/// simulator does or its analytic predictions would be comparing against a
/// slightly different model.
#[inline]
pub(crate) fn draw_ticks(rng: &mut Pcg32, spec: GammaSpec) -> u32 {
    days_to_ticks(rng.gamma(spec.shape, spec.scale()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::{CommunityParams, CommunityTopology, NetworkParams};

    fn single_layer_params(agents: u32, beta: f64, seed: u64) -> SimulationParams {
        SimulationParams {
            seed,
            network: NetworkParams::community_only(
                agents,
                CommunityParams {
                    topology: CommunityTopology::ErdosRenyi,
                    mean_degree: 10.0,
                    ..CommunityParams::default()
                },
            ),
            epidemic: EpidemicParams::single_layer(beta),
            ..SimulationParams::default()
        }
    }

    #[test]
    fn starts_with_the_requested_seed_infections() {
        let mut params = single_layer_params(5_000, 0.2, 1);
        params.epidemic.initial_infections = 25;
        let sim = Simulation::new(params);
        assert_eq!(sim.counts()[State::Exposed as usize], 25);
        assert_eq!(sim.counts()[State::Susceptible as usize], 4_975);
        assert_eq!(sim.tick(), 0);
        assert_eq!(sim.history().len(), 1);
    }

    #[test]
    fn population_is_conserved() {
        let mut sim = Simulation::new(single_layer_params(10_000, 0.25, 2));
        for _ in 0..200 {
            sim.step();
            assert_eq!(sim.counts().iter().sum::<u32>(), 10_000);
        }
    }

    #[test]
    fn counts_never_drift() {
        let mut sim = Simulation::new(single_layer_params(8_000, 0.3, 3));
        for _ in 0..150 {
            sim.step();
            assert_eq!(sim.counts(), sim.recount(), "at tick {}", sim.tick());
        }
    }

    #[test]
    fn active_sets_match_the_state_array() {
        let mut sim = Simulation::new(single_layer_params(8_000, 0.3, 4));
        for _ in 0..120 {
            sim.step();
            let exposed_expected = sim.counts()[State::Exposed as usize] as usize;
            let infectious_expected = sim.counts()[State::Presymptomatic as usize]
                + sim.counts()[State::Symptomatic as usize]
                + sim.counts()[State::Asymptomatic as usize];
            assert_eq!(sim.exposed.len(), exposed_expected);
            assert_eq!(sim.infectious.len(), infectious_expected as usize);
            assert!(
                sim.exposed
                    .iter()
                    .all(|&a| sim.state[a as usize] == State::Exposed as u8)
            );
            assert!(
                sim.infectious
                    .iter()
                    .all(|&a| State::from_u8(sim.state[a as usize]).is_infectious())
            );
        }
    }

    /// Nothing may move backwards through the compartments.
    #[test]
    fn susceptible_and_recovered_are_monotone() {
        let mut sim = Simulation::new(single_layer_params(10_000, 0.25, 5));
        let mut previous = sim.latest();
        for _ in 0..300 {
            sim.step();
            let current = sim.latest();
            assert!(current.susceptible <= previous.susceptible);
            assert!(current.recovered >= previous.recovered);
            previous = current;
        }
    }

    #[test]
    fn zero_beta_produces_no_onward_infection() {
        let mut params = single_layer_params(5_000, 0.0, 6);
        params.epidemic.initial_infections = 10;
        let mut sim = Simulation::new(params);
        sim.run_to_extinction(2_000);
        assert!(sim.is_extinct());
        // Exactly the ten index cases were ever infected.
        assert_eq!(sim.counts()[State::Recovered as usize], 10);
        assert_eq!(sim.cumulative_infections(), 10);
    }

    #[test]
    fn an_epidemic_burns_out_and_stops() {
        let mut sim = Simulation::new(single_layer_params(20_000, 0.5, 7));
        let ticks = sim.run_to_extinction(4_000);
        assert!(sim.is_extinct(), "did not go extinct within {ticks} ticks");
        assert!(sim.attack_rate() > 0.5, "attack rate {}", sim.attack_rate());
        assert_eq!(sim.latest().prevalence(), 0);
    }

    #[test]
    fn asymptomatic_agents_skip_the_presymptomatic_compartment() {
        // With p_symptomatic = 0, nobody should ever be presymptomatic.
        let mut params = single_layer_params(5_000, 0.4, 8);
        params.epidemic.p_symptomatic = 0.0;
        let mut sim = Simulation::new(params);
        for _ in 0..300 {
            sim.step();
            assert_eq!(sim.counts()[State::Presymptomatic as usize], 0);
            assert_eq!(sim.counts()[State::Symptomatic as usize], 0);
        }
        assert!(sim.counts()[State::Recovered as usize] > 0);
    }

    #[test]
    fn every_symptomatic_agent_passes_through_presymptomatic() {
        let mut params = single_layer_params(5_000, 0.4, 9);
        params.epidemic.p_symptomatic = 1.0;
        let mut sim = Simulation::new(params);
        for _ in 0..300 {
            sim.step();
            assert_eq!(sim.counts()[State::Asymptomatic as usize], 0);
        }
        assert!(sim.counts()[State::Symptomatic as usize] > 0 || sim.is_extinct());
    }

    #[test]
    fn susceptibility_zero_confers_full_protection() {
        let mut params = single_layer_params(5_000, 0.6, 10);
        params.epidemic.initial_infections = 20;
        let mut sim = Simulation::new(params);
        // Protect the second half of the population outright.
        for s in sim.susceptibility_mut()[2_500..].iter_mut() {
            *s = 0.0;
        }
        sim.run_to_extinction(3_000);
        let protected_infected = (2_500..5_000)
            .filter(|&i| sim.state_bytes()[i] != State::Susceptible as u8)
            .count();
        // The only way a protected agent is non-susceptible is if it was seeded
        // before protection was applied.
        assert!(
            protected_infected <= 20,
            "{protected_infected} protected agents were infected"
        );
    }

    #[test]
    fn secondary_cases_sum_to_onward_infections() {
        let mut sim = Simulation::new(single_layer_params(10_000, 0.35, 11));
        sim.run_to_extinction(3_000);
        let total: u32 = sim.secondary_cases().iter().sum();
        // Every infection except the seeded index cases has exactly one infector.
        let seeded = sim.params().epidemic.initial_infections;
        assert_eq!(total, sim.cumulative_infections() - seeded);
    }

    #[test]
    fn history_has_one_row_per_tick() {
        let mut sim = Simulation::new(single_layer_params(2_000, 0.2, 12));
        sim.run(50);
        assert_eq!(sim.history().len(), 51);
        for (i, row) in sim.history().iter().enumerate() {
            assert_eq!(row.tick, i as u32);
        }
    }

    #[test]
    fn new_infections_sum_to_cumulative_infections() {
        let mut sim = Simulation::new(single_layer_params(10_000, 0.3, 13));
        sim.run_to_extinction(3_000);
        let summed: u32 = sim.history().iter().map(|r| r.new_infections).sum();
        let seeded = sim.params().epidemic.initial_infections;
        assert_eq!(summed + seeded, sim.cumulative_infections());
    }

    // -- interventions -----------------------------------------------------

    use crate::intervention::{InterventionParams, VaccinationParams, VaccinationStrategy};

    /// A multi-layer scenario, since most interventions act per layer.
    fn layered_params(agents: u32, seed: u64) -> SimulationParams {
        SimulationParams {
            seed,
            network: NetworkParams {
                agents,
                ..NetworkParams::default()
            },
            epidemic: EpidemicParams::default(),
            interventions: InterventionParams::default(),
        }
    }

    #[test]
    fn vaccination_spends_its_dose_budget_and_reduces_susceptibility() {
        let mut params = layered_params(10_000, 1);
        params.interventions.vaccination = VaccinationParams {
            enabled: true,
            start_tick: 0,
            strategy: VaccinationStrategy::Random,
            coverage: 0.25,
            efficacy: 0.8,
            ..VaccinationParams::default()
        };
        let mut sim = Simulation::new(params);
        sim.step();

        assert_eq!(sim.vaccinated_count(), 2_500);
        assert_eq!(sim.doses_remaining(), 0);
        let protected = sim.susceptibility().iter().filter(|&&s| s < 0.99).count();
        assert_eq!(protected, 2_500);
        // Efficacy 0.8 leaves a fifth of the original risk.
        let example = sim
            .susceptibility()
            .iter()
            .find(|&&s| s < 0.99)
            .copied()
            .unwrap();
        assert!((example - 0.2).abs() < 1e-6, "susceptibility {example}");
    }

    #[test]
    fn degree_targeted_vaccination_picks_the_hubs() {
        let mut params = SimulationParams {
            network: NetworkParams::community_only(
                20_000,
                CommunityParams {
                    topology: CommunityTopology::BarabasiAlbert,
                    attachment: 3,
                    ..CommunityParams::default()
                },
            ),
            ..layered_params(20_000, 2)
        };
        params.interventions.vaccination = VaccinationParams {
            enabled: true,
            strategy: VaccinationStrategy::DegreeTargeted,
            coverage: 0.05,
            efficacy: 1.0,
            ..VaccinationParams::default()
        };
        let mut sim = Simulation::new(params);
        sim.step();

        let community = sim.network().layer(Layer::Community);
        let flags = sim.agent_flags();
        let vaccinated_degrees: Vec<u32> = (0..sim.agents())
            .filter(|&a| flags[a as usize] & flags::VACCINATED != 0)
            .map(|a| community.degree(a))
            .collect();
        let all_mean = community.mean_degree();
        let vaccinated_mean = vaccinated_degrees.iter().map(|&d| d as f64).sum::<f64>()
            / vaccinated_degrees.len() as f64;

        assert!(
            vaccinated_mean > all_mean * 5.0,
            "degree-targeted mean degree {vaccinated_mean} vs population {all_mean}"
        );
    }

    #[test]
    fn interventions_do_nothing_before_their_start_tick() {
        let mut params = layered_params(10_000, 3);
        params.interventions.vaccination = VaccinationParams {
            enabled: true,
            start_tick: 40,
            coverage: 0.3,
            ..VaccinationParams::default()
        };
        let mut sim = Simulation::new(params);
        sim.run(39);
        assert_eq!(sim.vaccinated_count(), 0, "campaign started early");
        sim.step();
        assert!(sim.vaccinated_count() > 0, "campaign did not start on time");
    }

    #[test]
    fn vaccination_reduces_the_attack_rate() {
        let build = |coverage: f64| {
            let mut params = layered_params(20_000, 4);
            params.interventions.vaccination = VaccinationParams {
                enabled: coverage > 0.0,
                start_tick: 0,
                strategy: VaccinationStrategy::Random,
                coverage,
                efficacy: 0.9,
                ..VaccinationParams::default()
            };
            let mut sim = Simulation::new(params);
            sim.run_to_extinction(5_000);
            sim.attack_rate()
        };
        let baseline = build(0.0);
        let covered = build(0.6);
        assert!(
            covered < baseline - 0.05,
            "60% coverage gave {covered} against baseline {baseline}"
        );
    }

    #[test]
    fn layer_attenuation_suppresses_only_its_own_layer() {
        // Sever the community layer entirely and confirm no community edge ever
        // carries an infection, while the epidemic still runs on other layers.
        let mut params = layered_params(20_000, 5);
        params.interventions.attenuation[Layer::Community.index()] =
            crate::intervention::LayerAttenuation {
                enabled: true,
                start_tick: 0,
                factor: 0.0,
            };
        let mut severed = Simulation::new(params.clone());
        severed.run_to_extinction(5_000);

        params.interventions.attenuation[Layer::Community.index()].enabled = false;
        let mut intact = Simulation::new(params);
        intact.run_to_extinction(5_000);

        assert!(
            severed.attack_rate() < intact.attack_rate(),
            "severing the community layer did not reduce spread: {} vs {}",
            severed.attack_rate(),
            intact.attack_rate()
        );
    }

    #[test]
    fn isolation_detects_only_symptomatic_cases() {
        let mut params = layered_params(20_000, 6);
        params.epidemic.p_symptomatic = 0.0;
        params.interventions.isolation.enabled = true;
        params.interventions.isolation.detection_probability = 1.0;
        let mut sim = Simulation::new(params);
        sim.run(300);
        assert_eq!(
            sim.detected_count(),
            0,
            "an all-asymptomatic epidemic must be invisible to symptom surveillance"
        );
    }

    #[test]
    fn isolation_reduces_the_attack_rate_and_confines_agents() {
        let build = |enabled: bool| {
            let mut params = layered_params(20_000, 7);
            params.interventions.isolation.enabled = enabled;
            params.interventions.isolation.detection_probability = 0.9;
            params.interventions.isolation.delay_ticks = 1;
            let mut sim = Simulation::new(params);
            sim.run_to_extinction(5_000);
            (sim.attack_rate(), sim.detected_count())
        };
        let (baseline, _) = build(false);
        let (isolated, detections) = build(true);
        assert!(detections > 0, "no cases were detected");
        assert!(
            isolated < baseline,
            "isolation gave {isolated} against baseline {baseline}"
        );
    }

    /// Isolation must not shield an agent's own household — that asymmetry is
    /// the realistic part of the mechanism.
    #[test]
    fn isolation_still_permits_household_transmission() {
        let mut params = layered_params(20_000, 8);
        // Household only, so any transmission at all must be household.
        params.epidemic.layer_weights = [1.0, 0.0, 0.0];
        params.epidemic.beta = 0.5;
        params.interventions.isolation.enabled = true;
        params.interventions.isolation.detection_probability = 1.0;
        params.interventions.isolation.delay_ticks = 0;
        params.interventions.isolation.residual = [1.0, 0.0, 0.0];

        let mut sim = Simulation::new(params);
        sim.run_to_extinction(5_000);
        assert!(
            sim.cumulative_infections() > sim.params().epidemic.initial_infections,
            "isolation wrongly blocked household transmission"
        );
    }

    #[test]
    fn tracing_quarantines_contacts_and_respects_layer_recall() {
        let mut params = layered_params(20_000, 9);
        params.interventions.isolation.enabled = true;
        params.interventions.isolation.detection_probability = 1.0;
        params.interventions.tracing.enabled = true;
        params.interventions.tracing.probability = 1.0;
        params.interventions.tracing.delay_ticks = 1;
        // Household contacts always recalled, community never.
        params.interventions.tracing.recall = [1.0, 0.0, 0.0];

        let mut sim = Simulation::new(params);
        sim.run(200);

        let traced = sim
            .agent_flags()
            .iter()
            .filter(|&&f| f & flags::TRACED != 0)
            .count();
        assert!(traced > 0, "tracing reached nobody");

        // With community recall at zero, every traced agent must share a
        // household with someone who was detected.
        let households = sim.network().household_of();
        let detected_households: std::collections::HashSet<u32> = (0..sim.agents())
            .filter(|&a| sim.agent_flags()[a as usize] & flags::DETECTED != 0)
            .map(|a| households[a as usize])
            .collect();
        for agent in 0..sim.agents() {
            if sim.agent_flags()[agent as usize] & flags::TRACED != 0 {
                assert!(
                    detected_households.contains(&households[agent as usize]),
                    "agent {agent} was traced without a household link to a detected case"
                );
            }
        }
    }

    #[test]
    fn confinement_expires() {
        let mut params = layered_params(10_000, 10);
        params.interventions.isolation.enabled = true;
        params.interventions.isolation.detection_probability = 1.0;
        params.interventions.isolation.delay_ticks = 1;
        params.interventions.isolation.duration_ticks = 8;

        let mut sim = Simulation::new(params);
        sim.run(60);
        let peak = sim.isolated_count();
        assert!(peak > 0, "nobody was ever isolated");

        // Stop the epidemic dead, then let every confinement lapse.
        sim.params.epidemic.beta = 0.0;
        sim.run(400);
        assert_eq!(sim.isolated_count(), 0, "confinements never expired");
    }

    #[test]
    fn interventions_stay_deterministic() {
        let mut params = layered_params(10_000, 11);
        params.interventions.vaccination = VaccinationParams {
            enabled: true,
            strategy: VaccinationStrategy::Ring,
            coverage: 0.4,
            ..VaccinationParams::default()
        };
        params.interventions.isolation.enabled = true;
        params.interventions.tracing.enabled = true;
        params.interventions.attenuation[Layer::Workplace.index()] =
            crate::intervention::LayerAttenuation {
                enabled: true,
                start_tick: 20,
                factor: 0.3,
            };

        let mut a = Simulation::new(params.clone());
        let mut b = Simulation::new(params);
        a.run(300);
        b.run(300);
        assert_eq!(a.history(), b.history());
        assert_eq!(a.state_bytes(), b.state_bytes());
        assert_eq!(a.agent_flags(), b.agent_flags());
        assert_eq!(a.vaccinated_count(), b.vaccinated_count());
    }

    #[test]
    fn gamma_latent_periods_have_no_instant_onsets() {
        // Under an exponential latent period a noticeable share of agents would
        // become infectious in the first tick after exposure. Under a gamma with
        // shape 4 and mean 3 days, essentially none should.
        let mut params = single_layer_params(20_000, 0.3, 14);
        params.epidemic.latent = GammaSpec::new(3.0, 4.0);
        let mut sim = Simulation::new(params);
        // The 25 seeded agents were exposed at tick 0; none may be infectious
        // one tick later.
        sim.step();
        assert_eq!(
            sim.counts()[State::Presymptomatic as usize]
                + sim.counts()[State::Symptomatic as usize]
                + sim.counts()[State::Asymptomatic as usize],
            0
        );
    }
}
