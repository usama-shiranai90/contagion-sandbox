//! Browser bindings for `contagion-core`.
//!
//! Kept intentionally thin. Nothing in here contains simulation logic — anything
//! that could be wrong belongs in the core, where `cargo test` can reach it on
//! the host. This layer exists to expose the core across the wasm boundary and,
//! critically, to hand JavaScript raw pointers into the wasm linear memory so
//! agent state reaches the GPU without being copied or serialised.
//!
//! ## The zero-copy contract
//!
//! [`Sandbox::state_ptr`] returns a pointer into the simulation's state array.
//! JavaScript constructs a `Uint8Array` view over `WebAssembly.Memory.buffer` at
//! that offset and uploads it straight into a GPU buffer with `bufferSubData`.
//! At 100,000 agents and 60 frames per second, the alternative — materialising
//! JavaScript objects or a JSON payload — would move several hundred megabytes
//! per second through the garbage collector to communicate 100 kB of state.
//!
//! **Callers must treat the view as invalidated whenever wasm memory grows.**
//! Growth reallocates the underlying `ArrayBuffer` and detaches every existing
//! view. The simulation allocates only during construction, never while
//! stepping, so in practice a view taken after construction stays valid for the
//! run — but the JavaScript side re-checks buffer identity rather than relying
//! on that.

use contagion_core::intervention::{
    InterventionParams, IsolationParams, LayerAttenuation, TracingParams, VaccinationParams,
    VaccinationStrategy,
};
use contagion_core::network::ContactNetwork;
use contagion_core::params::{
    AGE_BAND_COUNT, AGE_BAND_LABELS, AgeParams, CommunityParams, CommunityTopology, EpidemicParams,
    GammaSpec, HealthcareParams, HouseholdParams, Layer, NetworkParams, SimulationParams,
    WaningParams, WorkplaceParams,
};
use contagion_core::sim::{Simulation, State};
use contagion_core::theory;
use wasm_bindgen::prelude::*;

/// Routes Rust panics to `console.error` with a readable stack.
#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

/// Simulation ticks per simulated day.
#[wasm_bindgen]
pub fn ticks_per_day() -> u32 {
    contagion_core::TICKS_PER_DAY
}

/// Number of distinct agent states, and therefore of palette entries.
#[wasm_bindgen]
pub fn state_count() -> u32 {
    State::COUNT as u32
}

/// Fields per row of [`Sandbox::history_since`].
#[wasm_bindgen]
pub fn history_stride() -> u32 {
    HISTORY_STRIDE as u32
}

const HISTORY_STRIDE: usize = 14;

/// Every parameter of a run, as a flat struct of primitives.
///
/// Flat and primitive on purpose. `wasm-bindgen` generates a getter and setter
/// for each public `Copy` field, so this crosses the boundary as an ordinary
/// mutable JavaScript object with no serialisation format to keep in sync
/// between the two languages — and no `serde_json` in the wasm binary, which
/// would cost more bytes than the entire simulator.
#[wasm_bindgen]
#[derive(Clone, Debug)]
pub struct SimConfig {
    pub agents: u32,
    /// Master seed. `f64` rather than `u64` to stay a plain JavaScript number;
    /// integers below 2^53 are represented exactly.
    pub seed: f64,

    // -- network ----------------------------------------------------------
    /// Community topology, as a [`CommunityTopology`] discriminant.
    pub topology: u8,
    pub community_mean_degree: f64,
    pub community_rewire: f64,
    pub community_attachment: u32,
    pub community_exponent: f64,
    pub community_min_degree: u32,
    pub community_max_degree: u32,
    pub enable_household: bool,
    /// Household-size distribution, sizes 1..=6+, as unnormalised weights.
    ///
    /// Exposed as six plain fields rather than a `Vec<f64>`: `wasm-bindgen`
    /// cannot generate a getter/setter pair for a `Vec` field, only for
    /// primitives, so a fixed-size distribution is six numbers rather than one
    /// field of a type the boundary cannot cross.
    pub household_size_1: f64,
    pub household_size_2: f64,
    pub household_size_3: f64,
    pub household_size_4: f64,
    pub household_size_5: f64,
    pub household_size_6_plus: f64,
    pub enable_workplace: bool,
    pub workplace_participation: f64,
    pub workplace_min_size: u32,
    pub workplace_max_size: u32,
    pub workplace_contacts: u32,
    pub workplace_rewire: f64,

    // -- epidemic ---------------------------------------------------------
    pub beta: f64,
    pub weight_household: f64,
    pub weight_workplace: f64,
    pub weight_community: f64,
    pub latent_mean_days: f64,
    pub latent_shape: f64,
    pub presymptomatic_mean_days: f64,
    pub presymptomatic_shape: f64,
    pub symptomatic_mean_days: f64,
    pub symptomatic_shape: f64,
    pub asymptomatic_mean_days: f64,
    pub asymptomatic_shape: f64,
    pub p_symptomatic: f64,
    pub inf_presymptomatic: f64,
    pub inf_symptomatic: f64,
    pub inf_asymptomatic: f64,
    pub initial_infections: u32,

    // -- interventions ----------------------------------------------------
    pub vax_enabled: bool,
    pub vax_start_tick: u32,
    /// [`VaccinationStrategy`] discriminant.
    pub vax_strategy: u8,
    pub vax_coverage: f64,
    pub vax_efficacy: f64,
    pub vax_ring_delay_ticks: u32,

    /// Layer weight multipliers. 1.0 leaves the layer untouched, and a value
    /// below 1.0 is what enables the attenuation — there is no separate flag,
    /// because "enabled at factor 1.0" and "disabled" are the same thing.
    pub att_household_factor: f64,
    pub att_household_start_tick: u32,
    pub att_workplace_factor: f64,
    pub att_workplace_start_tick: u32,
    pub att_community_factor: f64,
    pub att_community_start_tick: u32,

    pub iso_enabled: bool,
    pub iso_start_tick: u32,
    pub iso_detection_probability: f64,
    pub iso_delay_ticks: u32,
    pub iso_duration_ticks: u32,
    pub iso_residual_household: f64,
    pub iso_residual_workplace: f64,
    pub iso_residual_community: f64,

    pub trace_enabled: bool,
    pub trace_start_tick: u32,
    pub trace_probability: f64,
    pub trace_delay_ticks: u32,
    pub trace_recall_household: f64,
    pub trace_recall_workplace: f64,
    pub trace_recall_community: f64,
    pub trace_quarantine_ticks: u32,

    // -- age, severity, healthcare, waning --------------------------------
    pub age_enabled: bool,
    pub healthcare_enabled: bool,
    pub beds_per_100k: f64,
    pub overflow_fatality_multiplier: f64,
    pub severe_mean_days: f64,
    pub severe_shape: f64,
    pub waning_enabled: bool,
    pub waning_mean_days: f64,
    pub waning_shape: f64,
    pub waning_residual_protection: f64,

    // The four age ramps are eight-element vectors, which `wasm-bindgen` cannot
    // expose as auto-generated field accessors. Kept private and reached
    // through the typed-array methods below — thirty-two more scalar fields
    // would have been the alternative.
    age_band_weights: [f64; AGE_BAND_COUNT],
    age_susceptibility: [f64; AGE_BAND_COUNT],
    age_severity: [f64; AGE_BAND_COUNT],
    age_fatality: [f64; AGE_BAND_COUNT],
}

impl Default for SimConfig {
    fn default() -> Self {
        let network = NetworkParams::default();
        let epidemic = EpidemicParams::default();
        let workplace = WorkplaceParams::default();
        let community = CommunityParams::default();
        let interventions = InterventionParams::default();
        let vaccination = &interventions.vaccination;
        let isolation = &interventions.isolation;
        let tracing = &interventions.tracing;
        let age = &network.age;
        let healthcare = &epidemic.healthcare;
        let waning = &epidemic.waning;
        SimConfig {
            agents: network.agents,
            seed: 1.0,
            topology: community.topology as u8,
            community_mean_degree: community.mean_degree,
            community_rewire: community.rewire,
            community_attachment: community.attachment,
            community_exponent: community.exponent,
            community_min_degree: community.min_degree,
            community_max_degree: community.max_degree,
            enable_household: network.enable_household,
            household_size_1: network.household.size_weights[0],
            household_size_2: network.household.size_weights[1],
            household_size_3: network.household.size_weights[2],
            household_size_4: network.household.size_weights[3],
            household_size_5: network.household.size_weights[4],
            household_size_6_plus: network.household.size_weights[5],
            enable_workplace: network.enable_workplace,
            workplace_participation: workplace.participation,
            workplace_min_size: workplace.min_size,
            workplace_max_size: workplace.max_size,
            workplace_contacts: workplace.contacts,
            workplace_rewire: workplace.rewire,
            beta: epidemic.beta,
            weight_household: epidemic.layer_weights[0],
            weight_workplace: epidemic.layer_weights[1],
            weight_community: epidemic.layer_weights[2],
            latent_mean_days: epidemic.latent.mean_days,
            latent_shape: epidemic.latent.shape,
            presymptomatic_mean_days: epidemic.presymptomatic.mean_days,
            presymptomatic_shape: epidemic.presymptomatic.shape,
            symptomatic_mean_days: epidemic.symptomatic.mean_days,
            symptomatic_shape: epidemic.symptomatic.shape,
            asymptomatic_mean_days: epidemic.asymptomatic.mean_days,
            asymptomatic_shape: epidemic.asymptomatic.shape,
            p_symptomatic: epidemic.p_symptomatic,
            inf_presymptomatic: epidemic.inf_presymptomatic,
            inf_symptomatic: epidemic.inf_symptomatic,
            inf_asymptomatic: epidemic.inf_asymptomatic,
            initial_infections: epidemic.initial_infections,

            vax_enabled: vaccination.enabled,
            vax_start_tick: vaccination.start_tick,
            vax_strategy: vaccination.strategy as u8,
            vax_coverage: vaccination.coverage,
            vax_efficacy: vaccination.efficacy,
            vax_ring_delay_ticks: vaccination.ring_delay_ticks,

            att_household_factor: 1.0,
            att_household_start_tick: 0,
            att_workplace_factor: 1.0,
            att_workplace_start_tick: 0,
            att_community_factor: 1.0,
            att_community_start_tick: 0,

            iso_enabled: isolation.enabled,
            iso_start_tick: isolation.start_tick,
            iso_detection_probability: isolation.detection_probability,
            iso_delay_ticks: isolation.delay_ticks,
            iso_duration_ticks: isolation.duration_ticks,
            iso_residual_household: isolation.residual[0],
            iso_residual_workplace: isolation.residual[1],
            iso_residual_community: isolation.residual[2],

            trace_enabled: tracing.enabled,
            trace_start_tick: tracing.start_tick,
            trace_probability: tracing.probability,
            trace_delay_ticks: tracing.delay_ticks,
            trace_recall_household: tracing.recall[0],
            trace_recall_workplace: tracing.recall[1],
            trace_recall_community: tracing.recall[2],
            trace_quarantine_ticks: tracing.quarantine_ticks,

            age_enabled: age.enabled,
            healthcare_enabled: healthcare.enabled,
            beds_per_100k: healthcare.beds_per_100k,
            overflow_fatality_multiplier: healthcare.overflow_fatality_multiplier,
            severe_mean_days: healthcare.severe_duration.mean_days,
            severe_shape: healthcare.severe_duration.shape,
            waning_enabled: waning.enabled,
            waning_mean_days: waning.duration.mean_days,
            waning_shape: waning.duration.shape,
            waning_residual_protection: waning.residual_protection,

            age_band_weights: age.band_weights,
            age_susceptibility: age.susceptibility,
            age_severity: age.severity,
            age_fatality: age.fatality,
        }
    }
}

#[wasm_bindgen]
impl SimConfig {
    /// A configuration filled with the core's defaults.
    #[wasm_bindgen(constructor)]
    pub fn new() -> SimConfig {
        SimConfig::default()
    }

    /// Population share per age band, oldest last.
    #[wasm_bindgen(js_name = ageBandWeights)]
    pub fn age_band_weights(&self) -> Vec<f64> {
        self.age_band_weights.to_vec()
    }

    /// Sets the population pyramid. Values beyond the band count are ignored,
    /// and a short array leaves the remaining bands untouched.
    #[wasm_bindgen(js_name = setAgeBandWeights)]
    pub fn set_age_band_weights(&mut self, values: Vec<f64>) {
        copy_bands(&mut self.age_band_weights, &values);
    }

    /// Relative susceptibility per age band.
    #[wasm_bindgen(js_name = ageSusceptibility)]
    pub fn age_susceptibility(&self) -> Vec<f64> {
        self.age_susceptibility.to_vec()
    }

    #[wasm_bindgen(js_name = setAgeSusceptibility)]
    pub fn set_age_susceptibility(&mut self, values: Vec<f64>) {
        copy_bands(&mut self.age_susceptibility, &values);
    }

    /// Probability a symptomatic case becomes severe, per age band.
    #[wasm_bindgen(js_name = ageSeverity)]
    pub fn age_severity(&self) -> Vec<f64> {
        self.age_severity.to_vec()
    }

    #[wasm_bindgen(js_name = setAgeSeverity)]
    pub fn set_age_severity(&mut self, values: Vec<f64>) {
        copy_bands(&mut self.age_severity, &values);
    }

    /// Probability a severe case dies with a bed available, per age band.
    #[wasm_bindgen(js_name = ageFatality)]
    pub fn age_fatality(&self) -> Vec<f64> {
        self.age_fatality.to_vec()
    }

    #[wasm_bindgen(js_name = setAgeFatality)]
    pub fn set_age_fatality(&mut self, values: Vec<f64>) {
        copy_bands(&mut self.age_fatality, &values);
    }
}

/// Copies as many band values as both sides have room for.
///
/// Tolerant on purpose: these arrive from a permalink or a live API response,
/// and a wrong-length array should leave a working configuration rather than
/// panic across the wasm boundary.
fn copy_bands(target: &mut [f64; AGE_BAND_COUNT], values: &[f64]) {
    for (slot, &value) in target.iter_mut().zip(values.iter()) {
        *slot = value.max(0.0);
    }
}

/// Number of age bands the model uses.
#[wasm_bindgen]
pub fn age_band_count() -> u32 {
    AGE_BAND_COUNT as u32
}

/// Age-band labels, in band order.
#[wasm_bindgen]
pub fn age_band_labels() -> Vec<String> {
    AGE_BAND_LABELS.iter().map(|s| s.to_string()).collect()
}

impl SimConfig {
    fn topology_enum(&self) -> CommunityTopology {
        match self.topology {
            1 => CommunityTopology::WattsStrogatz,
            2 => CommunityTopology::BarabasiAlbert,
            3 => CommunityTopology::ConfigurationPowerLaw,
            _ => CommunityTopology::ErdosRenyi,
        }
    }

    fn network_params(&self) -> NetworkParams {
        NetworkParams {
            agents: self.agents.max(1),
            household: HouseholdParams {
                size_weights: vec![
                    self.household_size_1.max(0.0),
                    self.household_size_2.max(0.0),
                    self.household_size_3.max(0.0),
                    self.household_size_4.max(0.0),
                    self.household_size_5.max(0.0),
                    self.household_size_6_plus.max(0.0),
                ],
            },
            workplace: WorkplaceParams {
                participation: self.workplace_participation,
                min_size: self.workplace_min_size,
                max_size: self.workplace_max_size,
                contacts: self.workplace_contacts,
                rewire: self.workplace_rewire,
            },
            community: CommunityParams {
                topology: self.topology_enum(),
                mean_degree: self.community_mean_degree,
                rewire: self.community_rewire,
                attachment: self.community_attachment,
                exponent: self.community_exponent,
                min_degree: self.community_min_degree,
                max_degree: self.community_max_degree,
            },
            age: AgeParams {
                enabled: self.age_enabled,
                band_weights: self.age_band_weights,
                susceptibility: self.age_susceptibility,
                severity: self.age_severity,
                fatality: self.age_fatality,
            },
            enable_household: self.enable_household,
            enable_workplace: self.enable_workplace,
        }
    }

    fn epidemic_params(&self) -> EpidemicParams {
        EpidemicParams {
            beta: self.beta,
            layer_weights: [
                self.weight_household,
                self.weight_workplace,
                self.weight_community,
            ],
            latent: GammaSpec::new(self.latent_mean_days, self.latent_shape),
            presymptomatic: GammaSpec::new(
                self.presymptomatic_mean_days,
                self.presymptomatic_shape,
            ),
            symptomatic: GammaSpec::new(self.symptomatic_mean_days, self.symptomatic_shape),
            asymptomatic: GammaSpec::new(self.asymptomatic_mean_days, self.asymptomatic_shape),
            p_symptomatic: self.p_symptomatic,
            inf_presymptomatic: self.inf_presymptomatic,
            inf_symptomatic: self.inf_symptomatic,
            inf_asymptomatic: self.inf_asymptomatic,
            initial_infections: self.initial_infections,
            healthcare: HealthcareParams {
                enabled: self.healthcare_enabled,
                beds_per_100k: self.beds_per_100k,
                overflow_fatality_multiplier: self.overflow_fatality_multiplier,
                severe_duration: GammaSpec::new(self.severe_mean_days, self.severe_shape),
            },
            waning: WaningParams {
                enabled: self.waning_enabled,
                duration: GammaSpec::new(self.waning_mean_days, self.waning_shape),
                residual_protection: self.waning_residual_protection,
            },
        }
    }

    fn strategy_enum(&self) -> VaccinationStrategy {
        match self.vax_strategy {
            1 => VaccinationStrategy::DegreeTargeted,
            2 => VaccinationStrategy::Ring,
            3 => VaccinationStrategy::AgeTargeted,
            _ => VaccinationStrategy::Random,
        }
    }

    fn intervention_params(&self) -> InterventionParams {
        let attenuation = |factor: f64, start_tick: u32| LayerAttenuation {
            // A factor of 1.0 means "no attenuation", which is the same thing as
            // disabled; there is no separate flag to keep consistent with it.
            enabled: factor < 1.0,
            start_tick,
            factor,
        };

        InterventionParams {
            vaccination: VaccinationParams {
                enabled: self.vax_enabled,
                start_tick: self.vax_start_tick,
                strategy: self.strategy_enum(),
                coverage: self.vax_coverage,
                efficacy: self.vax_efficacy,
                ring_delay_ticks: self.vax_ring_delay_ticks,
            },
            attenuation: [
                attenuation(self.att_household_factor, self.att_household_start_tick),
                attenuation(self.att_workplace_factor, self.att_workplace_start_tick),
                attenuation(self.att_community_factor, self.att_community_start_tick),
            ],
            isolation: IsolationParams {
                enabled: self.iso_enabled,
                start_tick: self.iso_start_tick,
                detection_probability: self.iso_detection_probability,
                delay_ticks: self.iso_delay_ticks,
                duration_ticks: self.iso_duration_ticks,
                residual: [
                    self.iso_residual_household,
                    self.iso_residual_workplace,
                    self.iso_residual_community,
                ],
            },
            tracing: TracingParams {
                enabled: self.trace_enabled,
                start_tick: self.trace_start_tick,
                probability: self.trace_probability,
                delay_ticks: self.trace_delay_ticks,
                recall: [
                    self.trace_recall_household,
                    self.trace_recall_workplace,
                    self.trace_recall_community,
                ],
                quarantine_ticks: self.trace_quarantine_ticks,
            },
        }
    }

    fn simulation_params(&self) -> SimulationParams {
        SimulationParams {
            seed: self.seed.max(0.0) as u64,
            network: self.network_params(),
            epidemic: self.epidemic_params(),
            interventions: self.intervention_params(),
        }
    }
}

impl Default for Sandbox {
    fn default() -> Self {
        Sandbox::new(&SimConfig::default())
    }
}

/// A running simulation, owned by JavaScript.
#[wasm_bindgen]
pub struct Sandbox {
    sim: Simulation,
}

#[wasm_bindgen]
impl Sandbox {
    /// Builds the contact network and seeds the index cases.
    ///
    /// The network build is the expensive part — `O(n + m)` with a sort — and it
    /// happens here rather than on the first tick, so that stepping has
    /// predictable cost and the caller can attribute construction time
    /// correctly.
    #[wasm_bindgen(constructor)]
    pub fn new(config: &SimConfig) -> Sandbox {
        Sandbox {
            sim: Simulation::new(config.simulation_params()),
        }
    }

    /// Rebuilds with a new configuration, reusing nothing.
    pub fn reset(&mut self, config: &SimConfig) {
        self.sim = Simulation::new(config.simulation_params());
    }

    /// Rebuilds the epidemic but keeps the existing contact network.
    ///
    /// The point of the tool is comparing interventions on *the same* network;
    /// regenerating the graph between runs would confound the comparison with
    /// graph-to-graph variation.
    pub fn reset_epidemic(&mut self, config: &SimConfig) {
        let network = self.sim.network().clone();
        self.sim = Simulation::with_network(config.simulation_params(), network);
    }

    /// Advances one tick.
    pub fn step(&mut self) {
        self.sim.step();
    }

    /// Advances `ticks` ticks.
    ///
    /// Batched here rather than looped from JavaScript: at the target rate the
    /// per-call boundary crossing would otherwise be a measurable fraction of
    /// the frame budget.
    pub fn run(&mut self, ticks: u32) {
        self.sim.run(ticks);
    }

    /// Current tick.
    #[wasm_bindgen(getter)]
    pub fn tick(&self) -> u32 {
        self.sim.tick()
    }

    /// Number of agents.
    #[wasm_bindgen(getter)]
    pub fn agents(&self) -> u32 {
        self.sim.agents()
    }

    /// Whether the epidemic has ended.
    #[wasm_bindgen(getter)]
    pub fn extinct(&self) -> bool {
        self.sim.is_extinct()
    }

    /// Fraction of the population ever infected.
    #[wasm_bindgen(getter)]
    pub fn attack_rate(&self) -> f64 {
        self.sim.attack_rate()
    }

    /// Number of currently infectious agents.
    #[wasm_bindgen(getter)]
    pub fn infectious_count(&self) -> u32 {
        self.sim.latest().infectious()
    }

    /// Pointer to the one-byte-per-agent state array in wasm linear memory.
    ///
    /// See the module documentation for the aliasing contract.
    #[wasm_bindgen(getter)]
    pub fn state_ptr(&self) -> *const u8 {
        self.sim.state_bytes().as_ptr()
    }

    /// Pointer to interleaved `x, y` agent positions, two `f32` per agent.
    ///
    /// Static for the whole run — uploaded to the GPU once, never re-read.
    #[wasm_bindgen(getter)]
    pub fn positions_ptr(&self) -> *const f32 {
        self.sim.network().positions().as_ptr()
    }

    /// Current count in each state, indexed by state discriminant.
    #[wasm_bindgen]
    pub fn counts(&self) -> Vec<u32> {
        self.sim.counts().to_vec()
    }

    /// Timeseries rows from `from_tick` onward, flattened.
    ///
    /// Eleven fields per row, in the order laid out below. Only the rows the
    /// caller has not already seen are returned, so a frame that advanced four
    /// ticks copies a couple of hundred bytes rather than the whole history.
    #[wasm_bindgen]
    pub fn history_since(&self, from_tick: u32) -> Vec<u32> {
        let history = self.sim.history();
        let start = history
            .iter()
            .position(|row| row.tick >= from_tick)
            .unwrap_or(history.len());
        let mut out = Vec::with_capacity((history.len() - start) * HISTORY_STRIDE);
        for row in &history[start..] {
            out.extend_from_slice(&[
                row.tick,
                row.susceptible,
                row.exposed,
                row.presymptomatic,
                row.symptomatic,
                row.asymptomatic,
                row.recovered,
                row.new_infections,
                row.isolated,
                row.vaccinated,
                row.detected,
                row.hospitalised,
                row.dead,
                row.overflow_deaths,
            ]);
        }
        out
    }

    /// Total degree of each layer, as `[household, workplace, community]` mean
    /// degrees. Diagnostic, for the UI's network summary.
    #[wasm_bindgen]
    pub fn mean_degrees(&self) -> Vec<f64> {
        Layer::ALL
            .iter()
            .map(|&layer| self.sim.network().layer(layer).mean_degree())
            .collect()
    }

    /// Mean excess degree of the community layer, `(⟨k²⟩ − ⟨k⟩)/⟨k⟩`.
    ///
    /// The branching factor of the epidemic, and the number that differs
    /// dramatically between topologies at the same mean degree.
    #[wasm_bindgen(getter)]
    pub fn community_excess_degree(&self) -> f64 {
        self.sim
            .network()
            .layer(Layer::Community)
            .mean_excess_degree()
    }

    /// R₀ across every active layer, from the realised degree distributions.
    ///
    /// The spectral radius of the next-generation matrix, not a sum of per-layer
    /// figures — see [`theory::multiplex_reproduction_number`], including why it
    /// is optimistic where household cliques are concerned.
    #[wasm_bindgen(getter)]
    pub fn basic_reproduction_number(&self) -> f64 {
        let epidemic = &self.sim.params().epidemic;
        let network = self.sim.network();
        let mut transmissibility = [0.0; contagion_core::params::LAYER_COUNT];
        let mut mean_degree = [0.0; contagion_core::params::LAYER_COUNT];
        let mut excess_degree = [0.0; contagion_core::params::LAYER_COUNT];
        for layer in Layer::ALL {
            let i = layer.index();
            transmissibility[i] = theory::expected_transmissibility(epidemic, layer, 20_000, 1);
            mean_degree[i] = network.layer(layer).mean_degree();
            excess_degree[i] = network.layer(layer).mean_excess_degree();
        }
        theory::multiplex_reproduction_number(transmissibility, mean_degree, excess_degree)
    }

    /// R₀ contributed by the community layer alone.
    ///
    /// The figure to hold fixed when comparing topologies, since that comparison
    /// varies only the community layer.
    #[wasm_bindgen(getter)]
    pub fn community_reproduction_number(&self) -> f64 {
        let epidemic = &self.sim.params().epidemic;
        let transmissibility =
            theory::expected_transmissibility(epidemic, Layer::Community, 20_000, 1);
        theory::reproduction_number(transmissibility, self.community_excess_degree())
    }

    /// Samples a small connected neighbourhood of one layer for a node-link
    /// diagram, packed as a single flat array to cross the boundary in one call.
    ///
    /// Layout: `[node_count, agent_index * node_count, edge_count, (a, b) * edge_count]`.
    /// `a` and `b` are positions into the node list, not raw agent indices — the
    /// caller already has the node list and can look up each node's current
    /// state directly through the existing zero-copy `state_ptr` view, since
    /// agent indices are global; there is no separate state export here.
    ///
    /// `layer`: 0 household, 1 workplace, 2 community, anything else community.
    /// `seed` reseeds independently of the epidemic so resampling the picture
    /// never perturbs the run it is inspecting.
    #[wasm_bindgen]
    pub fn subgraph(&self, layer: u8, max_nodes: u32, seed: f64) -> Vec<u32> {
        let layer = match layer {
            0 => Layer::Household,
            1 => Layer::Workplace,
            _ => Layer::Community,
        };
        let mut rng = contagion_core::Pcg32::new(
            seed.max(0.0) as u64,
            contagion_core::rng::streams::INSPECTOR,
        );
        let (nodes, edges) =
            self.sim
                .network()
                .sample_induced_subgraph(layer, max_nodes as usize, &mut rng);

        let mut out = Vec::with_capacity(2 + nodes.len() + 2 * edges.len());
        out.push(nodes.len() as u32);
        out.extend_from_slice(&nodes);
        out.push(edges.len() as u32);
        for (a, b) in edges {
            out.push(a);
            out.push(b);
        }
        out
    }

    /// Severe cases treatable at once, from beds per 100k and population.
    #[wasm_bindgen(getter)]
    pub fn bed_capacity(&self) -> u32 {
        self.sim.bed_capacity()
    }

    /// Highest simultaneous hospital occupancy reached so far.
    #[wasm_bindgen(getter)]
    pub fn peak_hospitalised(&self) -> u32 {
        self.sim.peak_hospitalised()
    }

    /// Cumulative deaths.
    #[wasm_bindgen(getter)]
    pub fn dead_count(&self) -> u32 {
        self.sim.dead_count()
    }

    /// Cumulative deaths among patients admitted with no bed free.
    #[wasm_bindgen(getter)]
    pub fn overflow_death_count(&self) -> u32 {
        self.sim.overflow_death_count()
    }

    /// Agents per age band.
    #[wasm_bindgen]
    pub fn age_histogram(&self) -> Vec<u32> {
        self.sim.network().age_histogram().to_vec()
    }

    /// Agents ever infected, per age band.
    #[wasm_bindgen]
    pub fn infections_by_age(&self) -> Vec<u32> {
        self.sim.infections_by_age().to_vec()
    }

    /// Deaths per age band.
    #[wasm_bindgen]
    pub fn deaths_by_age(&self) -> Vec<u32> {
        self.sim.deaths_by_age().to_vec()
    }

    /// Secondary-case counts for agents who have finished being infectious.
    #[wasm_bindgen]
    pub fn completed_secondary_cases(&self) -> Vec<u32> {
        self.sim.completed_secondary_cases()
    }

    /// Histogram of secondary-case counts, bins `0..=max` plus an overflow bin.
    ///
    /// Aggregated on this side of the boundary so the panel copies a dozen
    /// integers per refresh instead of one per completed case, which at 100,000
    /// agents would be a 400 kB copy several times a second.
    #[wasm_bindgen]
    pub fn secondary_case_histogram(&self, max: u32) -> Vec<u32> {
        contagion_core::stats::histogram(&self.sim.completed_secondary_cases(), max)
    }

    /// Summary of the secondary-case distribution.
    ///
    /// Returns `[count, mean, variance, dispersion_k, zero_share, top_decile_share]`.
    /// `dispersion_k` is `-1` when the sample is not overdispersed and the
    /// negative binomial does not apply.
    #[wasm_bindgen]
    pub fn secondary_case_stats(&self) -> Vec<f64> {
        let cases = self.sim.completed_secondary_cases();
        let (mean, variance) = contagion_core::stats::count_moments(&cases);
        let dispersion =
            contagion_core::stats::negative_binomial_dispersion(&cases).unwrap_or(-1.0);
        vec![
            cases.len() as f64,
            mean,
            variance,
            dispersion,
            contagion_core::stats::proportion_zero(&cases),
            contagion_core::stats::top_share(&cases, 0.1),
        ]
    }
}

/// Solves for the `β` that produces `target_r0` on a network built from
/// `config`, without running an epidemic.
///
/// This is what makes the "same R₀, different network" comparison honest: β is
/// re-solved for each topology so that the branching factor really is held fixed
/// and only the shape of the degree distribution varies.
#[wasm_bindgen]
pub fn solve_beta_for_r0(config: &SimConfig, target_r0: f64) -> f64 {
    let params = config.simulation_params();
    let network = ContactNetwork::generate(&params.network, params.seed);
    let excess = network.layer(Layer::Community).mean_excess_degree();
    theory::solve_beta_for_r0(
        &params.epidemic,
        Layer::Community,
        excess,
        target_r0,
        20_000,
        params.seed,
    )
}
