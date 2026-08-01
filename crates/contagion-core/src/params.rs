//! Configuration for network construction and epidemic dynamics.
//!
//! Every default in this file is a plausible ordering, not a measurement. None
//! of it is fitted to any pathogen or population, and nothing here is named
//! after a real disease. The numbers exist so that the tool starts in a state
//! that demonstrates something; they are not evidence about the world.

/// The three contact layers.
///
/// Ordering is fixed and used as an array index throughout, so the layers can
/// be stored as `[T; LAYER_COUNT]` rather than a map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Layer {
    /// Disjoint cliques. High intensity, essentially not reachable by policy.
    Household = 0,
    /// Institutions of ~10–500, small-world within each. What closures act on.
    Workplace = 1,
    /// The switchable layer. Its topology is the pedagogical payload.
    Community = 2,
}

/// Number of contact layers.
pub const LAYER_COUNT: usize = 3;

impl Layer {
    /// All layers in index order.
    pub const ALL: [Layer; LAYER_COUNT] = [Layer::Household, Layer::Workplace, Layer::Community];

    /// Index into a `[T; LAYER_COUNT]` array.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Human-readable name.
    pub const fn name(self) -> &'static str {
        match self {
            Layer::Household => "household",
            Layer::Workplace => "workplace",
            Layer::Community => "community",
        }
    }
}

/// Generator for the community layer.
///
/// Switching between these while holding R₀ fixed is the central experiment the
/// tool exists to support: the resulting epidemics differ qualitatively, and the
/// ranking of intervention strategies inverts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CommunityTopology {
    /// Homogeneous null model. Degrees are Poisson; there are no hubs.
    #[default]
    ErdosRenyi,
    /// Ring lattice with rewiring. Clustered, but degrees stay homogeneous.
    WattsStrogatz,
    /// Preferential attachment. Scale-free, hub-dominated, degree exponent ≈ 3.
    BarabasiAlbert,
    /// Configuration model on a power-law degree sequence with tunable exponent.
    ConfigurationPowerLaw,
}

impl CommunityTopology {
    /// All topologies, for UI enumeration and test sweeps.
    pub const ALL: [CommunityTopology; 4] = [
        CommunityTopology::ErdosRenyi,
        CommunityTopology::WattsStrogatz,
        CommunityTopology::BarabasiAlbert,
        CommunityTopology::ConfigurationPowerLaw,
    ];

    /// Short stable identifier, used in permalinks.
    pub const fn slug(self) -> &'static str {
        match self {
            CommunityTopology::ErdosRenyi => "er",
            CommunityTopology::WattsStrogatz => "ws",
            CommunityTopology::BarabasiAlbert => "ba",
            CommunityTopology::ConfigurationPowerLaw => "cm",
        }
    }
}

/// Number of age bands.
pub const AGE_BAND_COUNT: usize = 8;

/// Age-band labels, in band order.
///
/// The boundaries are chosen to tile the five-year bands that official
/// statistics publish, so a real population pyramid aggregates onto them
/// exactly rather than approximately — see `src/data/eurostat.ts`. They also
/// separate the groups the model actually treats differently: school-age
/// children, working adults, and the oldest bands where severity climbs.
pub const AGE_BAND_LABELS: [&str; AGE_BAND_COUNT] = [
    "0–4", "5–14", "15–24", "25–44", "45–64", "65–74", "75–84", "85+",
];

/// Bands whose members attend school rather than work.
pub const SCHOOL_BANDS: [usize; 2] = [1, 2];

/// Bands whose members are of working age.
pub const WORKING_BANDS: [usize; 2] = [3, 4];

/// Age structure of the population, and what age changes about an infection.
///
/// **Every number here is synthetic.** The severity and fatality ramps are
/// plausible monotonic shapes, not measurements of any pathogen, and naming
/// them after one would be exactly the thing the responsible-use constraints
/// forbid. The population pyramid is the only part that can optionally be
/// replaced with real data, because it is population structure rather than
/// epidemiology.
#[derive(Clone, Debug)]
pub struct AgeParams {
    /// Whether agents carry an age at all.
    ///
    /// Off by default. With it off, no age is drawn, no RNG is consumed for
    /// it, and the model behaves exactly as it did before age existed — which
    /// is what keeps the M1 validation results reproducible.
    pub enabled: bool,
    /// Population share per band. Unnormalised weights.
    pub band_weights: [f64; AGE_BAND_COUNT],
    /// Relative susceptibility per band, multiplying per-contact risk.
    pub susceptibility: [f64; AGE_BAND_COUNT],
    /// Probability a symptomatic case becomes severe, per band.
    pub severity: [f64; AGE_BAND_COUNT],
    /// Probability a severe case dies, per band, when a bed is available.
    pub fatality: [f64; AGE_BAND_COUNT],
}

impl Default for AgeParams {
    fn default() -> Self {
        AgeParams {
            enabled: false,
            // A low-fertility urban pyramid: light at the bottom, heavy in the
            // middle, a substantial retired tail.
            band_weights: [0.045, 0.095, 0.11, 0.25, 0.26, 0.12, 0.08, 0.04],
            // Children less susceptible than adults, flat thereafter.
            susceptibility: [0.45, 0.55, 0.85, 1.0, 1.0, 1.0, 1.0, 1.0],
            // A steep age gradient, which is the qualitative feature that makes
            // age-targeted protection worth anything at all.
            severity: [0.002, 0.001, 0.004, 0.012, 0.035, 0.080, 0.150, 0.240],
            fatality: [0.010, 0.008, 0.012, 0.030, 0.070, 0.140, 0.260, 0.400],
        }
    }
}

impl AgeParams {
    /// Mean age band, weighted by the population pyramid.
    pub fn mean_band(&self) -> f64 {
        let total: f64 = self.band_weights.iter().sum();
        if total <= 0.0 {
            return 0.0;
        }
        self.band_weights
            .iter()
            .enumerate()
            .map(|(i, w)| i as f64 * w)
            .sum::<f64>()
            / total
    }
}

/// Hospital capacity, and what happens when it is exceeded.
///
/// The mechanism behind "flatten the curve": the area under the epidemic curve
/// can be unchanged while the outcome is not, because deaths depend on whether
/// severe cases arrive faster than they can be treated.
#[derive(Clone, Debug)]
pub struct HealthcareParams {
    /// Whether severe cases, hospitalisation and death are modelled at all.
    pub enabled: bool,
    /// Treatable severe cases at any one time, per 100,000 population.
    pub beds_per_100k: f64,
    /// Fatality multiplier for a patient admitted with no bed free.
    ///
    /// Triage is resolved once, at admission, rather than re-evaluated as
    /// occupancy changes during a stay. That is a simplification, and it is the
    /// conservative direction: a patient admitted into a full ward is not
    /// rescued here by the ward emptying later.
    pub overflow_fatality_multiplier: f64,
    /// Time spent severe before recovery or death.
    pub severe_duration: GammaSpec,
}

impl Default for HealthcareParams {
    fn default() -> Self {
        HealthcareParams {
            enabled: false,
            beds_per_100k: 300.0,
            overflow_fatality_multiplier: 2.5,
            severe_duration: GammaSpec::new(10.0, 3.0),
        }
    }
}

/// Loss of protection after recovery.
#[derive(Clone, Debug)]
pub struct WaningParams {
    /// Whether recovered agents ever become susceptible again.
    pub enabled: bool,
    /// Time from recovery to the return of susceptibility.
    pub duration: GammaSpec,
    /// Susceptibility retained after waning, in `[0, 1]`.
    ///
    /// Zero means protection vanishes completely. Values below one leave
    /// partial protection, which is the more realistic case and the reason
    /// susceptibility is a continuous per-agent value rather than a flag.
    pub residual_protection: f64,
}

impl Default for WaningParams {
    fn default() -> Self {
        WaningParams {
            enabled: false,
            duration: GammaSpec::new(180.0, 4.0),
            residual_protection: 0.4,
        }
    }
}

/// Household layer configuration.
#[derive(Clone, Debug)]
pub struct HouseholdParams {
    /// Probability weights for household sizes, starting at size 1.
    ///
    /// The default has mean 2.33, in the range of a low-fertility urban
    /// population. Weights need not be normalised.
    pub size_weights: Vec<f64>,
}

impl Default for HouseholdParams {
    fn default() -> Self {
        HouseholdParams {
            size_weights: vec![0.32, 0.32, 0.16, 0.13, 0.05, 0.02],
        }
    }
}

impl HouseholdParams {
    /// Mean household size implied by the weights.
    pub fn mean_size(&self) -> f64 {
        let total: f64 = self.size_weights.iter().sum();
        if total <= 0.0 {
            return 1.0;
        }
        self.size_weights
            .iter()
            .enumerate()
            .map(|(i, w)| (i + 1) as f64 * w)
            .sum::<f64>()
            / total
    }
}

/// Workplace / school layer configuration.
#[derive(Clone, Debug)]
pub struct WorkplaceParams {
    /// Fraction of agents belonging to an institution at all.
    pub participation: f64,
    /// Smallest institution.
    pub min_size: u32,
    /// Largest institution.
    pub max_size: u32,
    /// Ring-lattice degree within an institution, before rewiring.
    ///
    /// Institutions are small-world graphs rather than cliques. A 400-person
    /// workplace is not 400 people who all contact each other daily, and
    /// modelling it as a clique makes institutional spread explosive in a way
    /// that is an artefact of the shortcut.
    pub contacts: u32,
    /// Rewiring probability within an institution.
    pub rewire: f64,
}

impl Default for WorkplaceParams {
    fn default() -> Self {
        WorkplaceParams {
            participation: 1.0,
            min_size: 10,
            max_size: 500,
            contacts: 10,
            rewire: 0.1,
        }
    }
}

/// Community layer configuration.
#[derive(Clone, Debug)]
pub struct CommunityParams {
    /// Which generator to use.
    pub topology: CommunityTopology,
    /// Target mean degree. Used by Erdős–Rényi and Watts–Strogatz.
    pub mean_degree: f64,
    /// Rewiring probability for Watts–Strogatz.
    pub rewire: f64,
    /// Edges added per arriving node in Barabási–Albert. Mean degree ≈ 2m.
    pub attachment: u32,
    /// Power-law exponent γ for the configuration model.
    pub exponent: f64,
    /// Smallest degree in the power-law sequence.
    pub min_degree: u32,
    /// Largest degree in the power-law sequence.
    ///
    /// A structural cutoff is needed: an unbounded power law with γ < 3 has
    /// divergent ⟨k²⟩, so on a finite graph the realised second moment would be
    /// dominated by whichever extreme value happened to be drawn, and validation
    /// test 2 would have nothing stable to compare against.
    pub max_degree: u32,
}

impl Default for CommunityParams {
    fn default() -> Self {
        CommunityParams {
            topology: CommunityTopology::default(),
            mean_degree: 8.0,
            rewire: 0.1,
            attachment: 4,
            exponent: 2.5,
            min_degree: 2,
            max_degree: 1_000,
        }
    }
}

/// Full network configuration.
#[derive(Clone, Debug)]
pub struct NetworkParams {
    /// Population size.
    pub agents: u32,
    pub household: HouseholdParams,
    pub workplace: WorkplaceParams,
    pub community: CommunityParams,
    /// Age structure. Lives here rather than under [`EpidemicParams`] because
    /// ages are assigned during network construction — households mix
    /// generations and institutions sort by age, both of which are structural.
    pub age: AgeParams,
    /// Whether to build the household layer at all.
    ///
    /// Disabling the structured layers leaves a single-layer graph, which is
    /// what the analytic validation tests need: closed-form network epidemic
    /// results assume one locally tree-like graph, and household cliques are
    /// neither single-layer nor tree-like.
    pub enable_household: bool,
    /// Whether to build the workplace layer at all.
    pub enable_workplace: bool,
}

impl Default for NetworkParams {
    fn default() -> Self {
        NetworkParams {
            agents: 20_000,
            household: HouseholdParams::default(),
            workplace: WorkplaceParams::default(),
            community: CommunityParams::default(),
            age: AgeParams::default(),
            enable_household: true,
            enable_workplace: true,
        }
    }
}

impl NetworkParams {
    /// A single-layer configuration carrying only the community graph.
    ///
    /// Used by the analytic validation tests.
    pub fn community_only(agents: u32, community: CommunityParams) -> Self {
        NetworkParams {
            agents,
            community,
            enable_household: false,
            enable_workplace: false,
            ..NetworkParams::default()
        }
    }
}

/// A gamma-distributed sojourn time, parameterised by mean and shape.
///
/// Mean and shape rather than shape and scale because the mean is the quantity a
/// user has an intuition about, and the shape is the quantity that controls how
/// far the distribution sits from the exponential (shape = 1) case.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GammaSpec {
    /// Mean duration in days.
    pub mean_days: f64,
    /// Shape parameter. Coefficient of variation is `1/sqrt(shape)`.
    pub shape: f64,
}

impl GammaSpec {
    /// Constructs a spec.
    pub const fn new(mean_days: f64, shape: f64) -> Self {
        GammaSpec { mean_days, shape }
    }

    /// Scale parameter implied by the mean and shape.
    #[inline]
    pub fn scale(self) -> f64 {
        self.mean_days / self.shape
    }
}

/// Epidemic dynamics configuration.
#[derive(Clone, Debug)]
pub struct EpidemicParams {
    /// Baseline per-contact transmission rate, per day.
    ///
    /// This is the `β` in `p = 1 − exp(−β · w · inf · susc · Δt)`. It is a rate
    /// per day; the tick length converts it.
    pub beta: f64,
    /// Per-layer transmission weight, indexed by [`Layer`].
    ///
    /// Ordered household > workplace > community, reflecting that a household
    /// contact is a longer and closer one than a community contact. The absolute
    /// values are arbitrary; only their ratios matter, and β sets the scale.
    pub layer_weights: [f64; LAYER_COUNT],
    /// Latent period: exposed but not yet infectious.
    pub latent: GammaSpec,
    /// Presymptomatic infectious period.
    pub presymptomatic: GammaSpec,
    /// Symptomatic infectious period.
    pub symptomatic: GammaSpec,
    /// Asymptomatic infectious period.
    pub asymptomatic: GammaSpec,
    /// Probability that an infection goes on to develop symptoms.
    pub p_symptomatic: f64,
    /// Infectiousness multiplier while presymptomatic.
    pub inf_presymptomatic: f64,
    /// Infectiousness multiplier while symptomatic.
    pub inf_symptomatic: f64,
    /// Infectiousness multiplier while asymptomatic.
    pub inf_asymptomatic: f64,
    /// Number of agents infected at tick 0.
    pub initial_infections: u32,
    /// Severe disease, hospitalisation and death.
    pub healthcare: HealthcareParams,
    /// Loss of protection after recovery.
    pub waning: WaningParams,
}

impl Default for EpidemicParams {
    fn default() -> Self {
        EpidemicParams {
            beta: 0.12,
            layer_weights: [1.0, 0.35, 0.20],
            latent: GammaSpec::new(3.0, 4.0),
            presymptomatic: GammaSpec::new(1.5, 4.0),
            symptomatic: GammaSpec::new(5.0, 4.0),
            asymptomatic: GammaSpec::new(5.0, 4.0),
            p_symptomatic: 0.6,
            inf_presymptomatic: 1.0,
            inf_symptomatic: 1.0,
            inf_asymptomatic: 0.5,
            initial_infections: 10,
            healthcare: HealthcareParams::default(),
            waning: WaningParams::default(),
        }
    }
}

impl EpidemicParams {
    /// Weight of a layer.
    #[inline]
    pub fn layer_weight(&self, layer: Layer) -> f64 {
        self.layer_weights[layer.index()]
    }

    /// A configuration in which only the community layer transmits.
    ///
    /// Pairs with [`NetworkParams::community_only`] for the analytic tests.
    pub fn single_layer(beta: f64) -> Self {
        EpidemicParams {
            beta,
            layer_weights: [0.0, 0.0, 1.0],
            ..EpidemicParams::default()
        }
    }
}

/// Everything needed to reproduce a run exactly.
#[derive(Clone, Debug)]
pub struct SimulationParams {
    /// Master seed. With identical parameters this fixes the run bit-for-bit.
    pub seed: u64,
    pub network: NetworkParams,
    pub epidemic: EpidemicParams,
    pub interventions: crate::intervention::InterventionParams,
}

impl Default for SimulationParams {
    fn default() -> Self {
        SimulationParams {
            seed: 1,
            network: NetworkParams::default(),
            epidemic: EpidemicParams::default(),
            interventions: crate::intervention::InterventionParams::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_indices_are_stable() {
        assert_eq!(Layer::Household.index(), 0);
        assert_eq!(Layer::Workplace.index(), 1);
        assert_eq!(Layer::Community.index(), 2);
        for (i, layer) in Layer::ALL.iter().enumerate() {
            assert_eq!(layer.index(), i);
        }
    }

    #[test]
    fn default_household_size_matches_the_documented_mean() {
        let mean = HouseholdParams::default().mean_size();
        assert!((mean - 2.33).abs() < 0.005, "mean household size {mean}");
    }

    #[test]
    fn gamma_spec_converts_to_scale() {
        let spec = GammaSpec::new(6.0, 3.0);
        assert!((spec.scale() - 2.0).abs() < 1e-12);
        // shape * scale reproduces the mean
        assert!((spec.shape * spec.scale() - spec.mean_days).abs() < 1e-12);
    }

    #[test]
    fn topology_slugs_are_unique() {
        let mut slugs: Vec<&str> = CommunityTopology::ALL.iter().map(|t| t.slug()).collect();
        slugs.sort_unstable();
        let count = slugs.len();
        slugs.dedup();
        assert_eq!(slugs.len(), count);
    }
}
