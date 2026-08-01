//! Intervention policy.
//!
//! Four mechanisms, each with a **start tick**, because timing is a first-class
//! variable in this model rather than an afterthought. Users consistently expect
//! intervention *intensity* to dominate and are consistently surprised that
//! *timing* does; making the start tick as prominent as the strength parameter is
//! the point.
//!
//! The defaults encode asymmetries that are the realistic part of each mechanism
//! and the reason each underperforms naive expectations:
//!
//! - **Isolation does not protect your household.** Someone isolating at home is
//!   still in the same house. The residual transmission default is 1.0 for the
//!   household layer and 0.1 elsewhere.
//! - **Contact tracing cannot recall community contacts.** You know who you live
//!   with, you mostly know who you work with, and you do not know who stood near
//!   you on a train. Recall defaults to 0.95 / 0.50 / 0.05 by layer, and that
//!   asymmetry is most of why tracing disappoints.

use crate::params::LAYER_COUNT;

/// How vaccine doses are allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VaccinationStrategy {
    /// Uniformly at random across the population.
    #[default]
    Random,
    /// Highest community degree first.
    ///
    /// The contrast with [`VaccinationStrategy::Random`] on a scale-free network
    /// is the single most instructive comparison the tool can produce: the same
    /// number of doses, placed differently, changes the outcome by far more than
    /// most people expect.
    DegreeTargeted,
    /// Contacts of detected cases, as they are detected.
    ///
    /// Requires symptomatic isolation to be enabled, since that is what supplies
    /// the detections.
    Ring,
    /// Oldest age bands first.
    ///
    /// The strategy real programmes overwhelmingly use, and the interesting
    /// counterpoint to [`VaccinationStrategy::DegreeTargeted`]: one minimises
    /// deaths by protecting the people most likely to die, the other minimises
    /// infections by protecting the people most likely to spread. They are not
    /// the same people, and which wins depends on what you are measuring —
    /// which is the whole reason both are here.
    ///
    /// Inert unless age structure is enabled.
    AgeTargeted,
}

impl VaccinationStrategy {
    pub const ALL: [VaccinationStrategy; 4] = [
        VaccinationStrategy::Random,
        VaccinationStrategy::DegreeTargeted,
        VaccinationStrategy::Ring,
        VaccinationStrategy::AgeTargeted,
    ];

    /// Short stable identifier, used in permalinks.
    pub const fn slug(self) -> &'static str {
        match self {
            VaccinationStrategy::Random => "random",
            VaccinationStrategy::DegreeTargeted => "degree",
            VaccinationStrategy::Ring => "ring",
            VaccinationStrategy::AgeTargeted => "age",
        }
    }
}

/// Vaccination campaign.
#[derive(Clone, Debug)]
pub struct VaccinationParams {
    pub enabled: bool,
    /// Tick at which doses begin to be administered.
    pub start_tick: u32,
    pub strategy: VaccinationStrategy,
    /// Fraction of the population that can be vaccinated in total.
    ///
    /// Acts as a dose budget. For ring vaccination it caps the campaign rather
    /// than describing a one-off roll-out.
    pub coverage: f64,
    /// Proportional reduction in susceptibility, in `[0, 1]`.
    ///
    /// Applied as a multiplier on per-contact risk rather than as a binary
    /// immune flag, so an imperfect vaccine is modelled as what it is. A coin
    /// flip that makes some agents invulnerable gets the *variance* of outcomes
    /// wrong even when it gets the mean right.
    pub efficacy: f64,
    /// Ticks between a case being detected and its contacts being vaccinated.
    pub ring_delay_ticks: u32,
}

impl Default for VaccinationParams {
    fn default() -> Self {
        VaccinationParams {
            enabled: false,
            start_tick: 0,
            strategy: VaccinationStrategy::Random,
            coverage: 0.3,
            efficacy: 0.8,
            ring_delay_ticks: 2,
        }
    }
}

/// Multiplies a layer's transmission weight from a given tick.
///
/// School closure, workplace distancing, restrictions on community mixing.
#[derive(Clone, Copy, Debug)]
pub struct LayerAttenuation {
    pub enabled: bool,
    pub start_tick: u32,
    /// Multiplier applied to the layer weight. 1.0 is no change, 0.0 severs it.
    pub factor: f64,
}

impl Default for LayerAttenuation {
    fn default() -> Self {
        LayerAttenuation {
            enabled: false,
            start_tick: 0,
            factor: 0.5,
        }
    }
}

/// Symptom-triggered isolation.
#[derive(Clone, Debug)]
pub struct IsolationParams {
    pub enabled: bool,
    pub start_tick: u32,
    /// Probability a symptomatic case is detected at all.
    ///
    /// Only symptomatic agents can be detected. Asymptomatic infections are
    /// invisible to this mechanism by construction, which is a large part of why
    /// it cannot do as much as expected.
    pub detection_probability: f64,
    /// Ticks between symptom onset and isolation taking effect.
    ///
    /// The parameter that matters, and the one users are most surprised by. At
    /// four ticks to the day, a delay of 4 is one day.
    pub delay_ticks: u32,
    /// How long an isolated agent stays isolated.
    pub duration_ticks: u32,
    /// Residual outgoing transmission while isolated, per layer.
    ///
    /// Household defaults to 1.0: isolating at home does not protect the people
    /// you live with.
    pub residual: [f64; LAYER_COUNT],
}

impl Default for IsolationParams {
    fn default() -> Self {
        IsolationParams {
            enabled: false,
            start_tick: 0,
            detection_probability: 0.5,
            delay_ticks: 4,
            duration_ticks: 40,
            residual: [1.0, 0.1, 0.1],
        }
    }
}

/// Contact tracing and quarantine of traced contacts.
#[derive(Clone, Debug)]
pub struct TracingParams {
    pub enabled: bool,
    pub start_tick: u32,
    /// Probability that tracing is attempted at all for a detected case.
    pub probability: f64,
    /// Ticks between detection and contacts being reached.
    pub delay_ticks: u32,
    /// Probability a contact on each layer is remembered and reachable.
    ///
    /// The layer asymmetry is the realistic part. Community contacts are largely
    /// unrecallable, and since the community layer is where a scale-free
    /// network's hubs live, tracing systematically misses exactly the contacts
    /// that matter most.
    pub recall: [f64; LAYER_COUNT],
    /// How long a traced contact is quarantined.
    pub quarantine_ticks: u32,
}

impl Default for TracingParams {
    fn default() -> Self {
        TracingParams {
            enabled: false,
            start_tick: 0,
            probability: 0.8,
            delay_ticks: 4,
            recall: [0.95, 0.5, 0.05],
            quarantine_ticks: 40,
        }
    }
}

/// The complete v1 intervention set.
#[derive(Clone, Debug, Default)]
pub struct InterventionParams {
    pub vaccination: VaccinationParams,
    /// Per-layer attenuation, indexed by [`crate::params::Layer`].
    pub attenuation: [LayerAttenuation; LAYER_COUNT],
    pub isolation: IsolationParams,
    pub tracing: TracingParams,
}

impl InterventionParams {
    /// Whether any mechanism that produces case detections is active.
    ///
    /// Tracing and ring vaccination both consume detections produced by the
    /// isolation mechanism, so both are inert without it. Surfacing this lets
    /// the UI say so rather than leaving the user to wonder why nothing happened.
    pub fn detection_active(&self) -> bool {
        self.isolation.enabled
    }

    /// The longest delay any mechanism can schedule, in ticks.
    pub fn max_delay_ticks(&self) -> u32 {
        self.isolation
            .delay_ticks
            .max(self.tracing.delay_ticks)
            .max(self.vaccination.ring_delay_ticks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isolation_does_not_shield_the_household_by_default() {
        let params = IsolationParams::default();
        assert_eq!(params.residual[0], 1.0, "household residual must be full");
        assert!(params.residual[1] < 0.5);
        assert!(params.residual[2] < 0.5);
    }

    #[test]
    fn tracing_recall_falls_off_by_layer() {
        let recall = TracingParams::default().recall;
        assert!(recall[0] > recall[1], "household should be best recalled");
        assert!(recall[1] > recall[2], "workplace should beat community");
        assert!(recall[2] < 0.1, "community recall should be very poor");
    }

    #[test]
    fn strategy_slugs_are_unique() {
        let mut slugs: Vec<&str> = VaccinationStrategy::ALL.iter().map(|s| s.slug()).collect();
        slugs.sort_unstable();
        let count = slugs.len();
        slugs.dedup();
        assert_eq!(slugs.len(), count);
    }

    #[test]
    fn max_delay_covers_every_mechanism() {
        let mut params = InterventionParams::default();
        params.tracing.delay_ticks = 17;
        params.isolation.delay_ticks = 3;
        params.vaccination.ring_delay_ticks = 9;
        assert_eq!(params.max_delay_ticks(), 17);
    }
}
