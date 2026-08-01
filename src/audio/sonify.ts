/**
 * Sonification of the epidemic curve.
 *
 * The agent field and the chart are both purely visual, which makes the shape
 * of an outbreak — the thing this tool exists to convey — unavailable to anyone
 * who cannot see them. Audio carries that shape well: an epidemic is a rise, a
 * peak and a decay, and those are exactly what pitch and loudness are good at.
 *
 * ## What maps to what
 *
 * - **Pitch** tracks current prevalence. Rising infection sweeps upward.
 * - **Loudness** tracks new infections per tick, so the *rate* of spread is
 *   audible separately from the standing total. An epidemic that has peaked is
 *   still high-pitched but quiet; one taking off is rising and getting louder.
 * - **A second voice** marks hospital occupancy against capacity, and only
 *   appears once occupancy passes 80%. Silence there means headroom.
 *
 * Prevalence is mapped logarithmically. Linear pitch would spend the whole
 * early epidemic — the phase where interventions still matter — inaudibly near
 * the bottom of the range, and then slam into the ceiling at the peak.
 *
 * ## Why Web Audio directly, and no library
 *
 * Two oscillators and two gain nodes. A synthesis library would be several
 * hundred times the size of this file for no benefit.
 *
 * Nothing is constructed until the user explicitly enables sound: browsers
 * suspend `AudioContext` created without a gesture, and a tool that silently
 * held a suspended audio context would be both useless and rude.
 */

/** Frequency range in Hz, spanning roughly two and a half octaves. */
const MIN_HZ = 110;
const MAX_HZ = 660;

/** Occupancy above which the capacity voice becomes audible. */
const CAPACITY_THRESHOLD = 0.8;

/** Seconds over which parameters glide, to avoid clicks on every tick. */
const GLIDE = 0.08;

export interface SonificationFrame {
  /** Currently infectious agents. */
  infectious: number;
  /** New infections in the most recent tick. */
  incidence: number;
  /** Total population, for normalisation. */
  agents: number;
  /** Severe cases under care. */
  hospitalised: number;
  /** Treatable severe cases at once; zero disables the capacity voice. */
  bedCapacity: number;
}

export class EpidemicSonifier {
  private context: AudioContext | null = null;
  private prevalenceOsc: OscillatorNode | null = null;
  private prevalenceGain: GainNode | null = null;
  private capacityOsc: OscillatorNode | null = null;
  private capacityGain: GainNode | null = null;
  // No `master` field: it is wired up during `start` and never touched again,
  // and closing the context tears the whole graph down anyway.

  get isRunning(): boolean {
    return this.context !== null;
  }

  /**
   * Builds the graph and starts the oscillators.
   *
   * Must be called from a user gesture. Returns false if Web Audio is
   * unavailable rather than throwing, since sound is an enhancement and its
   * absence should not take the page down.
   */
  async start(): Promise<boolean> {
    if (this.context) return true;
    const Ctor = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctor) return false;

    try {
      const context = new Ctor();
      await context.resume();

      const master = context.createGain();
      master.gain.value = 0.0001;
      master.connect(context.destination);

      const prevalenceOsc = context.createOscillator();
      prevalenceOsc.type = 'sine';
      prevalenceOsc.frequency.value = MIN_HZ;
      const prevalenceGain = context.createGain();
      prevalenceGain.gain.value = 0.0001;
      prevalenceOsc.connect(prevalenceGain).connect(master);
      prevalenceOsc.start();

      // A harsher timbre for the capacity alarm, so it is distinguishable from
      // the prevalence tone without needing to be louder than it.
      const capacityOsc = context.createOscillator();
      capacityOsc.type = 'sawtooth';
      capacityOsc.frequency.value = MIN_HZ * 0.5;
      const capacityGain = context.createGain();
      capacityGain.gain.value = 0.0001;
      capacityOsc.connect(capacityGain).connect(master);
      capacityOsc.start();

      this.context = context;
      this.prevalenceOsc = prevalenceOsc;
      this.prevalenceGain = prevalenceGain;
      this.capacityOsc = capacityOsc;
      this.capacityGain = capacityGain;

      // Ease the master in so enabling sound is not a click.
      master.gain.exponentialRampToValueAtTime(0.25, context.currentTime + 0.15);
      return true;
    } catch {
      return false;
    }
  }

  /** Stops and tears the graph down. */
  stop(): void {
    if (!this.context) return;
    try {
      this.prevalenceOsc?.stop();
      this.capacityOsc?.stop();
      void this.context.close();
    } catch {
      // A context that is already closed is exactly the state we want.
    }
    this.context = null;
    this.prevalenceOsc = null;
    this.prevalenceGain = null;
    this.capacityOsc = null;
    this.capacityGain = null;
  }

  /** Pushes the current epidemic state to the audio graph. */
  update(frame: SonificationFrame): void {
    const context = this.context;
    if (!context || !this.prevalenceOsc || !this.prevalenceGain || !this.capacityGain) return;
    if (!this.capacityOsc) return;

    const now = context.currentTime;
    const agents = Math.max(frame.agents, 1);

    // Logarithmic prevalence: one agent in a hundred thousand and one in ten
    // must be audibly different, and a linear map makes the entire early
    // epidemic sit inaudibly at the bottom of the range.
    const prevalence = frame.infectious / agents;
    const logged = prevalence > 0 ? Math.log10(prevalence * 1000 + 1) / 3 : 0;
    const frequency = MIN_HZ + (MAX_HZ - MIN_HZ) * clamp01(logged);
    this.prevalenceOsc.frequency.setTargetAtTime(frequency, now, GLIDE);

    // Loudness follows incidence, so acceleration is audible independently of
    // the standing total.
    const incidenceRate = clamp01((frame.incidence / agents) * 200);
    const level = prevalence > 0 ? 0.03 + 0.6 * incidenceRate : 0.0001;
    this.prevalenceGain.gain.setTargetAtTime(Math.max(level, 0.0001), now, GLIDE);

    const occupancy = frame.bedCapacity > 0 ? frame.hospitalised / frame.bedCapacity : 0;
    if (occupancy > CAPACITY_THRESHOLD) {
      // Ramp in across the last stretch before capacity, then hold, so the
      // moment of overflow is a change in character rather than a cliff.
      const over = clamp01((occupancy - CAPACITY_THRESHOLD) / (1 - CAPACITY_THRESHOLD));
      this.capacityGain.gain.setTargetAtTime(0.02 + 0.18 * over, now, GLIDE);
      this.capacityOsc.frequency.setTargetAtTime(MIN_HZ * (0.5 + 0.25 * over), now, GLIDE);
    } else {
      this.capacityGain.gain.setTargetAtTime(0.0001, now, GLIDE);
    }
  }
}

function clamp01(value: number): number {
  return Math.min(1, Math.max(0, value));
}

/**
 * A short spoken-style summary of the current epidemic state.
 *
 * Written to be read aloud by a screen reader rather than scanned, so it is a
 * sentence with units, not a row of numbers. Placed in a polite live region:
 * assertive would interrupt the user's own navigation on every update, which
 * for a value that changes several times a second is unusable.
 */
export function describeEpidemic(frame: {
  day: number;
  infectious: number;
  attackRate: number;
  dead: number;
  hospitalised: number;
  bedCapacity: number;
  healthcareEnabled: boolean;
  extinct: boolean;
}): string {
  const parts = [
    `Day ${frame.day.toFixed(0)}.`,
    frame.extinct
      ? 'The outbreak has ended.'
      : `${frame.infectious.toLocaleString()} people currently infectious.`,
    `${(frame.attackRate * 100).toFixed(1)} percent of the population infected at some point.`,
  ];

  if (frame.healthcareEnabled) {
    parts.push(`${frame.dead.toLocaleString()} deaths.`);
    if (frame.bedCapacity > 0) {
      const occupancy = (frame.hospitalised / frame.bedCapacity) * 100;
      parts.push(
        occupancy > 100
          ? `Hospitals are over capacity, at ${occupancy.toFixed(0)} percent.`
          : `Hospitals at ${occupancy.toFixed(0)} percent of capacity.`,
      );
    }
  }

  return parts.join(' ');
}
