import type { EngineStats } from '../sim/engine';
import type { Scenario } from '../sim/scenario';

interface Props {
  soundEnabled: boolean;
  soundAvailable: boolean;
  onToggleSound: (enabled: boolean) => void;
  stats: EngineStats | null;
  scenario: Scenario;
}

/**
 * Non-visual access to the epidemic.
 *
 * The field and the chart are the only places the *shape* of an outbreak
 * appears, and both are purely visual. This panel provides the same
 * information two other ways: as sound, and as a text summary in a live region
 * that a screen reader announces as the run progresses.
 */
export function AccessibilityPanel({
  soundEnabled,
  soundAvailable,
  onToggleSound,
  stats,
  scenario,
}: Props) {
  return (
    <div class="panel">
      <section class="section">
        <h2>Listen to the outbreak</h2>
        <label class="toggle">
          <input
            type="checkbox"
            checked={soundEnabled}
            disabled={!soundAvailable}
            onChange={(e) => onToggleSound((e.target as HTMLInputElement).checked)}
          />
          <span>Sonify the epidemic</span>
        </label>

        {!soundAvailable && (
          <p class="note note--warn">
            Web Audio is unavailable in this browser, so sonification is off.
          </p>
        )}

        <p class="note">
          Pitch rises with the number of people currently infectious. Volume
          follows new infections per tick, so an epidemic that is still growing
          sounds louder than one of the same size that has peaked. If hospital
          capacity is enabled, a second, rougher tone fades in past 80% occupancy
          — silence there means there is still headroom.
        </p>
        <p class="note">
          Prevalence is mapped logarithmically. A linear mapping would leave the
          entire early epidemic — the part where interventions still change the
          outcome — inaudible at the bottom of the range.
        </p>
      </section>

      <section class="section">
        <h2>Current state</h2>
        {/*
          Polite, not assertive. This updates several times a second while the
          simulation runs, and an assertive region would interrupt the user's
          own navigation on every one of those updates.
        */}
        <p class="live-summary" role="status" aria-live="polite" aria-atomic="true">
          {stats
            ? describe(stats, scenario)
            : 'Building the contact network.'}
        </p>
        <p class="note">
          Announced as the run progresses. Pause the simulation to read it
          without it changing underneath you.
        </p>
      </section>

      <section class="section">
        <h2>Keyboard</h2>
        <dl class="readouts">
          <Shortcut keys="Space" action="Play or pause" />
          <Shortcut keys="S" action="Step one tick" />
          <Shortcut keys="R" action="Restart the epidemic" />
          <Shortcut keys="M" action="Toggle sound" />
        </dl>
        <p class="note">
          Shortcuts are ignored while a text field or slider has focus, so typing
          a seed never triggers them.
        </p>
      </section>
    </div>
  );
}

function describe(stats: EngineStats, scenario: Scenario): string {
  const parts = [
    `Day ${stats.day.toFixed(0)}.`,
    stats.extinct
      ? 'The outbreak has ended.'
      : `${infectiousOf(stats).toLocaleString()} people currently infectious.`,
    `${(stats.attackRate * 100).toFixed(1)} percent infected at some point.`,
  ];
  if (scenario.healthcareEnabled) {
    parts.push(`${stats.dead.toLocaleString()} deaths.`);
    if (stats.bedCapacity > 0) {
      const occupancy = (stats.hospitalised / stats.bedCapacity) * 100;
      parts.push(
        occupancy > 100
          ? `Hospitals over capacity at ${occupancy.toFixed(0)} percent.`
          : `Hospitals at ${occupancy.toFixed(0)} percent of capacity.`,
      );
    }
  }
  return parts.join(' ');
}

function infectiousOf(stats: EngineStats): number {
  return (stats.counts[2] ?? 0) + (stats.counts[3] ?? 0) + (stats.counts[4] ?? 0);
}

function Shortcut({ keys, action }: { keys: string; action: string }) {
  return (
    <div class="readout-row">
      <dt>
        <kbd>{keys}</kbd>
      </dt>
      <dd>{action}</dd>
    </div>
  );
}
