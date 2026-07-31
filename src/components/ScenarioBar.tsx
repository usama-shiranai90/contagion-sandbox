import { useState } from 'preact/hooks';
import { PRESETS, type Preset } from '../sim/presets';

interface Props {
  activePresetId: string | null;
  onLoad: (preset: Preset) => void;
  onShare: () => Promise<boolean>;
}

/**
 * Scenario picker and share control.
 *
 * The first thing a newcomer sees. The acceptance criterion for this milestone
 * is that a stranger understands the page within fifteen seconds, and no amount
 * of parameter panel achieves that — what does is a row of named questions with
 * obvious answers waiting behind them.
 */
export function ScenarioBar({ activePresetId, onLoad, onShare }: Props) {
  const [copied, setCopied] = useState(false);

  const share = async () => {
    const ok = await onShare();
    setCopied(ok);
    if (ok) window.setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div class="scenariobar">
      <span class="scenariobar__label">Scenarios</span>
      <div class="scenariobar__list">
        {PRESETS.map((preset) => (
          <button
            key={preset.id}
            class={
              preset.id === activePresetId
                ? 'chip chip--active'
                : 'chip'
            }
            title={preset.summary}
            onClick={() => onLoad(preset)}
          >
            {preset.title}
          </button>
        ))}
      </div>
      <button class="chip chip--share" onClick={share} title="Copy a link to this exact configuration">
        {copied ? 'Link copied' : 'Share this setup'}
      </button>
    </div>
  );
}

/** The explanatory strip shown while a preset is loaded. */
export function PresetNote({
  preset,
  modified,
  onDismiss,
}: {
  preset: Preset;
  modified: boolean;
  onDismiss: () => void;
}) {
  return (
    <div class="presetnote">
      <div>
        <strong>{preset.title}</strong>
        <p>{preset.summary}</p>
        <p class="presetnote__try">
          <span aria-hidden="true">→ </span>
          {preset.tryThis}
        </p>
        {modified && (
          <p class="presetnote__modified">
            Parameters changed from the preset — the share link reflects your version.
          </p>
        )}
      </div>
      <button class="presetnote__close" onClick={onDismiss} aria-label="Dismiss scenario note">
        ×
      </button>
    </div>
  );
}
