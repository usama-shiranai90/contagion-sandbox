import { useEffect, useState } from 'preact/hooks';
import init, { ticks_per_day } from '@wasm';

type CoreStatus =
  | { kind: 'loading' }
  | { kind: 'ready'; ticksPerDay: number }
  | { kind: 'failed'; message: string };

export function App() {
  const [status, setStatus] = useState<CoreStatus>({ kind: 'loading' });

  useEffect(() => {
    let cancelled = false;
    init()
      .then(() => {
        if (!cancelled) setStatus({ kind: 'ready', ticksPerDay: ticks_per_day() });
      })
      .catch((err: unknown) => {
        if (!cancelled) setStatus({ kind: 'failed', message: String(err) });
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div class="shell">
      <main class="stage">
        <h1>Contagion Sandbox</h1>
        <p class="tagline">
          Agent-based epidemic dynamics on a stratified contact network.
        </p>
        <CoreReadout status={status} />
      </main>
      {/* Required by the responsible-use constraints: persistent, not dismissible. */}
      <footer class="disclaimer" role="note">
        Teaching model &middot; synthetic population &middot; <strong>not a forecast</strong>
      </footer>
    </div>
  );
}

function CoreReadout({ status }: { status: CoreStatus }) {
  switch (status.kind) {
    case 'loading':
      return <p class="readout readout--muted">Loading simulation core&hellip;</p>;
    case 'failed':
      return (
        <p class="readout readout--error">
          Simulation core failed to load: {status.message}
        </p>
      );
    case 'ready':
      return (
        <p class="readout">
          Simulation core online — <strong>{status.ticksPerDay}</strong> ticks per
          simulated day.
        </p>
      );
  }
}
