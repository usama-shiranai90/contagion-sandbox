import uPlot from 'uplot';
import 'uplot/dist/uPlot.min.css';
import { STATE_CSS } from '../render/palette';
import type { TimeSeries } from '../sim/engine';

/**
 * The epidemic curve.
 *
 * uPlot rather than Chart.js or Recharts for one reason: this chart is
 * re-datased every frame while the simulation runs, with a series that grows to
 * several thousand points. uPlot redraws that in well under a millisecond
 * because it renders to a canvas and does no per-point object allocation. The
 * React-shaped charting libraries build a virtual DOM node per datum and cannot
 * hold 60 fps here — the chart, not the 100,000-agent field, would become the
 * bottleneck.
 */

const SERIES_STYLE = [
  { label: 'Susceptible', stroke: '#8b949e' },
  { label: 'Exposed', stroke: STATE_CSS[1] },
  { label: 'Infectious', stroke: STATE_CSS[3] },
  { label: 'Recovered', stroke: STATE_CSS[5] },
];

/** Axis and grid colours, matching the app shell. */
const AXIS_COLOR = '#8b949e';
const GRID_COLOR = 'rgba(139, 148, 158, 0.15)';

export class EpidemicChart {
  private plot: uPlot | null = null;
  private data: uPlot.AlignedData = [[], [], [], [], []];

  constructor(private readonly container: HTMLElement) {}

  mount(width: number, height: number): void {
    if (this.plot) return;
    const options: uPlot.Options = {
      width: Math.max(120, width),
      height: Math.max(80, height),
      padding: [8, 12, 0, 0],
      cursor: {
        // Nothing here is a linked view, and the drag-to-zoom interaction
        // fights with a chart whose x-range is still growing.
        drag: { x: false, y: false },
      },
      legend: { live: true },
      scales: {
        x: { time: false },
      },
      axes: [
        {
          label: 'days',
          labelSize: 20,
          stroke: AXIS_COLOR,
          grid: { stroke: GRID_COLOR, width: 1 },
          ticks: { stroke: GRID_COLOR, width: 1 },
        },
        {
          label: 'agents',
          labelSize: 24,
          stroke: AXIS_COLOR,
          grid: { stroke: GRID_COLOR, width: 1 },
          ticks: { stroke: GRID_COLOR, width: 1 },
          values: (_self, splits) => splits.map(compactNumber),
        },
      ],
      series: [
        { label: 'day' },
        ...SERIES_STYLE.map((style) => ({
          label: style.label,
          stroke: style.stroke,
          width: 1.75,
          points: { show: false },
        })),
      ],
    };
    this.plot = new uPlot(options, this.data, this.container);
  }

  /**
   * Replaces the plotted data.
   *
   * The arrays are handed to uPlot directly rather than copied — they are owned
   * by the engine's `TimeSeries` and only ever appended to.
   */
  update(series: TimeSeries): void {
    this.data = [
      series.days,
      series.susceptible,
      series.exposed,
      series.infectious,
      series.recovered,
    ];
    this.plot?.setData(this.data, true);
  }

  resize(width: number, height: number): void {
    this.plot?.setSize({ width: Math.max(120, width), height: Math.max(80, height) });
  }

  destroy(): void {
    this.plot?.destroy();
    this.plot = null;
  }
}

/** Compact axis labels: 100000 reads as 100k. */
function compactNumber(value: number): string {
  const magnitude = Math.abs(value);
  if (magnitude >= 1_000_000) return `${(value / 1_000_000).toFixed(1)}M`;
  if (magnitude >= 1_000) return `${Math.round(value / 1_000)}k`;
  return `${value}`;
}
