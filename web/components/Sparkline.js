'use client';

/**
 * Dependency-free SVG line chart with dots and a soft area fill.
 * points: array of numbers (chronological). Renders nothing with < 2 points.
 * format: turns a value into the text shown for min and max (default: rounded number).
 */
const roundNumber = (value) => String(Math.round(value));

export function Sparkline({ points, width = 520, height = 120, color = 'var(--brand)', label, format = roundNumber }) {
  const values = (points || []).filter((v) => Number.isFinite(v));
  if (values.length < 2) {
    return <p className="muted">Not enough data yet.</p>;
  }

  const pad = 8;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const stepX = (width - pad * 2) / (values.length - 1);
  // Equal values run through the middle: at the bottom, a steady 100 looks like 0.
  const share = (v) => (max === min ? 0.5 : (v - min) / (max - min));
  const toY = (v) => height - pad - share(v) * (height - pad * 2);

  const coords = values.map((v, i) => [pad + i * stepX, toY(v)]);
  const path = coords.map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
  const area = `${path} L${coords[coords.length - 1][0].toFixed(1)},${height - pad} L${pad},${height - pad} Z`;

  return (
    <div>
      {label ? (
        <div className="row between" style={{ marginBottom: 6 }}>
          <span className="muted">{label}</span>
          <span className="muted">
            min {format(min)} · max {format(max)}
          </span>
        </div>
      ) : null}
      <svg width="100%" viewBox={`0 0 ${width} ${height}`} style={{ display: 'block' }} aria-hidden="true">
        <path d={area} fill={color} opacity="0.12" />
        <path d={path} fill="none" stroke={color} strokeWidth="2.5" strokeLinejoin="round" />
        {coords.map(([x, y], i) => (
          <circle key={i} cx={x} cy={y} r="3" fill={color} />
        ))}
      </svg>
    </div>
  );
}
