// Pieces every tab uses: the detection options, the box overlay and the detection table.
import type { ReactNode } from "react";
import type { Detection, DetectorInfo, ModalityChoice, Options } from "../api";

const PALETTE = ["#e63946", "#ff9f1c", "#a855f7", "#22c55e", "#3b82f6", "#eab308", "#14b8a6", "#ec4899"];

/** A stable colour per class name. */
export function colorFor(name: string): string {
  let hash = 0;
  for (const char of name) hash = (hash * 31 + char.charCodeAt(0)) >>> 0;
  return PALETTE[hash % PALETTE.length]!;
}

export function label(d: Detection): string {
  return `${d.cls}${d.track_id ? ` #${d.track_id}` : ""} ${d.conf.toFixed(2)}`;
}

const INPUT_KINDS: [ModalityChoice, string][] = [
  ["auto", "Auto"],
  ["ir", "Thermal (IR)"],
  ["rgb", "Visible (RGB)"],
];

export function OptionsPanel(props: {
  detectors: DetectorInfo[];
  value: Options;
  onChange: (value: Options) => void;
  disabled?: boolean;
}) {
  const { detectors, value, onChange, disabled } = props;
  const set = (patch: Partial<Options>) => onChange({ ...value, ...patch });
  return (
    <fieldset className="options" disabled={disabled}>
      <legend>Detection</legend>
      <label>
        Detector
        <select value={value.detector} onChange={(e) => set({ detector: e.target.value })}>
          {detectors.map((d) => (
            <option key={d.key} value={d.key} disabled={!d.ready}>
              {d.label}
              {d.ready ? "" : " (no weights on the server)"}
            </option>
          ))}
        </select>
      </label>
      <label>
        Input type
        <select value={value.modality} onChange={(e) => set({ modality: e.target.value as ModalityChoice })}>
          {INPUT_KINDS.map(([key, text]) => (
            <option key={key} value={key}>
              {text}
            </option>
          ))}
        </select>
      </label>
      <label>
        Confidence threshold: {value.conf.toFixed(2)}
        <input
          type="range"
          min={0.05}
          max={0.9}
          step={0.05}
          value={value.conf}
          onChange={(e) => set({ conf: Number(e.target.value) })}
        />
      </label>
      <label className="check">
        <input type="checkbox" checked={value.show_all} onChange={(e) => set({ show_all: e.target.checked })} />
        Show every class the model outputs
      </label>
    </fieldset>
  );
}

/** Draws boxes over its child (an image or a video). Box coordinates are in a width x height frame. */
export function BoxOverlay(props: { width: number; height: number; detections: Detection[]; children: ReactNode }) {
  const { width, height, detections, children } = props;
  const fontSize = Math.max(11, Math.min(width, height) / 32);
  return (
    <div className="overlay">
      {children}
      <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" role="img" aria-label={`${detections.length} detections`}>
        {detections.map((d, i) => {
          const [x1, y1, x2, y2] = d.box;
          const color = colorFor(d.cls);
          return (
            <g key={i}>
              <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke={color} strokeWidth={Math.max(2, fontSize / 6)} />
              <text
                x={x1 + 2}
                y={Math.max(y1 - 4, fontSize)}
                fontSize={fontSize}
                fill="#fff"
                stroke={color}
                strokeWidth={fontSize / 5}
                paintOrder="stroke"
              >
                {label(d)}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function DetectionTable({ detections }: { detections: Detection[] }) {
  if (detections.length === 0) return <p className="muted">No detections above the confidence threshold.</p>;
  const sorted = [...detections].sort((a, b) => b.conf - a.conf);
  return (
    <table>
      <thead>
        <tr>
          <th>Class</th>
          <th>Confidence</th>
          <th>Track</th>
          <th>Box (x1, y1, x2, y2)</th>
        </tr>
      </thead>
      <tbody>
        {sorted.map((d, i) => (
          <tr key={i}>
            <td>
              <span className="swatch" style={{ background: colorFor(d.cls) }} />
              {d.cls}
            </td>
            <td>{d.conf.toFixed(2)}</td>
            <td>{d.track_id ?? ""}</td>
            <td>{d.box.map((v) => Math.round(v)).join(", ")}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function ErrorNote({ message }: { message: string | null }) {
  return message ? (
    <p className="error" role="alert">
      {message}
    </p>
  ) : null;
}

export function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
