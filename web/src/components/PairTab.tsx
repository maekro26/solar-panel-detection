import { useEffect, useMemo, useState } from "react";
import { api, type DetectorInfo, type Options, type PairAlignment, type PairResult } from "../api";
import { BoxOverlay, DetectionTable, ErrorNote, errorText, OptionsPanel, type View } from "./shared";

function usePreview(file: File | null): string | null {
  const url = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  useEffect(() => {
    if (url) return () => URL.revokeObjectURL(url);
  }, [url]);
  return url;
}

/** Where the frame's pixels lie on the thermal picture as it was uploaded: the server's matrix turned round. */
function thermalView(alignment: PairAlignment): View {
  const [[a, b, tx], [c, d, ty]] = alignment.matrix as [[number, number, number], [number, number, number]];
  const det = a * d - b * c;
  const [width, height] = alignment.ir_size;
  return { width, height, matrix: [d / det, -c / det, -b / det, a / det, (b * ty - d * tx) / det, (c * tx - a * ty) / det] };
}

function describeAlignment({ alignment, width, height }: PairResult): string {
  if (!alignment) return "visible picture only";
  if (alignment.state !== "aligned") return { off: "used as they are", registered: "already aligned", failed: "not aligned" }[alignment.state];
  const [x1, y1, x2, y2] = alignment.searched;
  const share = ((x2 - x1) * (y2 - y1)) / (width * height);
  return share < 0.999 ? `aligned; searched the ${Math.round(share * 100)} % of the visible picture that both show` : "aligned";
}

/** A thermal and a visible picture of the same scene in, one set of boxes out. Without the thermal one, only what shows
 * in visible light is looked for, and the page says so. */
export function PairTab(props: { detectors: DetectorInfo[]; options: Options; onOptions: (o: Options) => void }) {
  const [ir, setIr] = useState<File | null>(null);
  const [rgb, setRgb] = useState<File | null>(null);
  const [result, setResult] = useState<PairResult | null>(null);
  const [align, setAlign] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const irUrl = usePreview(ir);
  const rgbUrl = usePreview(rgb);
  const ready = props.detectors.some((d) => d.ready);

  const choose = (set: (file: File | null) => void) => (file: File | null) => {
    set(file);
    setResult(null);
    setError(null);
  };

  const detect = async () => {
    if (!rgb) return;
    setBusy(true);
    setError(null);
    try {
      setResult(await api.detectPair(ir, rgb, { ...props.options, align: align ? "auto" : "off" }));
    } catch (e) {
      setResult(null);
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };

  const inputs = [
    { text: "Thermal image (IR)", file: ir, url: irUrl, onFile: choose(setIr), view: result?.alignment ? thermalView(result.alignment) : undefined },
    { text: "Visible image (RGB)", file: rgb, url: rgbUrl, onFile: choose(setRgb), view: undefined },
  ];
  return (
    <div className="columns">
      <section className="side">
        {inputs.map(({ text, onFile }) => (
          <label key={text}>
            {text}
            <input type="file" accept="image/*" disabled={busy} onChange={(e) => onFile(e.target.files?.[0] ?? null)} />
          </label>
        ))}
        {rgb && !ir ? (
          <p className="warning" role="note">
            No thermal image: only droppings, weeds and reflections will be looked for. Hotspots and diode faults cannot be seen
            in a colour photo.
          </p>
        ) : (
          <label className="check">
            <input type="checkbox" checked={align} disabled={busy} onChange={(e) => setAlign(e.target.checked)} />
            Align the thermal image to the visible one
          </label>
        )}
        {ir && !align && (
          <p className="muted">The pair must be registered already: the thermal image warped onto the visible one, same size.</p>
        )}
        <OptionsPanel paired detectors={props.detectors} value={props.options} onChange={props.onOptions} disabled={busy} />
        <button className="primary" onClick={detect} disabled={!rgb || (ir !== null && !ready) || busy}>
          {busy ? "Detecting…" : "Run detection"}
        </button>
        {!ready && <p className="warning">The server has no weights for a pair detector: it can only search visible images.</p>}
        <ErrorNote message={error} />
      </section>
      <section className="main">
        {result?.warnings.map((text) => (
          <p key={text} className="warning" role="status">
            {text}
          </p>
        ))}
        <div className="pair">
          {inputs.map(
            ({ text, file, url, view }) =>
              url && (
                <BoxOverlay
                  key={text}
                  width={result?.width ?? 1}
                  height={result?.height ?? 1}
                  detections={result?.detections ?? []}
                  view={view}
                >
                  <img src={url} alt={file?.name ?? text} />
                </BoxOverlay>
              ),
          )}
        </div>
        {result && (
          <>
            <p>
              {result.recoloured ? "Thermal image: grayscale, recoloured for the model · " : ""}
              {result.width}×{result.height} · {describeAlignment(result)} ·{" "}
              {Object.entries(result.counts)
                .map(([name, n]) => `${name} ×${n}`)
                .join(", ") || "nothing found"}
            </p>
            <DetectionTable detections={result.detections} />
          </>
        )}
        {!irUrl && !rgbUrl && (
          <p className="muted">Choose a thermal and a visible picture of the same panels, or the visible one alone.</p>
        )}
      </section>
    </div>
  );
}
