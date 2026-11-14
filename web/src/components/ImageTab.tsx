import { useEffect, useMemo, useState } from "react";
import { api, type DetectorInfo, type ImageResult, type Options } from "../api";
import { BoxOverlay, DetectionTable, ErrorNote, errorText, OptionsPanel } from "./shared";

/** One picture in, boxes out. */
export function ImageTab(props: { detectors: DetectorInfo[]; options: Options; onOptions: (o: Options) => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [result, setResult] = useState<ImageResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const preview = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  useEffect(() => {
    if (preview) return () => URL.revokeObjectURL(preview);
  }, [preview]);

  const choose = (chosen: File | null) => {
    setFile(chosen);
    setResult(null);
    setError(null);
  };

  const detect = async () => {
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      setResult(await api.detectImage(file, props.options));
    } catch (e) {
      setResult(null);
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="columns">
      <section className="side">
        <label>
          Image (thermal or visible)
          <input type="file" accept="image/*" onChange={(e) => choose(e.target.files?.[0] ?? null)} />
        </label>
        <OptionsPanel detectors={props.detectors} value={props.options} onChange={props.onOptions} disabled={busy} />
        <button className="primary" onClick={detect} disabled={!file || busy}>
          {busy ? "Detecting…" : "Run detection"}
        </button>
        <ErrorNote message={error} />
      </section>
      <section className="main">
        {preview && (
          <BoxOverlay width={result?.width ?? 1} height={result?.height ?? 1} detections={result?.detections ?? []}>
            <img src={preview} alt={file?.name ?? "upload"} />
          </BoxOverlay>
        )}
        {result && (
          <>
            <p>
              Input: <strong>{result.modality === "ir" ? "thermal" : "visible"}</strong>
              {result.recoloured ? " (grayscale, recoloured for the model)" : ""} · {result.width}×{result.height} ·{" "}
              {Object.entries(result.counts)
                .map(([name, n]) => `${name} ×${n}`)
                .join(", ") || "nothing found"}
            </p>
            <DetectionTable detections={result.detections} />
          </>
        )}
        {!preview && <p className="muted">Choose a drone frame or a close-up photo of a panel.</p>}
      </section>
    </div>
  );
}
