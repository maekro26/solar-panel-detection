import { useEffect, useRef, useState } from "react";
import { api, type DetectorInfo, type JobInfo, type Options } from "../api";
import { ErrorNote, errorText, OptionsPanel } from "./shared";

export const POLL_MS = 1000;
const FINISHED = ["done", "failed", "cancelled"];

/** Upload a video, wait for the background job, show the annotated copy and the per-class summary. */
export function VideoTab(props: {
  detectors: DetectorInfo[];
  options: Options;
  onOptions: (o: Options) => void;
  pollMs?: number;
}) {
  const pollMs = props.pollMs ?? POLL_MS;
  const [file, setFile] = useState<File | null>(null);
  const [stride, setStride] = useState(2);
  const [maxSeconds, setMaxSeconds] = useState(30);
  const [minHits, setMinHits] = useState(3);
  const [job, setJob] = useState<JobInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const jobId = job?.id;
  const waiting = job !== null && !FINISHED.includes(job.state);

  useEffect(() => {
    if (!jobId || !waiting) return;
    let cancelled = false;
    const poll = async () => {
      try {
        const next = await api.job(jobId);
        if (cancelled) return;
        setJob(next);
        if (!FINISHED.includes(next.state)) timer.current = setTimeout(poll, pollMs);
      } catch (e) {
        if (!cancelled) setError(errorText(e));
      }
    };
    timer.current = setTimeout(poll, pollMs);
    return () => {
      cancelled = true;
      if (timer.current) clearTimeout(timer.current);
    };
  }, [jobId, waiting, pollMs]);

  const submit = async () => {
    if (!file) return;
    setSending(true);
    setError(null);
    setJob(null);
    try {
      setJob(await api.submitVideo(file, { ...props.options, stride, max_seconds: maxSeconds, min_hits: minHits }));
    } catch (e) {
      setError(errorText(e));
    } finally {
      setSending(false);
    }
  };

  const busy = sending || waiting;
  const result = job?.result;
  return (
    <div className="columns">
      <section className="side">
        <label>
          Video (MP4, MOV, MKV, WebM, AVI)
          <input type="file" accept="video/*" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        </label>
        <OptionsPanel detectors={props.detectors} value={props.options} onChange={props.onOptions} disabled={busy} />
        <fieldset className="options" disabled={busy}>
          <legend>Video</legend>
          <label>
            Detect on every Nth frame
            <input type="number" min={1} max={30} value={stride} onChange={(e) => setStride(Number(e.target.value))} />
          </label>
          <label>
            Process at most (seconds)
            <input type="number" min={1} max={3600} value={maxSeconds} onChange={(e) => setMaxSeconds(Number(e.target.value))} />
          </label>
          <label>
            Count a defect once seen in N frames
            <input type="number" min={1} max={30} value={minHits} onChange={(e) => setMinHits(Number(e.target.value))} />
          </label>
        </fieldset>
        <button className="primary" onClick={submit} disabled={!file || busy}>
          {sending ? "Uploading…" : waiting ? "Processing…" : "Process video"}
        </button>
        <ErrorNote message={error} />
      </section>
      <section className="main">
        {job && waiting && (
          <p>
            {job.filename}: {job.state} <progress value={job.progress} max={1} aria-label="progress" />{" "}
            {Math.round(job.progress * 100)}%
          </p>
        )}
        {job?.state === "failed" && <ErrorNote message={job.error ?? "The video could not be processed."} />}
        {job?.state === "done" && result && (
          <>
            {result.annotated && <video controls src={api.annotatedUrl(job.id)} aria-label="annotated video" />}
            {result.warnings.map((warning) => (
              <p className="warning" key={warning}>
                {warning}
              </p>
            ))}
            <p>
              {result.width}×{result.height} at {result.fps.toFixed(1)} fps · {result.frames_processed} of {result.frames_read}{" "}
              frames detected ({result.duration_s.toFixed(1)} s) · input:{" "}
              <strong>{result.modality === "ir" ? "thermal" : "visible"}</strong>
              {result.recoloured ? " (grayscale, recoloured)" : ""}
            </p>
            {result.classes.length === 0 ? (
              <p className="muted">No defects detected.</p>
            ) : (
              <table>
                <thead>
                  <tr>
                    <th>Defect type</th>
                    <th>Frames with it</th>
                    <th>Max at once</th>
                    <th>Unique (approx.)</th>
                    <th>Mean confidence</th>
                  </tr>
                </thead>
                <tbody>
                  {result.classes.map((c) => (
                    <tr key={c.cls}>
                      <td>{c.cls}</td>
                      <td>
                        {c.frames} / {result.frames_processed}
                      </td>
                      <td>{c.max_at_once}</td>
                      <td>{c.unique}</td>
                      <td>{c.mean_conf.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
            <p className="muted">
              Unique counts come from a simple tracker without camera-motion compensation: a fast pan can count one defect
              more than once.
            </p>
          </>
        )}
        {!job && <p className="muted">Upload a flight recording. It is processed in the background.</p>}
      </section>
    </div>
  );
}
