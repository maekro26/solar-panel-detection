import { useCallback, useEffect, useRef, useState } from "react";
import {
  api,
  type DetectorInfo,
  type FrameEvent,
  type JobInfo,
  type Options,
  type PlayedSummary,
  type StreamEvent,
  type StreamInfo,
} from "../api";
import { ClassTable, DetectionTable, ErrorNote, errorText, OptionsPanel } from "./shared";

export const POLL_MS = 1000;
const FINISHED = ["done", "failed", "cancelled"];

interface Live {
  id: string;
  socket: WebSocket;
  stopped: boolean; // the server has been told
}

export function clock(seconds: number): string {
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

/** Play an uploaded video with detection as if it were live, or make an annotated copy of it in the background. */
export function VideoTab(props: {
  detectors: DetectorInfo[];
  options: Options;
  onOptions: (o: Options) => void;
  pollMs?: number;
}) {
  const pollMs = props.pollMs ?? POLL_MS;
  const [file, setFile] = useState<File | null>(null);
  const [minHits, setMinHits] = useState(3);
  const [error, setError] = useState<string | null>(null);
  const [sending, setSending] = useState(false);

  // ---- live ----
  const [stream, setStream] = useState<StreamInfo | null>(null);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState<FrameEvent | null>(null);
  const [summary, setSummary] = useState<PlayedSummary | null>(null);
  const live = useRef<Live | null>(null);
  const gone = useRef(false);

  /** Close the event socket and remove the video from the server. */
  const release = useCallback(() => {
    const current = live.current;
    live.current = null;
    if (!current) return;
    current.socket.onmessage = current.socket.onclose = null;
    current.socket.close();
    if (!current.stopped) api.stopStream(current.id).catch(() => undefined); // already gone is fine
  }, []);

  useEffect(() => {
    gone.current = false;
    return () => {
      gone.current = true;
      release(); // leaving the tab stops the video on the server too
    };
  }, [release]);

  const reset = () => {
    release();
    setError(null);
    setJob(null);
    setStream(null);
    setPlaying(false);
    setFrame(null);
    setSummary(null);
  };

  const play = async () => {
    if (!file) return;
    reset();
    setSending(true);
    try {
      const created = await api.playVideo(file, { ...props.options, min_hits: minHits });
      if (gone.current) {
        await api.stopStream(created.id).catch(() => undefined);
        return;
      }
      const socket = new WebSocket(api.eventsUrl(created.id));
      live.current = { id: created.id, socket, stopped: false };
      socket.onmessage = (message: MessageEvent<string>) => {
        const event = JSON.parse(message.data) as StreamEvent;
        if (event.type === "frame") {
          setFrame(event);
        } else if (event.type === "end") {
          setSummary(event.summary);
          setPlaying(false);
          if (event.state === "error") setError(event.error ?? "The video could not be played.");
          release();
        }
      };
      socket.onclose = () => {
        setPlaying(false);
        setError("The connection to the server was lost.");
        release();
      };
      setStream(created);
      setPlaying(true);
    } catch (e) {
      setError(errorText(e));
    } finally {
      setSending(false);
    }
  };

  /** The socket stays open: the server answers with the totals so far. */
  const stop = () => {
    if (!live.current || live.current.stopped) return;
    live.current.stopped = true;
    api.stopStream(live.current.id).catch((e: unknown) => setError(errorText(e)));
  };

  // ---- annotated copy ----
  const [stride, setStride] = useState(2);
  const [maxSeconds, setMaxSeconds] = useState(30);
  const [job, setJob] = useState<JobInfo | null>(null);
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
    reset();
    setSending(true);
    try {
      setJob(await api.submitVideo(file, { ...props.options, stride, max_seconds: maxSeconds, min_hits: minHits }));
    } catch (e) {
      setError(errorText(e));
    } finally {
      setSending(false);
    }
  };

  const busy = sending || waiting || playing;
  const result = job?.result;
  const position = summary?.played_s ?? frame?.time_s ?? 0;
  const total = frame?.duration_s ?? summary?.duration_s ?? null;
  return (
    <div className="columns">
      <section className="side">
        <label>
          Video (MP4, MOV, MKV, WebM, AVI)
          <input type="file" accept="video/*" disabled={busy} onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        </label>
        <OptionsPanel detectors={props.detectors} value={props.options} onChange={props.onOptions} disabled={busy} />
        <label>
          Count a defect once seen in N frames
          <input type="number" min={1} max={30} value={minHits} disabled={busy} onChange={(e) => setMinHits(Number(e.target.value))} />
        </label>
        {playing ? (
          <button onClick={stop}>Stop</button>
        ) : (
          <button className="primary" onClick={play} disabled={!file || busy}>
            {sending ? "Uploading…" : "Play with detection"}
          </button>
        )}
        <details>
          <summary>Annotated copy (MP4)</summary>
          <fieldset className="options" disabled={busy}>
            <legend>Made in the background</legend>
            <label>
              Detect on every Nth frame
              <input type="number" min={1} max={30} value={stride} onChange={(e) => setStride(Number(e.target.value))} />
            </label>
            <label>
              Process at most (seconds)
              <input type="number" min={1} max={3600} value={maxSeconds} onChange={(e) => setMaxSeconds(Number(e.target.value))} />
            </label>
            <button onClick={submit} disabled={!file || busy}>
              {waiting ? "Processing…" : "Make annotated copy"}
            </button>
          </fieldset>
        </details>
        <ErrorNote message={error} />
      </section>
      <section className="main">
        {stream && (
          <>
            <p>
              <strong>{stream.name}</strong> · <span data-testid="video-status">{!playing ? "finished" : frame ? "playing" : "starting…"}</span> ·{" "}
              {clock(position)}
              {total !== null && ` / ${clock(total)}`}
              {frame ? ` · ${frame.modality === "ir" ? "thermal" : "visible"}` : ""}{" "}
              {total !== null && <progress value={Math.min(position, total)} max={total} aria-label="position" />}
            </p>
            <img className="live" src={api.mjpegUrl(stream.id)} alt="video with detections" />
            {playing && frame && <DetectionTable detections={frame.detections} />}
          </>
        )}
        {summary && (
          <>
            <p>
              Detected on {summary.frames_processed} of {summary.frames_read} frames ({summary.played_s.toFixed(1)} s played)
              {summary.recoloured ? " · grayscale, recoloured for the model" : ""}
            </p>
            {summary.cut_short && (
              <p className="warning" role="status">
                The video is longer than this server plays. The rest was not searched.
              </p>
            )}
            {summary.behind_s >= 1 && (
              <p className="warning" role="status">
                The server could not decode this video at its own speed: playback fell {summary.behind_s.toFixed(1)} s behind.
              </p>
            )}
            <ClassTable classes={summary.classes} processed={summary.frames_processed} />
          </>
        )}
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
            <ClassTable classes={result.classes} processed={result.frames_processed} />
          </>
        )}
        {(summary ?? result) && (
          <p className="muted">
            Unique counts come from a simple tracker without camera-motion compensation: a fast pan can count one defect more
            than once.
          </p>
        )}
        {!stream && !job && (
          <p className="muted">Choose a flight recording. It plays at its own speed with the detections drawn on it.</p>
        )}
      </section>
    </div>
  );
}
