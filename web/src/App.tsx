import { useEffect, useState } from "react";
import { api, DEFAULT_OPTIONS, getApiKey, setApiKey, type DetectorInfo, type Options } from "./api";
import { CameraTab } from "./components/CameraTab";
import { ImageTab } from "./components/ImageTab";
import { ErrorNote, errorText } from "./components/shared";
import { StreamTab } from "./components/StreamTab";
import { VideoTab } from "./components/VideoTab";

const TABS = [
  { key: "image", label: "Image", Tab: ImageTab },
  { key: "video", label: "Video", Tab: VideoTab },
  { key: "stream", label: "Live stream", Tab: StreamTab },
  { key: "camera", label: "Camera", Tab: CameraTab },
] as const;

type TabKey = (typeof TABS)[number]["key"];

export function App() {
  const [tab, setTab] = useState<TabKey>("image");
  const [detectors, setDetectors] = useState<DetectorInfo[] | null>(null);
  const [options, setOptions] = useState<Options>(DEFAULT_OPTIONS);
  const [error, setError] = useState<string | null>(null);
  const [key, setKey] = useState(getApiKey);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let cancelled = false;
    api
      .detectors()
      .then((found) => {
        if (cancelled) return;
        setDetectors(found);
        setError(null);
        // Start on a detector that can actually run.
        const ready = found.find((d) => d.ready);
        setOptions((o) => (ready && !found.some((d) => d.key === o.detector && d.ready) ? { ...o, detector: ready.key } : o));
      })
      .catch((e: unknown) => {
        if (!cancelled) setError(errorText(e));
      });
    return () => {
      cancelled = true;
    };
  }, [attempt]);

  const saveKey = () => {
    setApiKey(key.trim());
    setAttempt((n) => n + 1);
  };

  const Current = TABS.find((t) => t.key === tab)!.Tab;
  return (
    <>
      <header>
        <h1>PV inspection</h1>
        <form
          className="key"
          onSubmit={(e) => {
            e.preventDefault();
            saveKey();
          }}
        >
          <label>
            API key
            <input type="password" value={key} onChange={(e) => setKey(e.target.value)} placeholder="only if the server asks" autoComplete="off" />
          </label>
          <button type="submit">Use</button>
        </form>
      </header>
      <nav role="tablist">
        {TABS.map((t) => (
          <button key={t.key} role="tab" aria-selected={tab === t.key} onClick={() => setTab(t.key)}>
            {t.label}
          </button>
        ))}
      </nav>
      <main>
        <ErrorNote message={error} />
        {detectors && !detectors.some((d) => d.ready) && (
          <p className="warning" role="status">
            The server has no model weights yet, so nothing can be detected. Copy the trained <code>.pt</code> files into its
            weights folder (see the README).
          </p>
        )}
        {detectors ? (
          <Current detectors={detectors} options={options} onOptions={setOptions} />
        ) : (
          !error && <p className="muted">Loading…</p>
        )}
      </main>
    </>
  );
}
