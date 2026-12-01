import { useEffect, useState } from "react";
import { api, DEFAULT_OPTIONS, DEFAULT_PAIR_OPTIONS, getApiKey, setApiKey, type DetectorInfo, type Options } from "./api";
import { CameraTab } from "./components/CameraTab";
import { ImageTab } from "./components/ImageTab";
import { PairTab } from "./components/PairTab";
import { ErrorNote, errorText } from "./components/shared";
import { StreamTab } from "./components/StreamTab";
import { VideoTab } from "./components/VideoTab";

const TABS = [
  { key: "image", label: "Image", Tab: ImageTab, paired: false },
  { key: "pair", label: "Thermal + visible", Tab: PairTab, paired: true },
  { key: "video", label: "Video", Tab: VideoTab, paired: false },
  { key: "stream", label: "Live stream", Tab: StreamTab, paired: false },
  { key: "camera", label: "Camera", Tab: CameraTab, paired: false },
] as const;

type TabKey = (typeof TABS)[number]["key"];

/** Start on a detector that can actually run, if the current choice cannot. */
function runnable(options: Options, detectors: DetectorInfo[]): Options {
  const ready = detectors.filter((d) => d.ready);
  return ready.length && !ready.some((d) => d.key === options.detector) ? { ...options, detector: ready[0]!.key } : options;
}

export function App() {
  const [tab, setTab] = useState<TabKey>("image");
  const [detectors, setDetectors] = useState<DetectorInfo[] | null>(null);
  const [options, setOptions] = useState<Options>(DEFAULT_OPTIONS);
  const [pairOptions, setPairOptions] = useState<Options>(DEFAULT_PAIR_OPTIONS);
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
        setOptions((o) => runnable(o, found.filter((d) => !d.paired)));
        setPairOptions((o) => runnable(o, found.filter((d) => d.paired)));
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

  const { Tab: Current, paired } = TABS.find((t) => t.key === tab)!;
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
          <Current
            detectors={detectors.filter((d) => d.paired === paired)}
            options={paired ? pairOptions : options}
            onOptions={paired ? setPairOptions : setOptions}
          />
        ) : (
          !error && <p className="muted">Loading…</p>
        )}
      </main>
    </>
  );
}
