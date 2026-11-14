import { useEffect, useRef, useState } from "react";
import { api, type DetectorInfo, type FrameEvent, type Options, type StreamEvent, type StreamInfo } from "../api";
import { DetectionTable, ErrorNote, errorText, OptionsPanel } from "./shared";

interface Live {
  id: string;
  socket: WebSocket;
}

/** Close the event socket and stop the stream on the server. */
function release(live: { current: Live | null }) {
  const current = live.current;
  live.current = null;
  if (!current) return;
  current.socket.close();
  api.stopStream(current.id).catch(() => undefined); // already gone is fine
}

/** Watch a live stream the server pulls from a URL: a drone feed, an IP camera, the MediaMTX relay. */
export function StreamTab(props: { detectors: DetectorInfo[]; options: Options; onOptions: (o: Options) => void }) {
  const [url, setUrl] = useState("");
  const [stream, setStream] = useState<StreamInfo | null>(null);
  const [frame, setFrame] = useState<FrameEvent | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const live = useRef<Live | null>(null);
  useEffect(() => () => release(live), []); // leaving the tab stops the stream on the server too

  const start = async () => {
    setStarting(true);
    setError(null);
    setFrame(null);
    try {
      const created = await api.pullStream(url.trim(), props.options);
      const socket = new WebSocket(api.eventsUrl(created.id));
      live.current = { id: created.id, socket };
      socket.onmessage = (message: MessageEvent<string>) => {
        const event = JSON.parse(message.data) as StreamEvent;
        if (event.type === "frame") {
          setFrame(event);
          setStatus("running");
        } else if (event.type === "hello") {
          setStatus(event.stream.state);
        } else if (event.type === "end") {
          setStatus(event.state);
          if (event.state === "error") setError(event.error ?? "The stream failed.");
        }
      };
      socket.onclose = () => setStatus((s) => (s === "ended" || s === "error" || s === "stopped" ? s : "disconnected"));
      setStream(created);
      setStatus(created.state);
    } catch (e) {
      setError(errorText(e));
    } finally {
      setStarting(false);
    }
  };

  const stop = () => {
    release(live);
    setStream(null);
    setStatus(null);
  };

  return (
    <div className="columns">
      <section className="side">
        <label>
          Stream URL
          <input
            type="url"
            placeholder="rtsp://mediamtx:8554/drone1"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            disabled={stream !== null}
          />
        </label>
        <p className="muted">
          RTSP, RTMP, SRT or HTTP(S). A drone that can only publish (DJI: “RTMP live”) sends to the relay at{" "}
          <code>rtmp://&lt;this-host&gt;:1935/drone1?user=&lt;user&gt;&amp;pass=&lt;password&gt;</code> (the publish login from the
          server&rsquo;s <code>.env</code>); watch it here as <code>rtsp://mediamtx:8554/drone1</code>.
        </p>
        <OptionsPanel detectors={props.detectors} value={props.options} onChange={props.onOptions} disabled={stream !== null} />
        {stream ? (
          <button onClick={stop}>Stop</button>
        ) : (
          <button className="primary" onClick={start} disabled={!url.trim() || starting}>
            {starting ? "Connecting…" : "Start"}
          </button>
        )}
        <ErrorNote message={error} />
      </section>
      <section className="main">
        {stream ? (
          <>
            <p>
              <strong>{stream.name}</strong> · {stream.source} · <span data-testid="stream-status">{status}</span>
              {frame ? ` · frame ${frame.index + 1} · ${frame.modality === "ir" ? "thermal" : "visible"}` : ""}
            </p>
            <img className="live" src={api.mjpegUrl(stream.id)} alt="annotated live stream" />
            {frame && <DetectionTable detections={frame.detections} />}
          </>
        ) : (
          <p className="muted">Enter the address of a live video stream.</p>
        )}
      </section>
    </div>
  );
}
