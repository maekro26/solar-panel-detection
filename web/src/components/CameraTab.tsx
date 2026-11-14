import { useEffect, useRef, useState } from "react";
import { api, type DetectorInfo, type FrameEvent, type Options, type StreamEvent } from "../api";
import { BoxOverlay, DetectionTable, ErrorNote, errorText, OptionsPanel } from "./shared";

const JPEG_QUALITY = 0.8;
const MAX_SIDE = 1280; // the server scales down to this anyway; sending more only costs bandwidth

interface Session {
  id: string;
  socket: WebSocket;
  media: MediaStream;
}

/** Close the socket, switch the camera off and stop the stream on the server. */
function release(session: { current: Session | null }) {
  const current = session.current;
  session.current = null;
  if (!current) return;
  current.socket.close();
  current.media.getTracks().forEach((track) => track.stop());
  api.stopStream(current.id).catch(() => undefined); // already gone is fine
}

/** Send this device's camera to the server, frame by frame, and draw what comes back over the picture. */
export function CameraTab(props: { detectors: DetectorInfo[]; options: Options; onOptions: (o: Options) => void }) {
  const [running, setRunning] = useState(false);
  const [starting, setStarting] = useState(false);
  const [frame, setFrame] = useState<FrameEvent | null>(null);
  const [error, setError] = useState<string | null>(null);
  const video = useRef<HTMLVideoElement>(null);
  const session = useRef<Session | null>(null);

  useEffect(() => () => release(session), []);

  /** Grab the current picture and send it. The next one goes out when the answer to this one is in: the camera never
   * runs ahead of the model. */
  const sendFrame = (current: Session) => {
    const element = video.current;
    if (session.current !== current || !element || current.socket.readyState !== WebSocket.OPEN) return;
    const scale = Math.min(1, MAX_SIDE / Math.max(element.videoWidth, element.videoHeight, 1));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(element.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(element.videoHeight * scale));
    canvas.getContext("2d")?.drawImage(element, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(
      (blob) => {
        if (blob && session.current === current && current.socket.readyState === WebSocket.OPEN) current.socket.send(blob);
      },
      "image/jpeg",
      JPEG_QUALITY,
    );
  };

  const start = async () => {
    setStarting(true);
    setError(null);
    setFrame(null);
    let media: MediaStream | null = null;
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("This browser cannot open a camera (it needs HTTPS or localhost).");
      media = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
      if (video.current) {
        video.current.srcObject = media;
        await video.current.play().catch(() => undefined); // autoplay can be refused; the frames are still readable
      }
      const created = await api.pushStream(props.options, "browser camera");
      // No await between opening the socket and attaching its handlers: "open" must not fire unheard.
      const socket = new WebSocket(api.ingestUrl(created.id));
      const current: Session = { id: created.id, socket, media };
      session.current = current;
      socket.onopen = () => sendFrame(current);
      socket.onmessage = (message: MessageEvent<string>) => {
        const event = JSON.parse(message.data) as StreamEvent;
        if (event.type === "frame") setFrame(event);
        else if (event.type === "error") setError(event.detail);
        sendFrame(current);
      };
      socket.onclose = () => {
        if (session.current === current) {
          release(session);
          setRunning(false);
          setError((e) => e ?? "The connection to the server was closed.");
        }
      };
      setRunning(true);
    } catch (e) {
      media?.getTracks().forEach((track) => track.stop());
      release(session);
      setError(e instanceof DOMException && e.name === "NotAllowedError" ? "Camera access was not allowed." : errorText(e));
    } finally {
      setStarting(false);
    }
  };

  const stop = () => {
    release(session);
    setRunning(false);
    setFrame(null);
  };

  return (
    <div className="columns">
      <section className="side">
        <p className="muted">
          Uses this device&rsquo;s camera. Frames are sent to the server as fast as it answers; nothing is stored.
        </p>
        <OptionsPanel detectors={props.detectors} value={props.options} onChange={props.onOptions} disabled={running || starting} />
        {running ? (
          <button onClick={stop}>Stop camera</button>
        ) : (
          <button className="primary" onClick={start} disabled={starting}>
            {starting ? "Starting…" : "Start camera"}
          </button>
        )}
        <ErrorNote message={error} />
      </section>
      <section className="main">
        <BoxOverlay width={frame?.width ?? 1} height={frame?.height ?? 1} detections={running ? (frame?.detections ?? []) : []}>
          <video ref={video} muted playsInline aria-label="camera preview" hidden={!running} />
        </BoxOverlay>
        {running && frame && (
          <>
            <p>
              Frame {frame.index + 1} · {frame.modality === "ir" ? "thermal" : "visible"} · {frame.width}×{frame.height}
            </p>
            <DetectionTable detections={frame.detections} />
          </>
        )}
        {!running && <p className="muted">Start the camera to detect on what it sees.</p>}
      </section>
    </div>
  );
}
