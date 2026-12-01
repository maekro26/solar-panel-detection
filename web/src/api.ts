// The backend API: types and calls. Everything goes through same-origin /api and /ws (proxied by nginx or Vite).

export type Modality = "ir" | "rgb";
export type ModalityChoice = "auto" | Modality;

export interface Detection {
  box: [number, number, number, number]; // x1, y1, x2, y2 in pixels of the processed frame
  cls: string;
  conf: number;
  track_id: number | null;
}

export interface DetectorInfo {
  key: string;
  label: string;
  kind: string;
  classes: string[];
  modalities: Modality[];
  paired: boolean; // takes a thermal and a visible image together, not one image
  ready: boolean;
}

export interface Options {
  detector: string;
  modality: ModalityChoice;
  conf: number;
  iou: number;
  show_all: boolean;
}

export type PairOptions = Pick<Options, "detector" | "conf" | "iou"> & { align: "auto" | "off" };

export interface VideoOptions extends Options {
  stride: number;
  max_seconds: number;
  min_hits: number;
}

export interface ImageResult {
  width: number;
  height: number;
  modality: Modality;
  recoloured: boolean;
  detector: string;
  detections: Detection[];
  counts: Record<string, number>;
}

export interface PairResult {
  mode: "pair" | "visible_only"; // visible_only: there was no thermal picture
  width: number;
  height: number;
  recoloured: boolean;
  detector: string;
  detections: Detection[];
  counts: Record<string, number>;
  not_checked: string[]; // classes nothing can be said about
  warnings: string[];
  alignment: PairAlignment | null;
}

export interface PairAlignment {
  state: "aligned" | "registered" | "failed" | "off";
  score: number | null;
  margin: number | null;
  ir_size: [number, number]; // of the thermal picture as uploaded
  matrix: [number[], number[]]; // 2x3: pixel of that picture -> pixel of the width x height frame
  searched: [number, number, number, number]; // x1, y1, x2, y2 in the frame: what both pictures show
}

export interface ClassSummary {
  cls: string;
  frames: number;
  max_at_once: number;
  unique: number;
  mean_conf: number;
}

export interface TrackSummary {
  id: number;
  cls: string;
  first_s: number;
  last_s: number;
  hits: number;
  max_conf: number;
}

export interface VideoResult {
  width: number;
  height: number;
  fps: number;
  modality: Modality;
  recoloured: boolean;
  frames_read: number;
  frames_processed: number;
  duration_s: number;
  classes: ClassSummary[];
  tracks: TrackSummary[];
  annotated: boolean;
  warnings: string[];
}

/** Totals of a video that was played live, over the frames that were detected. */
export interface PlayedSummary {
  fps: number;
  played_s: number;
  duration_s: number | null;
  frames_read: number;
  frames_processed: number;
  behind_s: number; // how far playback fell behind real time at worst
  cut_short: boolean; // longer than the server plays
  modality: Modality | null;
  recoloured: boolean;
  classes: ClassSummary[];
  tracks: TrackSummary[];
}

export type JobState = "queued" | "running" | "done" | "failed" | "cancelled";

export interface JobInfo {
  id: string;
  filename: string;
  state: JobState;
  progress: number;
  error: string | null;
  result: VideoResult | null;
}

export type StreamState = "starting" | "running" | "reconnecting" | "idle" | "ended" | "error" | "stopped";

export interface StreamInfo {
  id: string;
  kind: "pull" | "push" | "file";
  name: string;
  source: string | null;
  state: StreamState;
  modality: Modality | null;
  frames_in: number;
  frames_processed: number;
  last_error: string | null;
  duration_s: number | null; // of a video, once it is open
}

export interface FrameEvent {
  type: "frame";
  index: number;
  ts: number;
  time_s: number | null; // position in a video, and its length
  duration_s: number | null;
  modality: Modality;
  width: number;
  height: number;
  detections: Detection[];
}

export type StreamEvent =
  | { type: "hello"; stream: StreamInfo }
  | FrameEvent
  | { type: "end"; state: StreamState; error: string | null; summary: PlayedSummary | null }
  | { type: "error"; detail: string };

export const DEFAULT_OPTIONS: Options = { detector: "dmpv-yolov8n", modality: "auto", conf: 0.25, iou: 0.7, show_all: false };
export const DEFAULT_PAIR_OPTIONS: Options = { ...DEFAULT_OPTIONS, detector: "pair-yolov8n" };

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

// ---- API key: only needed when the server sets PV_API_KEY. Kept in this browser. ----

const KEY_STORE = "pv.apiKey";

export function getApiKey(): string {
  try {
    return localStorage.getItem(KEY_STORE) ?? "";
  } catch {
    return ""; // storage can be blocked (private windows); the app works without it
  }
}

export function setApiKey(key: string): void {
  try {
    if (key) localStorage.setItem(KEY_STORE, key);
    else localStorage.removeItem(KEY_STORE);
  } catch {
    // see getApiKey
  }
}

/** For URLs a browser fetches itself (<img>, <video>, WebSocket), where no header can be set. */
function withKey(path: string): string {
  const key = getApiKey();
  return key ? `${path}${path.includes("?") ? "&" : "?"}api_key=${encodeURIComponent(key)}` : path;
}

/** The server's `detail` is a sentence, or a list of validation problems. */
export function describeError(detail: unknown, fallback: string): string {
  if (typeof detail === "string" && detail) return detail;
  if (Array.isArray(detail)) {
    const parts = detail.map((item: { loc?: unknown[]; msg?: string }) =>
      [item.loc?.filter((part) => part !== "body").join("."), item.msg].filter(Boolean).join(": "),
    );
    if (parts.length) return parts.join("; ");
  }
  return fallback;
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  const key = getApiKey();
  if (key) headers.set("X-API-Key", key);
  let response: Response;
  try {
    response = await fetch(path, { ...init, headers });
  } catch {
    throw new ApiError(0, "The server cannot be reached.");
  }
  if (!response.ok) {
    const body: { detail?: unknown } | null = await response.json().catch(() => null);
    throw new ApiError(response.status, describeError(body?.detail, `The server answered ${response.status}.`));
  }
  return response.status === 204 ? (undefined as T) : ((await response.json()) as T);
}

function upload(file: Blob, name: string, options: object): FormData {
  const form = new FormData();
  form.append("file", file, name);
  form.append("options", JSON.stringify(options));
  return form;
}

function json(body: object): RequestInit {
  return { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

function socketUrl(path: string): string {
  const scheme = window.location.protocol === "https:" ? "wss" : "ws";
  return `${scheme}://${window.location.host}${withKey(path)}`;
}

export const api = {
  detectors: () => request<DetectorInfo[]>("/api/v1/detectors"),

  detectImage: (file: File, options: Options) =>
    request<ImageResult>("/api/v1/images", { method: "POST", body: upload(file, file.name, options) }),

  detectPair: (ir: File | null, rgb: File, { detector, conf, iou, align }: PairOptions) => {
    const form = new FormData();
    if (ir) form.append("ir", ir, ir.name);
    form.append("rgb", rgb, rgb.name);
    form.append("options", JSON.stringify({ detector, conf, iou, align }));
    return request<PairResult>("/api/v1/pairs", { method: "POST", body: form });
  },

  submitVideo: (file: File, options: VideoOptions) =>
    request<JobInfo>("/api/v1/videos", { method: "POST", body: upload(file, file.name, options) }),
  playVideo: (file: File, options: Options & { min_hits: number }) =>
    request<StreamInfo>("/api/v1/streams/file", { method: "POST", body: upload(file, file.name, options) }),
  job: (id: string) => request<JobInfo>(`/api/v1/videos/${id}`),
  deleteJob: (id: string) => request<void>(`/api/v1/videos/${id}`, { method: "DELETE" }),
  annotatedUrl: (id: string) => withKey(`/api/v1/videos/${id}/annotated`),

  pullStream: (url: string, options: Options, name?: string) =>
    request<StreamInfo>("/api/v1/streams", json({ kind: "pull", url, name: name || undefined, options })),
  pushStream: (options: Options, name?: string) =>
    request<StreamInfo>("/api/v1/streams", json({ kind: "push", name: name || undefined, options })),
  stopStream: (id: string) => request<void>(`/api/v1/streams/${id}`, { method: "DELETE" }),
  mjpegUrl: (id: string) => withKey(`/api/v1/streams/${id}/mjpeg`),
  eventsUrl: (id: string) => socketUrl(`/ws/streams/${id}`),
  ingestUrl: (id: string) => socketUrl(`/ws/streams/${id}/ingest`),
};
