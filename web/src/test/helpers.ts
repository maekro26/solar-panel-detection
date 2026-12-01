// Stand-ins for the browser pieces the app talks to: fetch and WebSocket.
import { vi } from "vitest";
import type { Detection, DetectorInfo, FrameEvent, Options } from "../api";

export const OPTIONS: Options = { detector: "dmpv-yolov8n", modality: "auto", conf: 0.25, iou: 0.7, show_all: false };

export const DETECTORS: DetectorInfo[] = [
  { key: "dmpv-yolov8n", label: "Drone frame · YOLOv8n", kind: "dmpv", classes: ["Single Hotspot"], modalities: ["ir", "rgb"], paired: false, ready: true },
  { key: "dmpv-yolo12n", label: "Drone frame · YOLO12n", kind: "dmpv", classes: ["Single Hotspot"], modalities: [], paired: false, ready: false },
  { key: "closeup-yolov8n", label: "Close-up photo · YOLOv8n", kind: "closeup", classes: ["dusty"], modalities: ["rgb"], paired: false, ready: true },
  { key: "pair-yolov8n", label: "Thermal + visible · YOLOv8n", kind: "dmpv", classes: ["Single Hotspot"], modalities: [], paired: true, ready: true },
  { key: "pair-yolo12n", label: "Thermal + visible · YOLO12n", kind: "dmpv", classes: ["Single Hotspot"], modalities: [], paired: true, ready: false },
];

export const HOTSPOT: Detection = { box: [10, 20, 50, 80], cls: "Single Hotspot", conf: 0.9, track_id: 1 };
export const DROPPING: Detection = { box: [60, 60, 100, 100], cls: "Bird Droppings", conf: 0.95, track_id: null };

export function frameEvent(index: number, detections: Detection[] = [HOTSPOT]): FrameEvent {
  return { type: "frame", index, ts: 1_700_000_000 + index, time_s: null, duration_s: null, modality: "ir", width: 160, height: 120, detections };
}

export function json(body: unknown, status = 200): Response {
  return new Response(status === 204 ? null : JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

export interface Call {
  method: string;
  url: string;
  init: RequestInit;
}

/** Replace fetch. The handler gets "METHOD /path" and answers; every call is recorded. */
export function mockFetch(handler: (call: Call) => Response | Promise<Response>) {
  const calls: Call[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
      const call = { method: init.method ?? "GET", url: String(input), init };
      calls.push(call);
      return handler(call);
    }),
  );
  return calls;
}

export class FakeWebSocket {
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSING = 2;
  static CLOSED = 3;
  static instances: FakeWebSocket[] = [];

  readyState = FakeWebSocket.CONNECTING;
  sent: unknown[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((event: { data: string }) => void) | null = null;
  onclose: (() => void) | null = null;

  constructor(readonly url: string) {
    FakeWebSocket.instances.push(this);
  }

  send(data: unknown) {
    this.sent.push(data);
  }

  close() {
    if (this.readyState === FakeWebSocket.CLOSED) return;
    this.readyState = FakeWebSocket.CLOSED;
    this.onclose?.();
  }

  // What the server side would do:
  open() {
    this.readyState = FakeWebSocket.OPEN;
    this.onopen?.();
  }

  message(event: object) {
    this.onmessage?.({ data: JSON.stringify(event) });
  }

  static install() {
    FakeWebSocket.instances = [];
    vi.stubGlobal("WebSocket", FakeWebSocket);
  }

  static last(): FakeWebSocket {
    const socket = FakeWebSocket.instances.at(-1);
    if (!socket) throw new Error("no WebSocket was opened");
    return socket;
  }
}
