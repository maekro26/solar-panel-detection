import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { DETECTORS, FakeWebSocket, frameEvent, json, mockFetch, OPTIONS, type Call } from "../test/helpers";
import { CameraTab } from "./CameraTab";

const STREAM = { id: "c1", kind: "push", name: "browser camera", source: null, state: "idle" };

function camera() {
  const track = { stop: vi.fn() };
  const media = { getTracks: () => [track] } as unknown as MediaStream;
  const getUserMedia = vi.fn().mockResolvedValue(media);
  vi.stubGlobal("navigator", { mediaDevices: { getUserMedia } });
  return { track, getUserMedia };
}

const server = () => mockFetch(({ method }: Call) => (method === "DELETE" ? json(null, 204) : json(STREAM, 201)));

async function start() {
  const view = render(<CameraTab detectors={DETECTORS} options={OPTIONS} onOptions={() => undefined} />);
  const user = userEvent.setup();
  await user.click(screen.getByRole("button", { name: "Start camera" }));
  return { user, ...view };
}

let drawn: { width: number; height: number }[];

beforeEach(() => {
  FakeWebSocket.install();
  drawn = [];
  // jsdom has no camera, no video decoding and no canvas: give it just enough of each.
  vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
  Object.defineProperty(HTMLVideoElement.prototype, "videoWidth", { configurable: true, get: () => 2560 });
  Object.defineProperty(HTMLVideoElement.prototype, "videoHeight", { configurable: true, get: () => 1440 });
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({ drawImage: vi.fn() } as unknown as CanvasRenderingContext2D);
  vi.spyOn(HTMLCanvasElement.prototype, "toBlob").mockImplementation(function (this: HTMLCanvasElement, callback, type) {
    drawn.push({ width: this.width, height: this.height });
    callback(new Blob(["jpeg"], { type }));
  });
});

describe("CameraTab", () => {
  it("opens the camera, makes a push stream and sends the first frame once connected", async () => {
    const { getUserMedia } = camera();
    const calls = server();
    await start();
    expect(await screen.findByRole("button", { name: "Stop camera" })).toBeInTheDocument();
    expect(getUserMedia).toHaveBeenCalledWith({ video: { facingMode: "environment" }, audio: false });
    expect(JSON.parse(calls[0]!.init.body as string)).toEqual({ kind: "push", name: "browser camera", options: OPTIONS });

    const socket = FakeWebSocket.last();
    expect(socket.url).toBe(`ws://${window.location.host}/ws/streams/c1/ingest`);
    expect(socket.sent).toHaveLength(0); // nothing goes out before the socket is open
    act(() => socket.open());
    expect(socket.sent).toHaveLength(1);
    expect((socket.sent[0] as Blob).type).toBe("image/jpeg");
    expect(drawn[0]).toEqual({ width: 1280, height: 720 }); // a 2560x1440 camera is scaled down before sending
  });

  it("draws each answer and only then sends the next frame", async () => {
    camera();
    server();
    await start();
    await screen.findByRole("button", { name: "Stop camera" });
    const socket = FakeWebSocket.last();
    act(() => socket.open());

    act(() => socket.message(frameEvent(0)));
    expect(screen.getByRole("img", { name: "1 detections" })).toHaveAttribute("viewBox", "0 0 160 120");
    expect(screen.getByText(/Frame 1 · thermal · 160×120/)).toBeInTheDocument();
    expect(socket.sent).toHaveLength(2);

    act(() => socket.message(frameEvent(1, [])));
    expect(screen.getByRole("img", { name: "0 detections" })).toBeInTheDocument();
    expect(socket.sent).toHaveLength(3);
  });

  it("shows a frame error and keeps going", async () => {
    camera();
    server();
    await start();
    await screen.findByRole("button", { name: "Stop camera" });
    const socket = FakeWebSocket.last();
    act(() => socket.open());
    act(() => socket.message({ type: "error", detail: "frame larger than 8 MiB" }));
    expect(screen.getByRole("alert")).toHaveTextContent("frame larger than 8 MiB");
    expect(socket.sent).toHaveLength(2);
  });

  it("switches the camera off and stops the stream on Stop", async () => {
    const { track } = camera();
    const calls = server();
    const { user } = await start();
    const socket = FakeWebSocket.last();
    act(() => socket.open());
    act(() => socket.message(frameEvent(0)));
    await user.click(await screen.findByRole("button", { name: "Stop camera" }));

    expect(track.stop).toHaveBeenCalled();
    expect(socket.readyState).toBe(FakeWebSocket.CLOSED);
    await waitFor(() => expect(calls.map((c) => `${c.method} ${c.url}`)).toContain("DELETE /api/v1/streams/c1"));
    expect(screen.getByRole("button", { name: "Start camera" })).toBeEnabled();
    expect(screen.getByRole("img", { name: "0 detections" })).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument(); // our own close is not an error

    const sent = socket.sent.length;
    act(() => socket.message(frameEvent(1)));
    expect(socket.sent).toHaveLength(sent); // a late answer must not restart the sending
  });

  it("switches the camera off when the tab is left", async () => {
    const { track } = camera();
    const calls = server();
    const { unmount } = await start();
    await screen.findByRole("button", { name: "Stop camera" });
    unmount();
    expect(track.stop).toHaveBeenCalled();
    await waitFor(() => expect(calls.some((c) => c.method === "DELETE")).toBe(true));
  });

  it("stops and says so when the server closes the connection", async () => {
    const { track } = camera();
    server();
    await start();
    await screen.findByRole("button", { name: "Stop camera" });
    act(() => FakeWebSocket.last().close());
    expect(screen.getByRole("alert")).toHaveTextContent("The connection to the server was closed.");
    expect(track.stop).toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Start camera" })).toBeInTheDocument();
  });

  it("explains a refused camera permission", async () => {
    const getUserMedia = vi.fn().mockRejectedValue(new DOMException("denied", "NotAllowedError"));
    vi.stubGlobal("navigator", { mediaDevices: { getUserMedia } });
    const calls = server();
    await start();
    expect(await screen.findByRole("alert")).toHaveTextContent("Camera access was not allowed.");
    expect(calls).toHaveLength(0); // no stream is made without a camera
  });

  it("explains a browser without camera access", async () => {
    vi.stubGlobal("navigator", {});
    await start();
    expect(await screen.findByRole("alert")).toHaveTextContent("needs HTTPS or localhost");
  });

  it("switches the camera off again when the server refuses the stream", async () => {
    const { track } = camera();
    mockFetch(() => json({ detail: "8 streams are already open; stop one first" }, 429));
    await start();
    expect(await screen.findByRole("alert")).toHaveTextContent("8 streams are already open");
    expect(track.stop).toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Start camera" })).toBeEnabled();
  });
});
