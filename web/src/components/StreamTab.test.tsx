import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it } from "vitest";
import type { StreamInfo } from "../api";
import { DETECTORS, FakeWebSocket, frameEvent, json, mockFetch, OPTIONS, type Call } from "../test/helpers";
import { StreamTab } from "./StreamTab";

const STREAM: StreamInfo = {
  id: "s1",
  kind: "pull",
  name: "pull-s1",
  source: "rtsp://***@mediamtx:8554/drone1",
  state: "starting",
  modality: null,
  frames_in: 0,
  frames_processed: 0,
  last_error: null,
  duration_s: null,
};

const server = () => mockFetch(({ method }: Call) => (method === "DELETE" ? json(null, 204) : json(STREAM, 201)));

async function start(url = "rtsp://pilot:pw@mediamtx:8554/drone1") {
  const view = render(<StreamTab detectors={DETECTORS} options={OPTIONS} onOptions={() => undefined} />);
  const user = userEvent.setup();
  await user.type(screen.getByLabelText("Stream URL"), url);
  await user.click(screen.getByRole("button", { name: "Start" }));
  return { user, ...view };
}

beforeEach(() => FakeWebSocket.install());

describe("StreamTab", () => {
  it("needs a URL before it can start", () => {
    render(<StreamTab detectors={DETECTORS} options={OPTIONS} onOptions={() => undefined} />);
    expect(screen.getByRole("button", { name: "Start" })).toBeDisabled();
    expect(screen.getByText("Enter the address of a live video stream.")).toBeInTheDocument();
  });

  it("asks the server to pull the URL and shows the annotated stream", async () => {
    const calls = server();
    await start("  rtsp://pilot:pw@mediamtx:8554/drone1  ");
    const picture = await screen.findByAltText("annotated live stream");
    expect(picture).toHaveAttribute("src", "/api/v1/streams/s1/mjpeg");
    expect(JSON.parse(calls[0]!.init.body as string)).toEqual({ kind: "pull", url: "rtsp://pilot:pw@mediamtx:8554/drone1", options: OPTIONS });
    expect(screen.getByText(/rtsp:\/\/\*\*\*@mediamtx:8554\/drone1/)).toBeInTheDocument();
    expect(screen.queryByText(/pilot:pw/)).not.toBeInTheDocument();
    expect(screen.getByTestId("stream-status")).toHaveTextContent("starting");
    expect(FakeWebSocket.last().url).toBe(`ws://${window.location.host}/ws/streams/s1`);
    expect(screen.getByLabelText("Stream URL")).toBeDisabled();
  });

  it("follows the stream's events", async () => {
    server();
    await start();
    await screen.findByAltText("annotated live stream");
    const socket = FakeWebSocket.last();

    act(() => socket.message({ type: "hello", stream: { ...STREAM, state: "reconnecting" } }));
    expect(screen.getByTestId("stream-status")).toHaveTextContent("reconnecting");

    act(() => socket.message(frameEvent(41)));
    expect(screen.getByTestId("stream-status")).toHaveTextContent("running");
    expect(screen.getByText(/frame 42 · thermal/)).toBeInTheDocument();
    expect(screen.getByRole("cell", { name: "Single Hotspot" })).toBeInTheDocument();

    act(() => socket.message({ type: "end", state: "ended", error: null }));
    expect(screen.getByTestId("stream-status")).toHaveTextContent("ended");
    act(() => socket.close());
    expect(screen.getByTestId("stream-status")).toHaveTextContent("ended"); // a normal end is not a lost connection
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("shows why a stream failed", async () => {
    server();
    await start();
    await screen.findByAltText("annotated live stream");
    act(() => FakeWebSocket.last().message({ type: "end", state: "error", error: "the source could not be opened" }));
    expect(screen.getByRole("alert")).toHaveTextContent("the source could not be opened");
    act(() => FakeWebSocket.last().message({ type: "end", state: "error", error: null }));
    expect(screen.getByRole("alert")).toHaveTextContent("The stream failed.");
  });

  it("says when the connection to the server is lost", async () => {
    server();
    await start();
    await screen.findByAltText("annotated live stream");
    act(() => FakeWebSocket.last().close());
    expect(screen.getByTestId("stream-status")).toHaveTextContent("disconnected");
  });

  it("stops the stream on the server when Stop is pressed", async () => {
    const calls = server();
    const { user } = await start();
    await screen.findByAltText("annotated live stream");
    const socket = FakeWebSocket.last();
    await user.click(screen.getByRole("button", { name: "Stop" }));
    expect(socket.readyState).toBe(FakeWebSocket.CLOSED);
    await waitFor(() => expect(calls.map((c) => `${c.method} ${c.url}`)).toContain("DELETE /api/v1/streams/s1"));
    expect(screen.queryByAltText("annotated live stream")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Stream URL")).toBeEnabled();
  });

  it("stops the stream when the tab is left", async () => {
    const calls = server();
    const { unmount } = await start();
    await screen.findByAltText("annotated live stream");
    unmount();
    expect(FakeWebSocket.last().readyState).toBe(FakeWebSocket.CLOSED);
    await waitFor(() => expect(calls.some((c) => c.method === "DELETE")).toBe(true));
  });

  it("shows the server's reason when the URL is refused", async () => {
    mockFetch(() => json({ detail: "scheme 'file' is not allowed (allowed: rtsp, rtmp)" }, 422));
    await start("file:///etc/passwd");
    expect(await screen.findByRole("alert")).toHaveTextContent("scheme 'file' is not allowed");
    expect(FakeWebSocket.instances).toHaveLength(0);
    expect(screen.getByRole("button", { name: "Start" })).toBeEnabled();
  });
});
