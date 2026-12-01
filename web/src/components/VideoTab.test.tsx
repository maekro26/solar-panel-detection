import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it } from "vitest";
import type { JobInfo, PlayedSummary, StreamInfo, VideoResult } from "../api";
import { DETECTORS, DROPPING, FakeWebSocket, frameEvent, HOTSPOT, json, mockFetch, OPTIONS, type Call } from "../test/helpers";
import { clock, VideoTab } from "./VideoTab";

const RESULT: VideoResult = {
  width: 1280,
  height: 1024,
  fps: 29.97,
  modality: "ir",
  recoloured: false,
  frames_read: 300,
  frames_processed: 150,
  duration_s: 10.01,
  classes: [{ cls: "Single Hotspot", frames: 120, max_at_once: 3, unique: 4, mean_conf: 0.812 }],
  tracks: [],
  annotated: true,
  warnings: [],
};

function job(state: JobInfo["state"], extra: Partial<JobInfo> = {}): JobInfo {
  return { id: "j1", filename: "flight.mp4", state, progress: 0, error: null, result: null, ...extra };
}

/** The server: accepts the upload, then answers each poll with the next state in `states`. */
function server(states: JobInfo[]) {
  const polls = [...states];
  return mockFetch(({ method }: Call) => (method === "POST" ? json(job("queued"), 202) : json(polls.length > 1 ? polls.shift() : polls[0])));
}

async function submit(pollMs = 5) {
  const view = render(<VideoTab detectors={DETECTORS} options={OPTIONS} onOptions={() => undefined} pollMs={pollMs} />);
  const user = userEvent.setup();
  await user.upload(screen.getByLabelText(/^Video/), new File(["frames"], "flight.mp4", { type: "video/mp4" }));
  await user.click(screen.getByRole("button", { name: "Make annotated copy" }));
  return { user, ...view };
}

const VIDEO = "/api/v1/streams/file";
const STREAM: StreamInfo = {
  id: "v1",
  kind: "file",
  name: "flight.mp4",
  source: null,
  state: "starting",
  modality: null,
  frames_in: 0,
  frames_processed: 0,
  last_error: null,
  duration_s: null,
};
const SUMMARY: PlayedSummary = {
  fps: 30,
  played_s: 12.4,
  duration_s: 12.4,
  frames_read: 372,
  frames_processed: 300,
  behind_s: 0.02,
  cut_short: false,
  modality: "ir",
  recoloured: false,
  classes: [{ cls: "Single Hotspot", frames: 250, max_at_once: 3, unique: 4, mean_conf: 0.812 }],
  tracks: [],
};

/** Choose a file and press play; the server answers the upload and any delete. */
async function play(answer: () => Response | Promise<Response> = () => json(STREAM, 201)) {
  const calls = mockFetch(({ method }: Call) => (method === "DELETE" ? json(null, 204) : answer()));
  const view = render(<VideoTab detectors={DETECTORS} options={OPTIONS} onOptions={() => undefined} pollMs={5} />);
  const user = userEvent.setup();
  await user.upload(screen.getByLabelText(/^Video/), new File(["frames"], "flight.mp4", { type: "video/mp4" }));
  await user.click(screen.getByRole("button", { name: "Play with detection" }));
  return { user, calls, ...view };
}

const deletes = (calls: Call[]) => calls.filter((c) => c.method === "DELETE").map((c) => c.url);
const tell = (event: object) => act(() => FakeWebSocket.last().message(event));

describe("VideoTab, playing live", () => {
  beforeEach(() => FakeWebSocket.install());

  it("needs a file before it can run", () => {
    render(<VideoTab detectors={DETECTORS} options={OPTIONS} onOptions={() => undefined} />);
    expect(screen.getByRole("button", { name: "Play with detection" })).toBeDisabled();
    expect(screen.getByText(/Choose a flight recording/)).toBeInTheDocument();
  });

  it("uploads the video, then shows it live with what each frame holds", async () => {
    const { calls } = await play();
    expect(await screen.findByAltText("video with detections")).toHaveAttribute("src", "/api/v1/streams/v1/mjpeg");
    expect(FakeWebSocket.last().url).toContain("/ws/streams/v1");
    const form = calls[0]!.init.body as FormData;
    expect(calls[0]!.url).toBe(VIDEO);
    expect((form.get("file") as File).name).toBe("flight.mp4");
    expect(JSON.parse(form.get("options") as string)).toEqual({ ...OPTIONS, min_hits: 3 });

    await tell({ type: "hello", stream: STREAM });
    expect(screen.getByTestId("video-status")).toHaveTextContent("starting…");
    await tell({ ...frameEvent(30, [HOTSPOT]), time_s: 5.2, duration_s: 12.4 });
    expect(screen.getByTestId("video-status")).toHaveTextContent("playing");
    expect(screen.getByText(/0:05 \/ 0:12 · thermal/)).toBeInTheDocument();
    expect(screen.getByRole("progressbar", { name: "position" })).toHaveAttribute("value", "5.2");
    expect(screen.getByRole("cell", { name: /Single Hotspot/ })).toBeInTheDocument();
    await tell({ ...frameEvent(60, [DROPPING]), time_s: 6, duration_s: 12.4 });
    expect(screen.getByRole("cell", { name: /Bird Droppings/ })).toBeInTheDocument();
    expect(screen.queryByRole("cell", { name: /Single Hotspot/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Play with detection" })).not.toBeInTheDocument();
  });

  it("ends with the totals, keeps the last picture and removes the video from the server", async () => {
    const { calls } = await play();
    await screen.findByAltText("video with detections");
    await tell({ ...frameEvent(371), time_s: 12.3 });
    await tell({ type: "end", state: "ended", error: null, summary: SUMMARY });
    expect(screen.getByTestId("video-status")).toHaveTextContent("finished");
    expect(screen.getByText(/Detected on 300 of 372 frames \(12.4 s played\)/)).toBeInTheDocument();
    expect(screen.getByRole("row", { name: "Single Hotspot 250 / 300 3 4 0.81" })).toBeInTheDocument();
    expect(screen.getByAltText("video with detections")).toBeInTheDocument();
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Play with detection" })).toBeEnabled();
    expect(deletes(calls)).toEqual(["/api/v1/streams/v1"]);
  });

  it("says when the server was too slow, and when the input was recoloured", async () => {
    await play();
    await screen.findByAltText("video with detections");
    await tell({ type: "end", state: "ended", error: null, summary: { ...SUMMARY, behind_s: 3.4, recoloured: true, classes: [] } });
    expect(screen.getByRole("status")).toHaveTextContent("fell 3.4 s behind");
    expect(screen.getByText(/grayscale, recoloured/)).toBeInTheDocument();
    expect(screen.getByText("No defects detected.")).toBeInTheDocument();
  });

  it("says when only the first part was searched", async () => {
    await play();
    await screen.findByAltText("video with detections");
    await tell({ type: "end", state: "ended", error: null, summary: { ...SUMMARY, cut_short: true } });
    expect(screen.getByRole("status")).toHaveTextContent("The rest was not searched");
  });

  it("can be stopped half way and still shows the totals so far", async () => {
    const { user, calls } = await play();
    await screen.findByAltText("video with detections");
    await tell({ ...frameEvent(100), time_s: 3.9, duration_s: 60 });
    await user.click(screen.getByRole("button", { name: "Stop" }));
    expect(deletes(calls)).toEqual(["/api/v1/streams/v1"]);
    await tell({ type: "end", state: "stopped", error: null, summary: { ...SUMMARY, played_s: 4, duration_s: 60 } });
    expect(screen.getByText(/0:04 \/ 1:00/)).toBeInTheDocument();
    expect(deletes(calls)).toHaveLength(1);
    expect(screen.getByText(/Detected on 300 of 372 frames/)).toBeInTheDocument();
  });

  it("shows why a video could not be played", async () => {
    await play();
    await screen.findByAltText("video with detections");
    await tell({ type: "end", state: "error", error: "no frames could be read from this video", summary: null });
    expect(screen.getByRole("alert")).toHaveTextContent("no frames could be read");
    expect(screen.getByRole("button", { name: "Play with detection" })).toBeEnabled();
  });

  it("has a fallback when the server gives no reason", async () => {
    await play();
    await screen.findByAltText("video with detections");
    await tell({ type: "end", state: "error", error: null, summary: null });
    expect(screen.getByRole("alert")).toHaveTextContent("The video could not be played.");
  });

  it("shows the server's reason when the upload is refused", async () => {
    await play(() => json({ detail: "not a supported video (MP4/MOV, MKV/WebM, AVI or MPEG)" }, 415));
    expect(await screen.findByRole("alert")).toHaveTextContent("not a supported video");
    expect(screen.queryByAltText("video with detections")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Play with detection" })).toBeEnabled();
  });

  it("notices a lost connection", async () => {
    await play();
    await screen.findByAltText("video with detections");
    act(() => FakeWebSocket.last().close());
    expect(screen.getByRole("alert")).toHaveTextContent("connection to the server was lost");
    expect(screen.getByRole("button", { name: "Play with detection" })).toBeEnabled();
  });

  it("plays again from the start, with nothing left of the last time", async () => {
    const { user, calls } = await play();
    await screen.findByAltText("video with detections");
    await tell({ type: "end", state: "ended", error: null, summary: SUMMARY });
    await user.click(screen.getByRole("button", { name: "Play with detection" }));
    expect(await screen.findByTestId("video-status")).toHaveTextContent("starting…");
    expect(screen.queryByText(/Detected on/)).not.toBeInTheDocument();
    expect(calls.filter((c) => c.url === VIDEO)).toHaveLength(2);
    expect(FakeWebSocket.instances).toHaveLength(2);
  });

  it("stops the video on the server when the tab is left, also during the upload", async () => {
    const { calls, unmount } = await play();
    await screen.findByAltText("video with detections");
    unmount();
    expect(deletes(calls)).toEqual(["/api/v1/streams/v1"]);
    expect(FakeWebSocket.last().readyState).toBe(FakeWebSocket.CLOSED);

    let answer: (r: Response) => void = () => undefined;
    const second = await play(() => new Promise<Response>((resolve) => (answer = resolve)));
    expect(screen.getByRole("button", { name: "Uploading…" })).toBeDisabled();
    second.unmount();
    answer(json(STREAM, 201));
    await waitFor(() => expect(deletes(second.calls)).toEqual(["/api/v1/streams/v1"]));
    expect(FakeWebSocket.instances).toHaveLength(1);
  });

  it("writes times as minutes and seconds", () => {
    expect([0, 9.9, 60, 754.2].map(clock)).toEqual(["0:00", "0:09", "1:00", "12:34"]);
  });
});

describe("VideoTab, annotated copy", () => {
  it("needs a file too", () => {
    render(<VideoTab detectors={DETECTORS} options={OPTIONS} onOptions={() => undefined} />);
    expect(screen.getByRole("button", { name: "Make annotated copy" })).toBeDisabled();
  });

  it("uploads with the video options, follows the job and shows the result", async () => {
    const calls = server([job("running", { progress: 0.4 }), job("done", { progress: 1, result: RESULT })]);
    render(<VideoTab detectors={DETECTORS} options={OPTIONS} onOptions={() => undefined} pollMs={5} />);
    const user = userEvent.setup();
    await user.upload(screen.getByLabelText(/^Video/), new File(["frames"], "flight.mp4", { type: "video/mp4" }));
    await user.clear(screen.getByLabelText("Detect on every Nth frame"));
    await user.type(screen.getByLabelText("Detect on every Nth frame"), "5");
    await user.clear(screen.getByLabelText("Process at most (seconds)"));
    await user.type(screen.getByLabelText("Process at most (seconds)"), "60");
    await user.clear(screen.getByLabelText("Count a defect once seen in N frames"));
    await user.type(screen.getByLabelText("Count a defect once seen in N frames"), "2");
    await user.click(screen.getByRole("button", { name: "Make annotated copy" }));

    expect(await screen.findByRole("progressbar", { name: "progress" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Processing…" })).toBeDisabled();

    const video = await screen.findByLabelText("annotated video");
    expect(video).toHaveAttribute("src", "/api/v1/videos/j1/annotated");
    expect(screen.getByText(/150 of 300/)).toBeInTheDocument();
    expect(screen.getByText("thermal")).toBeInTheDocument();
    expect(screen.getByRole("row", { name: "Single Hotspot 120 / 150 3 4 0.81" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Make annotated copy" })).toBeEnabled();

    const options = JSON.parse((calls[0]!.init.body as FormData).get("options") as string);
    expect(options).toEqual({ ...OPTIONS, stride: 5, max_seconds: 60, min_hits: 2 });
    const pollsAtDone = calls.length;
    await new Promise((resolve) => setTimeout(resolve, 30));
    expect(calls).toHaveLength(pollsAtDone); // polling stops once the job is finished
  });

  it("shows warnings and no player when the annotated video could not be written", async () => {
    const result = { ...RESULT, annotated: false, recoloured: true, classes: [], warnings: ["ffmpeg is not installed, so no annotated video was written"] };
    server([job("done", { progress: 1, result })]);
    await submit();
    expect(await screen.findByText(/ffmpeg is not installed/)).toBeInTheDocument();
    expect(screen.queryByLabelText("annotated video")).not.toBeInTheDocument();
    expect(screen.getByText("No defects detected.")).toBeInTheDocument();
    expect(screen.getByText(/grayscale, recoloured/)).toBeInTheDocument();
  });

  it("shows why a job failed", async () => {
    server([job("failed", { error: "no frames could be read from this video" })]);
    await submit();
    expect(await screen.findByRole("alert")).toHaveTextContent("no frames could be read from this video");
    expect(screen.getByRole("button", { name: "Make annotated copy" })).toBeEnabled();
  });

  it("has a fallback when a failed job gives no reason", async () => {
    server([job("failed")]);
    await submit();
    expect(await screen.findByRole("alert")).toHaveTextContent("The video could not be processed.");
  });

  it("shows the server's reason when the upload is refused", async () => {
    mockFetch(() => json({ detail: "not a supported video (MP4/MOV, MKV/WebM, AVI or MPEG)" }, 415));
    await submit();
    expect(await screen.findByRole("alert")).toHaveTextContent("not a supported video");
    expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
  });

  it("reports a failed status check", async () => {
    mockFetch(({ method }: Call) => (method === "POST" ? json(job("queued"), 202) : json({ detail: "no video job 'j1'" }, 404)));
    await submit();
    expect(await screen.findByRole("alert")).toHaveTextContent("no video job 'j1'");
  });

  it("stops asking once the tab is left", async () => {
    const calls = server([job("running", { progress: 0.1 })]);
    const { unmount } = await submit();
    await waitFor(() => expect(calls.length).toBeGreaterThan(1));
    unmount();
    const seen = calls.length;
    await new Promise((resolve) => setTimeout(resolve, 40));
    expect(calls.length).toBeLessThanOrEqual(seen + 1); // at most the one request already under way
  });
});
