import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import type { JobInfo, VideoResult } from "../api";
import { DETECTORS, json, mockFetch, OPTIONS, type Call } from "../test/helpers";
import { VideoTab } from "./VideoTab";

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
  await user.click(screen.getByRole("button", { name: "Process video" }));
  return { user, ...view };
}

describe("VideoTab", () => {
  it("needs a file before it can run", () => {
    render(<VideoTab detectors={DETECTORS} options={OPTIONS} onOptions={() => undefined} />);
    expect(screen.getByRole("button", { name: "Process video" })).toBeDisabled();
    expect(screen.getByText(/Upload a flight recording/)).toBeInTheDocument();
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
    await user.click(screen.getByRole("button", { name: "Process video" }));

    expect(await screen.findByRole("progressbar", { name: "progress" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Processing…" })).toBeDisabled();

    const video = await screen.findByLabelText("annotated video");
    expect(video).toHaveAttribute("src", "/api/v1/videos/j1/annotated");
    expect(screen.getByText(/150 of 300/)).toBeInTheDocument();
    expect(screen.getByText("thermal")).toBeInTheDocument();
    expect(screen.getByRole("row", { name: "Single Hotspot 120 / 150 3 4 0.81" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Process video" })).toBeEnabled();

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
    expect(screen.getByRole("button", { name: "Process video" })).toBeEnabled();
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
