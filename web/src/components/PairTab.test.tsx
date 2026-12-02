import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { PairAlignment, PairResult } from "../api";
import { DETECTORS, DROPPING, HOTSPOT, json, mockFetch, OPTIONS } from "../test/helpers";
import { PairTab } from "./PairTab";

const ALIGNMENT: PairAlignment = {
  state: "aligned",
  score: 0.6,
  margin: 0.2,
  ir_size: [80, 60],
  matrix: [
    [1, 0, 40],
    [0, 1, 30],
  ],
  searched: [40, 30, 120, 90],
};
const RESULT: PairResult = {
  mode: "pair",
  width: 160,
  height: 120,
  recoloured: false,
  detector: "pair-yolov8n",
  detections: [HOTSPOT, DROPPING],
  counts: { "Single Hotspot": 1, "Bird Droppings": 1 },
  not_checked: [],
  warnings: [],
  alignment: ALIGNMENT,
};
const VISIBLE_ONLY: PairResult = {
  ...RESULT,
  mode: "visible_only",
  detector: "dmpv-yolov8n",
  detections: [DROPPING],
  counts: { "Bird Droppings": 1 },
  not_checked: ["Single Hotspot"],
  warnings: ["no thermal image: thermal faults (Single Hotspot) were not checked"],
  alignment: null,
};
const PAIR_OPTIONS = { ...OPTIONS, detector: "pair-yolov8n" };
const PAIRED = DETECTORS.filter((d) => d.paired);

const thermal = () => new File(["hot"], "ir.jpg", { type: "image/jpeg" });
const visible = () => new File(["seen"], "rgb.jpg", { type: "image/jpeg" });
const run = () => screen.getByRole("button", { name: "Run detection" });

function setup(detectors = PAIRED) {
  const onOptions = vi.fn();
  render(<PairTab detectors={detectors} options={PAIR_OPTIONS} onOptions={onOptions} />);
  return { user: userEvent.setup(), onOptions };
}

async function choosePair(user: ReturnType<typeof userEvent.setup>) {
  await user.upload(screen.getByLabelText(/^Thermal image/), thermal());
  await user.upload(screen.getByLabelText(/^Visible image/), visible());
}

beforeEach(() => {
  let n = 0;
  URL.createObjectURL = vi.fn(() => `blob:preview-${++n}`);
  URL.revokeObjectURL = vi.fn();
});

describe("PairTab", () => {
  it("needs the visible picture before it can run", async () => {
    const { user } = setup();
    expect(screen.getByText(/Choose a thermal and a visible picture/)).toBeInTheDocument();
    expect(run()).toBeDisabled();
    await user.upload(screen.getByLabelText(/^Thermal image/), thermal());
    expect(run()).toBeDisabled();
    await user.upload(screen.getByLabelText(/^Visible image/), visible());
    expect(run()).toBeEnabled();
    expect(screen.queryByText(/Choose a thermal/)).not.toBeInTheDocument();
    expect(screen.queryByRole("note")).not.toBeInTheDocument();
  });

  it("searches the visible picture alone, and says before and after what that leaves out", async () => {
    const calls = mockFetch(() => json(VISIBLE_ONLY));
    const { user } = setup();
    await user.upload(screen.getByLabelText(/^Visible image/), visible());
    expect(screen.getByRole("note")).toHaveTextContent("Hotspots and diode faults cannot be seen");
    expect(screen.queryByLabelText(/^Align the thermal/)).not.toBeInTheDocument();
    await user.click(run());

    expect(await screen.findByRole("status")).toHaveTextContent("thermal faults (Single Hotspot) were not checked");
    expect(screen.getByText(/visible picture only · Bird Droppings ×1/)).toBeInTheDocument();
    expect(screen.getAllByRole("img", { name: "1 detections" })).toHaveLength(1);
    const form = calls[0]!.init.body as FormData;
    expect(form.has("ir")).toBe(false);
    expect((form.get("rgb") as File).name).toBe("rgb.jpg");
  });

  it("drops a visible-only result when a thermal picture is added", async () => {
    mockFetch(() => json(VISIBLE_ONLY));
    const { user } = setup();
    await user.upload(screen.getByLabelText(/^Visible image/), visible());
    await user.click(run());
    await screen.findByRole("table");
    await user.upload(screen.getByLabelText(/^Thermal image/), thermal());
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
    expect(screen.queryByRole("note")).not.toBeInTheDocument();
    expect(screen.getByLabelText(/^Align the thermal/)).toBeChecked();
  });

  it("sends each picture in its own field and draws the boxes on both, where they lie on each", async () => {
    const calls = mockFetch(() => json(RESULT));
    const { user } = setup();
    await choosePair(user);
    await user.click(run());
    const overlays = await screen.findAllByRole("img", { name: "2 detections" });
    expect(overlays).toHaveLength(2);
    // The thermal picture is 80x60 and starts at (40, 30) of the visible one.
    expect(overlays[0]).toHaveAttribute("viewBox", "0 0 80 60");
    expect(overlays[0]!.querySelector("g")).toHaveAttribute("transform", "matrix(1 0 0 1 -40 -30)");
    expect(overlays[1]).toHaveAttribute("viewBox", "0 0 160 120");
    expect(overlays[1]!.querySelector("g")).not.toHaveAttribute("transform");
    expect(screen.getByText(/aligned; searched the 25 % of the visible picture/)).toBeInTheDocument();
    expect(screen.getByText(/Single Hotspot ×1, Bird Droppings ×1/)).toBeInTheDocument();

    expect(calls).toHaveLength(1);
    expect(calls[0]).toMatchObject({ method: "POST", url: "/api/v1/pairs" });
    const form = calls[0]!.init.body as FormData;
    expect((form.get("ir") as File).name).toBe("ir.jpg");
    expect((form.get("rgb") as File).name).toBe("rgb.jpg");
    expect(JSON.parse(form.get("options") as string)).toEqual({ detector: "pair-yolov8n", conf: 0.25, iou: 0.7, align: "auto" });
  });

  it("turns the server's matrix round, scale and rotation included", async () => {
    const [a, b, tx, c, d, ty] = [1.9, -0.1, 25, 0.2, 2.1, 11] as const;
    mockFetch(() => json({ ...RESULT, alignment: { ...ALIGNMENT, matrix: [[a, b, tx], [c, d, ty]] } }));
    const { user } = setup();
    await choosePair(user);
    await user.click(run());
    const [thermalOverlay] = await screen.findAllByRole("img", { name: "2 detections" });
    const text = thermalOverlay!.querySelector("g")!.getAttribute("transform")!;
    const m = text.slice(7, -1).split(" ").map(Number) as [number, number, number, number, number, number];
    const [x, y] = [13, 37]; // a thermal pixel -> frame -> back
    const [fx, fy] = [a * x + b * y + tx, c * x + d * y + ty];
    expect(m[0] * fx + m[2] * fy + m[4]).toBeCloseTo(x);
    expect(m[1] * fx + m[3] * fy + m[5]).toBeCloseTo(y);
  });

  it("can be told that the pair is registered already", async () => {
    const off = { ...ALIGNMENT, state: "off", score: null, margin: null, ir_size: [160, 120], matrix: [[1, 0, 0], [0, 1, 0]] };
    const calls = mockFetch(() => json({ ...RESULT, alignment: { ...off, searched: [0, 0, 160, 120] } }));
    const { user } = setup();
    await choosePair(user);
    expect(screen.queryByText(/must be registered already/)).not.toBeInTheDocument();
    await user.click(screen.getByLabelText("Align the thermal image to the visible one"));
    expect(screen.getByText(/must be registered already/)).toBeInTheDocument();
    await user.click(run());
    expect(await screen.findByText(/used as they are/)).toBeInTheDocument();
    expect(JSON.parse((calls[0]!.init.body as FormData).get("options") as string)).toMatchObject({ align: "off" });
  });

  it.each([
    ["failed", [0, 0, 160, 120], /· not aligned ·/],
    ["aligned", [0, 0, 160, 120], /· aligned ·/],
    ["registered", [0, 0, 160, 120], /· already aligned ·/],
  ])("says how it went: %s over the whole frame", async (state, searched, words) => {
    mockFetch(() => json({ ...RESULT, alignment: { ...ALIGNMENT, state, searched } }));
    const { user } = setup();
    await choosePair(user);
    await user.click(run());
    expect(await screen.findByText(words)).toBeInTheDocument();
  });

  it("shows the server's warnings, and says when the thermal image was recoloured and nothing was found", async () => {
    mockFetch(() => json({ ...RESULT, recoloured: true, detections: [], counts: {}, warnings: ["looks doubtful"] }));
    const { user } = setup();
    await choosePair(user);
    await user.click(run());
    expect(await screen.findByRole("status")).toHaveTextContent("looks doubtful");
    expect(screen.getByText(/grayscale, recoloured for the model/)).toHaveTextContent("nothing found");
  });

  it("shows the server's reason when a pair is refused and keeps the pictures", async () => {
    mockFetch(() => json({ detail: "the pair must be registered first" }, 422));
    const { user } = setup();
    await choosePair(user);
    await user.click(run());
    expect(await screen.findByRole("alert")).toHaveTextContent("must be registered");
    expect(screen.getByAltText("ir.jpg")).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
    expect(run()).toBeEnabled();
  });

  it("clears the old result when one picture is replaced, and frees only its preview", async () => {
    mockFetch(() => json(RESULT));
    const { user } = setup();
    await choosePair(user);
    await user.click(run());
    await screen.findByRole("table");
    await user.upload(screen.getByLabelText(/^Visible image/), new File(["x"], "other.png", { type: "image/png" }));
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
    expect(screen.getByAltText("other.png")).toBeInTheDocument();
    expect(screen.getByAltText("ir.jpg")).toBeInTheDocument();
    expect(vi.mocked(URL.revokeObjectURL).mock.calls).toEqual([["blob:preview-2"]]);
  });

  it("has no input-type or class choice, and passes the others up", async () => {
    const { user, onOptions } = setup(PAIRED.map((d) => ({ ...d, ready: true })));
    expect(screen.queryByLabelText("Input type")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Show every class the model outputs")).not.toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText("Detector"), "pair-yolo12n");
    expect(onOptions).toHaveBeenCalledWith({ ...PAIR_OPTIONS, detector: "pair-yolo12n" });
  });

  it("without weights for a pair detector can search a visible picture, but no pair", async () => {
    const { user } = setup(PAIRED.map((d) => ({ ...d, ready: false })));
    expect(screen.getByText(/no weights for a pair detector/)).toBeInTheDocument();
    await user.upload(screen.getByLabelText(/^Visible image/), visible());
    expect(run()).toBeEnabled();
    await user.upload(screen.getByLabelText(/^Thermal image/), thermal());
    expect(run()).toBeDisabled();
  });
});
