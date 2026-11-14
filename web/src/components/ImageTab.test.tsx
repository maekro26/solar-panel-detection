import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { ImageResult } from "../api";
import { DETECTORS, HOTSPOT, json, mockFetch, OPTIONS } from "../test/helpers";
import { ImageTab } from "./ImageTab";

const RESULT: ImageResult = {
  width: 160,
  height: 120,
  modality: "ir",
  recoloured: true,
  detector: "dmpv-yolov8n",
  detections: [HOTSPOT],
  counts: { "Single Hotspot": 1 },
};

const photo = () => new File(["pixels"], "panel.jpg", { type: "image/jpeg" });

function setup() {
  const onOptions = vi.fn();
  render(<ImageTab detectors={DETECTORS} options={OPTIONS} onOptions={onOptions} />);
  return { user: userEvent.setup(), onOptions };
}

beforeEach(() => {
  let n = 0;
  URL.createObjectURL = vi.fn(() => `blob:preview-${++n}`);
  URL.revokeObjectURL = vi.fn();
});

describe("ImageTab", () => {
  it("needs a file before it can run", () => {
    setup();
    expect(screen.getByRole("button", { name: "Run detection" })).toBeDisabled();
    expect(screen.getByText(/Choose a drone frame/)).toBeInTheDocument();
  });

  it("shows the chosen picture, then the boxes the server found", async () => {
    const calls = mockFetch(() => json(RESULT));
    const { user } = setup();
    await user.upload(screen.getByLabelText(/^Image/), photo());
    expect(screen.getByAltText("panel.jpg")).toHaveAttribute("src", "blob:preview-1");

    await user.click(screen.getByRole("button", { name: "Run detection" }));
    expect(await screen.findByRole("img", { name: "1 detections" })).toHaveAttribute("viewBox", "0 0 160 120");
    expect(screen.getByText(/grayscale, recoloured for the model/)).toBeInTheDocument();
    expect(screen.getByText(/Single Hotspot ×1/)).toBeInTheDocument();
    expect(screen.getByRole("table")).toBeInTheDocument();

    expect(calls).toHaveLength(1);
    const form = calls[0]!.init.body as FormData;
    expect((form.get("file") as File).name).toBe("panel.jpg");
    expect(JSON.parse(form.get("options") as string)).toEqual(OPTIONS);
  });

  it("says when nothing was found on a visible photo", async () => {
    mockFetch(() => json({ ...RESULT, modality: "rgb", recoloured: false, detections: [], counts: {} }));
    const { user } = setup();
    await user.upload(screen.getByLabelText(/^Image/), photo());
    await user.click(screen.getByRole("button", { name: "Run detection" }));
    expect(await screen.findByText(/nothing found/)).toBeInTheDocument();
    expect(screen.getByText("visible")).toBeInTheDocument();
    expect(screen.getByText("No detections above the confidence threshold.")).toBeInTheDocument();
  });

  it("shows the server's reason when detection fails and keeps the picture", async () => {
    mockFetch(() => json({ detail: "closeup-yolov8n works on visible-light input only, not thermal" }, 422));
    const { user } = setup();
    await user.upload(screen.getByLabelText(/^Image/), photo());
    await user.click(screen.getByRole("button", { name: "Run detection" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("visible-light input only");
    expect(screen.getByAltText("panel.jpg")).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Run detection" })).toBeEnabled();
  });

  it("clears the old result when another picture is chosen, and frees the old preview", async () => {
    mockFetch(() => json(RESULT));
    const { user } = setup();
    await user.upload(screen.getByLabelText(/^Image/), photo());
    await user.click(screen.getByRole("button", { name: "Run detection" }));
    await screen.findByRole("table");

    await user.upload(screen.getByLabelText(/^Image/), new File(["other"], "second.png", { type: "image/png" }));
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
    expect(screen.getByAltText("second.png")).toHaveAttribute("src", "blob:preview-2");
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:preview-1");
  });

  it("passes option changes up", async () => {
    const { user, onOptions } = setup();
    await user.selectOptions(screen.getByLabelText("Input type"), "rgb");
    expect(onOptions).toHaveBeenCalledWith({ ...OPTIONS, modality: "rgb" });
  });
});
