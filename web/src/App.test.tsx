import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { App } from "./App";
import { DETECTORS, json, mockFetch, type Call } from "./test/helpers";

describe("App", () => {
  it("loads the detectors and opens on the image tab", async () => {
    mockFetch(() => json(DETECTORS));
    render(<App />);
    expect(screen.getByText("Loading…")).toBeInTheDocument();
    expect(await screen.findByRole("button", { name: "Run detection" })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Image" })).toHaveAttribute("aria-selected", "true");
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
  });

  it("switches between the inputs and keeps the options", async () => {
    mockFetch(() => json(DETECTORS));
    render(<App />);
    const user = userEvent.setup();
    await screen.findByRole("button", { name: "Run detection" });
    await user.selectOptions(screen.getByLabelText("Input type"), "ir");

    await user.click(screen.getByRole("tab", { name: "Video" }));
    expect(screen.getByRole("button", { name: "Play with detection" })).toBeInTheDocument();
    expect(screen.getByLabelText("Input type")).toHaveValue("ir");

    await user.click(screen.getByRole("tab", { name: "Live stream" }));
    expect(screen.getByLabelText("Stream URL")).toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: "Camera" }));
    expect(screen.getByRole("button", { name: "Start camera" })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Camera" })).toHaveAttribute("aria-selected", "true");
  });

  it("offers pair detectors on the pair tab only, and keeps its choice apart", async () => {
    mockFetch(() => json(DETECTORS.map((d) => ({ ...d, ready: true }))));
    render(<App />);
    const user = userEvent.setup();
    await screen.findByRole("button", { name: "Run detection" });
    const names = () => screen.getAllByRole("option").map((o) => o.textContent);
    expect(names().some((n) => n?.startsWith("Thermal + visible"))).toBe(false);
    await user.selectOptions(screen.getByLabelText("Detector"), "dmpv-yolo12n");

    await user.click(screen.getByRole("tab", { name: "Thermal + visible" }));
    expect(names()).toEqual(["Thermal + visible · YOLOv8n", "Thermal + visible · YOLO12n"]);
    expect(screen.getByLabelText("Detector")).toHaveValue("pair-yolov8n");
    await user.selectOptions(screen.getByLabelText("Detector"), "pair-yolo12n");

    await user.click(screen.getByRole("tab", { name: "Image" }));
    expect(screen.getByLabelText("Detector")).toHaveValue("dmpv-yolo12n");
    await user.click(screen.getByRole("tab", { name: "Thermal + visible" }));
    expect(screen.getByLabelText("Detector")).toHaveValue("pair-yolo12n");
  });

  it("never starts the single-image tabs on a pair detector", async () => {
    mockFetch(() => json(DETECTORS.map((d) => ({ ...d, ready: d.paired }))));
    render(<App />);
    await screen.findByRole("button", { name: "Run detection" });
    expect(screen.getByLabelText("Detector")).toHaveValue("dmpv-yolov8n");
  });

  it("starts on a detector that has weights", async () => {
    mockFetch(() => json(DETECTORS.map((d) => ({ ...d, ready: d.key === "closeup-yolov8n" }))));
    render(<App />);
    await screen.findByRole("button", { name: "Run detection" });
    expect(screen.getByLabelText("Detector")).toHaveValue("closeup-yolov8n");
  });

  it("warns when the server has no weights at all", async () => {
    mockFetch(() => json(DETECTORS.map((d) => ({ ...d, ready: false, modalities: [] }))));
    render(<App />);
    expect(await screen.findByRole("status")).toHaveTextContent("no model weights yet");
  });

  it("asks for the key when the server wants one, then loads with it", async () => {
    const calls = mockFetch(({ init }: Call) =>
      new Headers(init.headers).get("X-API-Key") === "s3cret" ? json(DETECTORS) : json({ detail: "missing or invalid API key" }, 401),
    );
    render(<App />);
    const user = userEvent.setup();
    expect(await screen.findByRole("alert")).toHaveTextContent("missing or invalid API key");
    expect(screen.queryByText("Loading…")).not.toBeInTheDocument();

    await user.type(screen.getByLabelText("API key"), " s3cret ");
    await user.click(screen.getByRole("button", { name: "Use" }));
    expect(await screen.findByRole("button", { name: "Run detection" })).toBeInTheDocument();
    await waitFor(() => expect(screen.queryByRole("alert")).not.toBeInTheDocument());
    expect(localStorage.getItem("pv.apiKey")).toBe("s3cret");
    expect(calls).toHaveLength(2);
  });
});
