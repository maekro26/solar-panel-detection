import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { fireEvent } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { DETECTORS, DROPPING, HOTSPOT, OPTIONS } from "../test/helpers";
import { BoxOverlay, colorFor, DetectionTable, ErrorNote, errorText, label, OptionsPanel } from "./shared";

describe("colours and captions", () => {
  it("gives a class the same colour every time", () => {
    expect(colorFor("Single Hotspot")).toBe(colorFor("Single Hotspot"));
    expect(colorFor("Single Hotspot")).toMatch(/^#[0-9a-f]{6}$/);
  });

  it("captions a box with class, track and confidence", () => {
    expect(label(HOTSPOT)).toBe("Single Hotspot #1 0.90");
    expect(label(DROPPING)).toBe("Bird Droppings 0.95");
  });

  it("turns anything thrown into text", () => {
    expect(errorText(new Error("boom"))).toBe("boom");
    expect(errorText("plain")).toBe("plain");
  });
});

describe("OptionsPanel", () => {
  it("reports each change with the rest of the options kept", async () => {
    const onChange = vi.fn();
    render(<OptionsPanel detectors={DETECTORS} value={OPTIONS} onChange={onChange} />);
    const user = userEvent.setup();

    await user.selectOptions(screen.getByLabelText("Detector"), "closeup-yolov8n");
    expect(onChange).toHaveBeenLastCalledWith({ ...OPTIONS, detector: "closeup-yolov8n" });

    await user.selectOptions(screen.getByLabelText("Input type"), "ir");
    expect(onChange).toHaveBeenLastCalledWith({ ...OPTIONS, modality: "ir" });

    fireEvent.change(screen.getByLabelText(/Confidence threshold/), { target: { value: "0.6" } });
    expect(onChange).toHaveBeenLastCalledWith({ ...OPTIONS, conf: 0.6 });

    await user.click(screen.getByLabelText("Show every class the model outputs"));
    expect(onChange).toHaveBeenLastCalledWith({ ...OPTIONS, show_all: true });
  });

  it("does not offer detectors whose weights are missing", () => {
    render(<OptionsPanel detectors={DETECTORS} value={OPTIONS} onChange={() => undefined} />);
    const missing = screen.getByRole("option", { name: /Drone frame · YOLO12n \(no weights on the server\)/ });
    expect(missing).toBeDisabled();
    expect(screen.getByRole("option", { name: "Drone frame · YOLOv8n" })).toBeEnabled();
  });

  it("can be switched off as a whole", () => {
    render(<OptionsPanel detectors={DETECTORS} value={OPTIONS} onChange={() => undefined} disabled />);
    expect(screen.getByRole("group", { name: "Detection" })).toBeDisabled();
  });
});

describe("BoxOverlay", () => {
  it("draws one box per detection in the frame's own coordinates", () => {
    render(
      <BoxOverlay width={160} height={120} detections={[HOTSPOT, DROPPING]}>
        <img alt="frame" />
      </BoxOverlay>,
    );
    const svg = screen.getByRole("img", { name: "2 detections" });
    expect(svg).toHaveAttribute("viewBox", "0 0 160 120");
    const rects = svg.querySelectorAll("rect");
    expect(rects).toHaveLength(2);
    expect(rects[0]).toHaveAttribute("x", "10");
    expect(rects[0]).toHaveAttribute("y", "20");
    expect(rects[0]).toHaveAttribute("width", "40");
    expect(rects[0]).toHaveAttribute("height", "60");
    expect(rects[0]).toHaveAttribute("stroke", colorFor("Single Hotspot"));
    expect(within(svg as unknown as HTMLElement).getByText("Single Hotspot #1 0.90")).toBeInTheDocument();
    expect(screen.getByAltText("frame")).toBeInTheDocument();
  });

  it("keeps a caption at the top edge inside the picture", () => {
    render(
      <BoxOverlay width={640} height={480} detections={[{ ...HOTSPOT, box: [5, 0, 40, 30] }]}>
        <img alt="frame" />
      </BoxOverlay>,
    );
    const text = screen.getByText("Single Hotspot #1 0.90");
    expect(Number(text.getAttribute("y"))).toBeGreaterThanOrEqual(Number(text.getAttribute("font-size")));
  });
});

describe("DetectionTable", () => {
  it("lists detections, most confident first", () => {
    render(<DetectionTable detections={[HOTSPOT, DROPPING]} />);
    const rows = screen.getAllByRole("row").slice(1);
    expect(rows).toHaveLength(2);
    expect(within(rows[0]!).getByText("Bird Droppings")).toBeInTheDocument();
    expect(within(rows[1]!).getByText("Single Hotspot")).toBeInTheDocument();
    expect(within(rows[1]!).getByText("10, 20, 50, 80")).toBeInTheDocument();
    expect(within(rows[1]!).getByText("1")).toBeInTheDocument();
  });

  it("says so when there is nothing", () => {
    render(<DetectionTable detections={[]} />);
    expect(screen.getByText("No detections above the confidence threshold.")).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
  });
});

describe("ErrorNote", () => {
  it("shows a message as an alert and nothing without one", () => {
    const { rerender } = render(<ErrorNote message="it broke" />);
    expect(screen.getByRole("alert")).toHaveTextContent("it broke");
    rerender(<ErrorNote message={null} />);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});
