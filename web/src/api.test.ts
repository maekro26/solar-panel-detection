import { describe, expect, it, vi } from "vitest";
import { api, ApiError, describeError, getApiKey, setApiKey } from "./api";
import { json, mockFetch, OPTIONS } from "./test/helpers";

describe("requests", () => {
  it("fetches the detectors without a key header when no key is set", async () => {
    const calls = mockFetch(() => json([{ key: "dmpv-yolov8n" }]));
    expect(await api.detectors()).toEqual([{ key: "dmpv-yolov8n" }]);
    expect(calls[0]!.url).toBe("/api/v1/detectors");
    expect(new Headers(calls[0]!.init.headers).has("X-API-Key")).toBe(false);
  });

  it("sends the stored key as a header", async () => {
    setApiKey("s3cret");
    const calls = mockFetch(() => json([]));
    await api.detectors();
    expect(new Headers(calls[0]!.init.headers).get("X-API-Key")).toBe("s3cret");
  });

  it("uploads an image as multipart with the options as JSON", async () => {
    const calls = mockFetch(() => json({ detections: [] }));
    const file = new File(["pixels"], "frame.jpg", { type: "image/jpeg" });
    await api.detectImage(file, { ...OPTIONS, conf: 0.4 });
    const { method, url, init } = calls[0]!;
    expect([method, url]).toEqual(["POST", "/api/v1/images"]);
    const form = init.body as FormData;
    expect((form.get("file") as File).name).toBe("frame.jpg");
    expect(JSON.parse(form.get("options") as string)).toMatchObject({ detector: "dmpv-yolov8n", conf: 0.4 });
  });

  it("uploads a video with the video options", async () => {
    const calls = mockFetch(() => json({ id: "j1" }, 202));
    const job = await api.submitVideo(new File(["x"], "flight.mp4"), { ...OPTIONS, stride: 3, max_seconds: 10, min_hits: 2 });
    expect(job).toEqual({ id: "j1" });
    expect(calls[0]!.url).toBe("/api/v1/videos");
    expect(JSON.parse((calls[0]!.init.body as FormData).get("options") as string)).toMatchObject({ stride: 3, max_seconds: 10, min_hits: 2 });
  });

  it("reads and deletes jobs", async () => {
    const calls = mockFetch(({ method }) => (method === "DELETE" ? json(null, 204) : json({ id: "j1", state: "done" })));
    expect(await api.job("j1")).toEqual({ id: "j1", state: "done" });
    expect(await api.deleteJob("j1")).toBeUndefined();
    expect(calls.map((c) => `${c.method} ${c.url}`)).toEqual(["GET /api/v1/videos/j1", "DELETE /api/v1/videos/j1"]);
  });

  it("creates pull and push streams and stops them", async () => {
    const calls = mockFetch(({ method }) => (method === "DELETE" ? json(null, 204) : json({ id: "s1" }, 201)));
    await api.pullStream("rtsp://cam/live", OPTIONS, "roof");
    await api.pushStream(OPTIONS);
    await api.stopStream("s1");
    expect(JSON.parse(calls[0]!.init.body as string)).toEqual({ kind: "pull", url: "rtsp://cam/live", name: "roof", options: OPTIONS });
    expect(JSON.parse(calls[1]!.init.body as string)).toEqual({ kind: "push", options: OPTIONS });
    expect(new Headers(calls[0]!.init.headers).get("Content-Type")).toBe("application/json");
    expect(`${calls[2]!.method} ${calls[2]!.url}`).toBe("DELETE /api/v1/streams/s1");
  });
});

describe("errors", () => {
  it("turns the server's sentence into the error message", async () => {
    mockFetch(() => json({ detail: "the image is larger than 25 MiB" }, 413));
    const error = await api.detectors().catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 413, message: "the image is larger than 25 MiB" });
  });

  it("joins validation problems", async () => {
    mockFetch(() => json({ detail: [{ loc: ["body", "url"], msg: "a pull stream needs a url" }, { loc: ["conf"], msg: "too big" }] }, 422));
    await expect(api.detectors()).rejects.toThrow("url: a pull stream needs a url; conf: too big");
  });

  it("falls back to the status when the answer is not JSON", async () => {
    mockFetch(() => new Response("<html>bad gateway</html>", { status: 502 }));
    await expect(api.detectors()).rejects.toThrow("The server answered 502.");
  });

  it("says so when the server cannot be reached", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    await expect(api.detectors()).rejects.toMatchObject({ status: 0, message: "The server cannot be reached." });
  });

  it("describes odd details with the fallback", () => {
    expect(describeError(undefined, "fallback")).toBe("fallback");
    expect(describeError("", "fallback")).toBe("fallback");
    expect(describeError([], "fallback")).toBe("fallback");
    expect(describeError([{ msg: "just a message" }], "fallback")).toBe("just a message");
  });
});

describe("the API key and the URLs a browser opens itself", () => {
  it("stores, returns and clears the key", () => {
    expect(getApiKey()).toBe("");
    setApiKey("abc");
    expect(getApiKey()).toBe("abc");
    setApiKey("");
    expect(localStorage.getItem("pv.apiKey")).toBeNull();
  });

  it("works when storage is blocked", () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    expect(() => setApiKey("abc")).not.toThrow();
    expect(getApiKey()).toBe("");
  });

  it("builds plain URLs without a key", () => {
    expect(api.annotatedUrl("j1")).toBe("/api/v1/videos/j1/annotated");
    expect(api.mjpegUrl("s1")).toBe("/api/v1/streams/s1/mjpeg");
    expect(api.eventsUrl("s1")).toBe(`ws://${window.location.host}/ws/streams/s1`);
    expect(api.ingestUrl("s1")).toBe(`ws://${window.location.host}/ws/streams/s1/ingest`);
  });

  it("adds the key as a query parameter, escaped", () => {
    setApiKey("a b&c");
    expect(api.mjpegUrl("s1")).toBe("/api/v1/streams/s1/mjpeg?api_key=a%20b%26c");
    expect(api.ingestUrl("s1")).toBe(`ws://${window.location.host}/ws/streams/s1/ingest?api_key=a%20b%26c`);
  });

  it("uses wss on an https page", () => {
    vi.stubGlobal("location", { protocol: "https:", host: "pv.example" });
    expect(api.eventsUrl("s1")).toBe("wss://pv.example/ws/streams/s1");
  });
});
