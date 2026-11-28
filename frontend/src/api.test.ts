import { afterEach, describe, expect, it, vi } from "vitest";
import { api, ApiError } from "./api";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("API error handling", () => {
  it("does not parse an empty 204 response as JSON", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(null, {
      status: 204,
      headers: { "content-type": "application/json" },
    }));
    vi.stubGlobal("fetch", fetchMock);

    await expect(api<void>("/api/v1/providers/demo/save", { method: "DELETE" }))
      .resolves.toBeUndefined();
  });

  it("describes a failed fetch as unreachable without asserting it is a CORS failure", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));

    const request = api("/health");
    await expect(request).rejects.toMatchObject({
      name: "ApiError",
      status: 0,
      code: "network_error",
    } satisfies Partial<ApiError>);
    await expect(request).rejects.toThrow(
      /No HTTP response was received.*http:\/\/127\.0\.0\.1:8000/,
    );
  });

  it("preserves HTTP server errors as API errors with their response status and message", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: "Database migration required" }), {
          status: 500,
          headers: { "Content-Type": "application/json" },
        }),
      ),
    );

    await expect(api("/api/v1/assistant")).rejects.toMatchObject({
      name: "ApiError",
      status: 500,
      message: "Database migration required",
    });
  });
});
