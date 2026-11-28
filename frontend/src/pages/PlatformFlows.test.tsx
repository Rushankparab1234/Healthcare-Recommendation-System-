import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { AuthProvider } from "../context/AuthContext";
import { ToastProvider } from "../context/ToastContext";
import AuthPage from "./AuthPage";
import LandingPage from "./LandingPage";
import OnboardingPage from "./OnboardingPage";
import RecommendationsPage from "./RecommendationsPage";
import SavedProvidersPage from "./SavedProvidersPage";

afterEach(() => {
  cleanup();
  localStorage.clear();
  vi.unstubAllGlobals();
});

function renderWithProviders(ui: React.ReactElement, initialEntries: string[] = ["/"]) {
  return render(
    <MemoryRouter initialEntries={initialEntries}>
      <ToastProvider>
        <AuthProvider>{ui}</AuthProvider>
      </ToastProvider>
    </MemoryRouter>,
  );
}

describe("HealthWise Frontend Platform Flows", () => {
  beforeEach(() => {
    localStorage.clear();
  });

  it("renders landing page sections and calls to action", () => {
    renderWithProviders(<LandingPage />);
    expect(screen.getByText(/Discover the right care pathway/i)).toBeInTheDocument();
    expect(screen.getByText(/How HealthWise AI works/i)).toBeInTheDocument();
    expect(screen.getByText(/Clear explanations on every match/i)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Start preference onboarding/i })).toHaveAttribute(
      "href",
      "/register",
    );
  });

  it("validates auth inputs, toggles password visibility, and handles login errors", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ detail: "Invalid email or password" }), {
        status: 401,
        headers: { "content-type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    renderWithProviders(<AuthPage mode="login" />, ["/login"]);

    const passwordInput = screen.getByLabelText("Password");
    expect(passwordInput).toHaveAttribute("type", "password");
    fireEvent.click(screen.getByRole("button", { name: "Show password" }));
    expect(passwordInput).toHaveAttribute("type", "text");

    fireEvent.change(screen.getByLabelText("Email address"), {
      target: { value: "patient@example.com" },
    });
    fireEvent.change(passwordInput, { target: { value: "WrongPassword123!" } });
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Invalid email or password");
  });

  it("redirects unauthenticated users away from protected routes", () => {
    renderWithProviders(<App />, ["/recommendations"]);
    expect(screen.getByRole("heading", { name: "Welcome back" })).toBeInTheDocument();
  });

  it("walks through multi-step onboarding and saves preferences", async () => {
    localStorage.setItem("healthwise_token", "fake-token");
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/v1/users/me")) {
        return new Response(
          JSON.stringify({
            id: "u1",
            email: "u1@example.com",
            full_name: "Test User",
            role: "patient",
            is_active: true,
            created_at: "2026-11-26T00:00:00Z",
            profile: null,
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/specialties")) {
        return new Response(
          JSON.stringify([{ name: "Cardiology", source: "demo" }]),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/users/me/preferences") && init?.method === "PUT") {
        return new Response(init.body as string, {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({
          preferred_specialties: [],
          preferred_locations: [],
          preferred_consultation_types: [],
          preferred_languages: [],
          max_budget_inr: null,
          min_experience_years: null,
          preferred_availability: null,
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    renderWithProviders(<OnboardingPage />, ["/onboarding"]);

    // Step 1 validation requires at least one specialty
    fireEvent.click(screen.getByRole("button", { name: /Continue/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/Select at least one specialty/i);

    fireEvent.click(await screen.findByRole("button", { name: "Cardiology" }));
    fireEvent.click(screen.getByRole("button", { name: /Continue/i }));

    // Step 2
    fireEvent.click(await screen.findByRole("button", { name: "Mumbai" }));
    fireEvent.click(screen.getByRole("button", { name: /Continue/i }));

    // Step 3 (English is selected by default)
    fireEvent.click(await screen.findByRole("button", { name: /Continue/i }));

    // Step 4 review & submit
    expect(await screen.findByText(/Preference summary/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Save & view recommendations/i }));

    await waitFor(() =>
      expect(fetchMock).toHaveBeenCalledWith(
        expect.stringContaining("/api/v1/users/me/preferences"),
        expect.objectContaining({ method: "PUT" }),
      ),
    );
  });

  it("displays recommendation strategy metadata, preference matches, and supports saving", async () => {
    localStorage.setItem("healthwise_token", "fake-token");
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/v1/users/me")) {
        return new Response(
          JSON.stringify({
            id: "u1",
            email: "u1@example.com",
            full_name: "Test User",
            role: "patient",
            is_active: true,
            created_at: "2026-11-26T00:00:00Z",
            profile: null,
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/specialties")) {
        return new Response(
          JSON.stringify([{ name: "Cardiology", source: "demo" }]),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/providers/saved")) {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (url.endsWith("/api/v1/users/me/preferences")) {
        return new Response(
          JSON.stringify({
            preferred_specialties: ["Cardiology"],
            preferred_locations: ["Mumbai"],
            preferred_consultation_types: ["video"],
            preferred_languages: ["English"],
            max_budget_inr: 1000,
            min_experience_years: null,
            preferred_availability: null,
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (url.includes("/api/v1/recommendations/history")) {
        return new Response(
          JSON.stringify({ items: [], total: 0, page: 1, page_size: 15, total_pages: 0 }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/recommendations") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            recommendation_id: "rec-101",
            specialties: ["Cardiology"],
            emergency_override: false,
            needs_more_information: false,
            safety: { status: "review", emergency: false, guidance: "Navigation only.", normal_ranking_allowed: true },
            strategy_metadata: {
              strategy_used: "cold_start_content",
              user_history_tier: "new_user",
              cf_signals_used: false,
              weights: { content: 1.0, collaborative: 0.0 },
              diversity_applied: true,
              intra_list_diversity: 0.5,
            },
            items: [
              {
                rank: 1,
                provider_id: "demo-cardio-1",
                provider_name: "Riverheart Demo Clinic",
                specialty: "Cardiology",
                location: "Mumbai",
                consultation_type: "video",
                languages: ["English", "Hindi"],
                consultation_fee_inr: 1000,
                is_demo: true,
                ranking_score: 0.91,
                score_breakdown: {
                  content_score: 0.91,
                  collaborative_score: 0.0,
                  final_score: 0.91,
                  cf_available: false,
                  cf_fallback_applied: false,
                  is_new_provider: true,
                },
                matched_attributes: ["Matches selected specialty: Cardiology", "Matches preferred location: Mumbai"],
                explanation: "Ranked using cold start content attribute matching. Not clinical suitability.",
                data_completeness: "Synthetic demo provider data.",
                verification_status: "synthetic demo — not verified",
                qualification_information: "Not provided.",
                availability: { demo_signal: 0.78, is_bookable: false, description: "Synthetic only." },
              },
            ],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/providers/demo-cardio-1/save") && init?.method === "POST") {
        return new Response(JSON.stringify({ status: "saved", provider_id: "demo-cardio-1" }), {
          status: 201,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response("{}", { status: 200, headers: { "content-type": "application/json" } });
    });
    vi.stubGlobal("fetch", fetchMock);

    renderWithProviders(<RecommendationsPage />, ["/recommendations"]);
    await waitFor(() => expect(screen.getByDisplayValue("Cardiology")).toBeInTheDocument());

    fireEvent.click(screen.getByRole("button", { name: /Generate recommendations/i }));
    expect(await screen.findByText("Riverheart Demo Clinic")).toBeInTheDocument();
    expect(screen.getByText(/Cold-Start Content Matching/i)).toBeInTheDocument();
    expect(screen.getByText(/Matches preferred location: Mumbai/i)).toBeInTheDocument();
    expect(screen.getByText(/Not clinical suitability/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /^Save$/i }));
    expect(await screen.findByRole("button", { name: /^Saved$/i })).toBeInTheDocument();
  });

  it("renders saved providers and supports removing them", async () => {
    localStorage.setItem("healthwise_token", "fake-token");
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/v1/users/me")) {
        return new Response(
          JSON.stringify({
            id: "u1",
            email: "u1@example.com",
            full_name: "Test User",
            role: "patient",
            is_active: true,
            created_at: "2026-11-26T00:00:00Z",
            profile: null,
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/providers/saved")) {
        return new Response(
          JSON.stringify([
            {
              id: "demo-pulmo-1",
              name: "LungCare Demo Practice",
              specialty: "Pulmonology",
              location: "Mumbai",
              consultation_type: "in-person",
              is_demo: true,
              verification_status: "synthetic demo — not verified",
              qualification_information: "Not provided",
              availability: { demo_signal: 0.84, is_bookable: false, description: "Synthetic" },
            },
          ]),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/providers/demo-pulmo-1/save") && init?.method === "DELETE") {
        return new Response(null, { status: 204 });
      }
      return new Response("{}", { status: 200, headers: { "content-type": "application/json" } });
    });
    vi.stubGlobal("fetch", fetchMock);

    renderWithProviders(<SavedProvidersPage />, ["/saved"]);
    expect(await screen.findByText("LungCare Demo Practice")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Remove LungCare Demo Practice" }));
    expect(await screen.findByText("No saved providers yet")).toBeInTheDocument();
  });
});
