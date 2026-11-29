import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api, assistantApi } from "../api";
import DashboardPage from "./DashboardPage";

vi.mock("../api", () => ({
  api: vi.fn(),
  assistantApi: { history: vi.fn() },
}));
const mockedApi = vi.mocked(api);
const mockedAssistantHistory = vi.mocked(assistantApi.history);

describe("DashboardPage", () => {
  beforeEach(() => {
    mockedAssistantHistory.mockResolvedValue({ items: [], total: 0, page: 1, page_size: 5, total_pages: 0 });
    mockedApi.mockResolvedValue({
      assessment_count: 2,
      recommendation_count: 1,
      saved_provider_count: 0,
      profile_completion: { completed: 2, total: 6, percentage: 33 },
      recent_assessments: [{
        id: "assessment-1",
        created_at: "2026-11-21T00:00:00Z",
        severity: "moderate",
        emergency: false,
        symptoms: ["cough"],
      }],
      recent_recommendations: [],
      saved_providers: [],
      recent_activity: [],
    });
  });

  it("renders patient-scoped counts, history, and profile completion from the dashboard API", async () => {
    render(<MemoryRouter><DashboardPage /></MemoryRouter>);
    expect(await screen.findByText("2", { selector: "strong" })).toBeInTheDocument();
    expect(screen.getByText("1", { selector: "strong" })).toBeInTheDocument();
    expect(screen.getByText("33%", { selector: "strong" })).toBeInTheDocument();
    expect(screen.getByText("cough")).toBeInTheDocument();
    expect(mockedApi).toHaveBeenCalledWith("/api/v1/patients/me/dashboard");
  });

  it("renders typed recommendation details instead of stringifying result objects", async () => {
    const createdAt = "2026-11-21T00:00:00Z";
    mockedApi.mockResolvedValue({
      assessment_count: 1,
      recommendation_count: 1,
      saved_provider_count: 0,
      profile_completion: { completed: 0, total: 6, percentage: 0 },
      recent_assessments: [],
      recent_recommendations: [{
        id: "recommendation-42",
        created_at: createdAt,
        items: [
          {
            provider_id: "provider-1",
            provider_name: "Harbor General Clinic",
            specialty: "General Medicine",
            rank: 1,
            explanation: "Best location and consultation match.",
          },
          {
            provider_id: "provider-2",
            provider_name: "Riverheart Demo Clinic",
            specialty: "Cardiology",
            rank: 2,
            explanation: "Second-ranked compatible demo provider.",
          },
        ],
      }],
      saved_providers: [],
      recent_activity: [],
    });

    const { container } = render(<MemoryRouter><DashboardPage /></MemoryRouter>);
    const formattedDate = new Date(createdAt).toLocaleString(undefined, {
      dateStyle: "medium",
      timeStyle: "short",
    });
    expect(await screen.findByText("Recommendation ID: recommendation-42")).toBeInTheDocument();
    expect(screen.getByText("#1 Harbor General Clinic")).toBeInTheDocument();
    expect(screen.getByText("General Medicine")).toBeInTheDocument();
    expect(screen.getByText("Best location and consultation match.")).toBeInTheDocument();
    expect(screen.getByText("#2 Riverheart Demo Clinic")).toBeInTheDocument();
    expect(screen.getByText(formattedDate)).toBeInTheDocument();
    expect(container).not.toHaveTextContent("[object Object]");
  });

  it("shows recent user-owned assistant conversations and links back to the thread", async () => {
    mockedAssistantHistory.mockResolvedValue({
      items: [{
        id: "thread-7", title: "Headache self-care", question: "How can I manage a headache?",
        answer: "Source-limited answer", explanation: "", limitations: "", professional_care: "",
        sources: [], retrieval_status: "sources_retrieved", generation: "local_evidence_template",
        conversation_id: "thread-7", caution: "Education only.", created_at: "2026-11-29T00:00:00Z",
        updated_at: "2026-11-29T01:00:00Z", turn_count: 2,
      }],
      total: 1, page: 1, page_size: 5, total_pages: 1,
    });
    render(<MemoryRouter><DashboardPage /></MemoryRouter>);
    const link = await screen.findByRole("link", { name: "Headache self-care" });
    expect(link).toHaveAttribute("href", "/assistant?conversation=thread-7");
    expect(screen.getByText(/2 turns/)).toBeInTheDocument();
  });
});
