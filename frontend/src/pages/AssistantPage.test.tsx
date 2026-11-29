import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { assistantApi } from "../api";
import AssistantPage from "./AssistantPage";

vi.mock("../api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../api")>()),
  assistantApi: {
    ask: vi.fn(),
    history: vi.fn(),
    getConversation: vi.fn(),
    feedback: vi.fn(),
    deleteConversation: vi.fn(),
  },
}));

const mockedAssistantApi = vi.mocked(assistantApi);
afterEach(() => {
  cleanup();
  vi.clearAllMocks();
  localStorage.clear();
  window.history.replaceState({}, "", "/");
});

describe("AssistantPage", () => {
  beforeEach(() => {
    mockedAssistantApi.history.mockResolvedValue({ items: [], total: 0, page: 1, page_size: 30, total_pages: 0 });
    mockedAssistantApi.feedback.mockResolvedValue({ status: "recorded" });
  });

  it("renders source citations and submits feedback for an answer", async () => {
    mockedAssistantApi.ask.mockResolvedValue({
      answer: "Acute coughs usually last two to three weeks.",
      explanation: "Summary from an approved source.",
      limitations: "This cannot determine an individual cause.",
      professional_care: "Talk with a qualified professional about personal symptoms.",
      sources: [{
        id: "medlineplus-cough", title: "Cough", source: "MedlinePlus", publisher: "U.S. National Library of Medicine",
        url: "https://medlineplus.gov/cough.html", updated_date: "2026-11-21",
        passage_ids: ["medlineplus:1543:passage:7240a05e24abb431"],
        passages: [{ id: "medlineplus:1543:passage:7240a05e24abb431", excerpt: "Water can help ease your cough." }],
      }],
      retrieval_status: "sources_retrieved",
      generation: "extractive",
      conversation_id: "conversation-1",
      caution: "General health education only.",
    });

    render(<AssistantPage />);
    fireEvent.change(screen.getByLabelText("Question"), { target: { value: "How long can an acute cough last?" } });
    fireEvent.click(screen.getByRole("button", { name: /Ask/ }));

    expect(await screen.findByText("Acute coughs usually last two to three weeks.")).toBeInTheDocument();
    expect(screen.getByText("Local extractive RAG")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Cough/ })).toHaveAttribute("href", "https://medlineplus.gov/cough.html");
    fireEvent.click(screen.getByText("Evidence passage medlineplus:1543:passage:7240a05e24abb431"));
    expect(screen.getByText("Water can help ease your cough.")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Helpful answer" }));
    await waitFor(() => expect(mockedAssistantApi.feedback).toHaveBeenCalledWith({ conversation_id: "conversation-1", helpful: true }));
    expect(screen.getByText("Thanks for your feedback")).toBeInTheDocument();
  });

  it("shows an abstention without source cards when retrieval is empty", async () => {
    mockedAssistantApi.ask.mockResolvedValue({
      answer: "I could not find sufficiently relevant information in the approved sources.",
      explanation: "No source met the relevance threshold.",
      limitations: "The available knowledge collection is limited.",
      professional_care: "Contact a qualified healthcare professional for personal concerns.",
      sources: [], retrieval_status: "no_relevant_source", generation: "no_generation",
      conversation_id: "conversation-2", caution: "Educational use only.",
    });
    render(<AssistantPage />);
    fireEvent.change(screen.getByLabelText("Question"), { target: { value: "What is the capital of France?" } });
    fireEvent.click(screen.getByRole("button", { name: /Ask/ }));
    expect(await screen.findByText(/could not find sufficiently relevant information/i)).toBeInTheDocument();
    expect(screen.getByText("Local retrieval · insufficient evidence")).toBeInTheDocument();
    expect(screen.queryByText("References used")).not.toBeInTheDocument();
  });

  it("labels cached evidence and renders one warning introduction before deduplicated signs", async () => {
    const retrievedAt = "2026-11-27T22:58:12.387896+00:00";
    mockedAssistantApi.ask.mockResolvedValue({
      answer: "The retrieved sources do not provide self-care steps for this question.",
      explanation: "Cached MedlinePlus results are shown with their original retrieval time.",
      limitations: "General information cannot determine the cause of an individual's symptoms.",
      professional_care: "",
      common_causes: [],
      self_care: [],
      warning_signs_intro: "Get medical help immediately if:",
      warning_signs: ["You have a sudden severe headache. [1]", "You have a stiff neck with fever. [1]"],
      sources: [{
        id: "medlineplus-headache", title: "Headache", source: "MedlinePlus", publisher: "NLM",
        url: "https://medlineplus.gov/headache.html", retrieved_at: retrievedAt, from_cache: true,
      }],
      retrieval_status: "sources_retrieved",
      retrieval_mode: "cached",
      live_search_status: "cached_results",
      generation: "local_evidence_template",
      caution: "General health education only.",
    });

    render(<AssistantPage />);
    fireEvent.change(screen.getByLabelText("Question"), { target: { value: "What should I do about a headache?" } });
    fireEvent.click(screen.getByRole("button", { name: /Ask/ }));

    expect(await screen.findByText("Cached MedlinePlus results")).toBeInTheDocument();
    expect(screen.getByText("Get medical help immediately if:")).toBeInTheDocument();
    expect(screen.getAllByText(/Get medical help immediately if/)).toHaveLength(1);
    const retrievalLine = screen.getByText((content) => content.startsWith("Retrieved ") && content.includes("Cached;"));
    expect(retrievalLine).toHaveTextContent(new Date(retrievedAt).toLocaleString());
    expect(retrievalLine).toHaveTextContent("Cached; not freshly retrieved");
  });

  it("renders flexible answer sections, evidence links, and relevance decisions", async () => {
    mockedAssistantApi.ask.mockResolvedValue({
      answer: "Symptoms and causes are shown only where the source text supported them.",
      explanation: "Evidence is linked to retrieved passages.", limitations: "Entailment was not independently evaluated.",
      professional_care: "", sources: [{ id: "source-1", title: "Asthma", source: "MedlinePlus", publisher: "NLM", url: "https://medlineplus.gov/asthma.html" }],
      sections: [
        { key: "symptoms", title: "Symptoms", evidence_status: "supported_passages", statements: [{ id: "s1", text: "Symptoms can include wheezing. [1]", citation_ids: ["source-1"], source_passage_ids: ["source-1:0"], support_status: "source_linked_extractive", validation_note: "Linked to source text; entailment not evaluated." }] },
        { key: "questions_for_clinician", title: "Questions that may help a clinician", evidence_status: "navigation_prompt", statements: [{ id: "q1", text: "When did the symptoms begin?", citation_ids: [], source_passage_ids: [], support_status: "assistant_prompt", validation_note: "A contextual follow-up prompt, not a medical claim." }] },
      ],
      relevance_audit: [{ source_id: "source-1", title: "Asthma", accepted: true, reasons: ["Topic matched the source title."] }, { source_id: "source-2", title: "Common Infant and Newborn Problems", accepted: false, reasons: ["Population mismatch."] }],
      retrieval_status: "sources_retrieved", generation: "local_evidence_template", caution: "General education only.",
    });
    render(<AssistantPage />);
    fireEvent.change(screen.getByLabelText("Question"), { target: { value: "What symptoms can asthma cause?" } });
    fireEvent.click(screen.getByRole("button", { name: /Ask/ }));
    expect(await screen.findByRole("heading", { name: "Symptoms" })).toBeInTheDocument();
    expect(screen.getByText("Symptoms can include wheezing. [1]")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Questions that may help a clinician" })).toBeInTheDocument();
    fireEvent.click(screen.getByText("How sources were screened"));
    expect(screen.getByText(/Common Infant and Newborn Problems: not selected/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Asthma/ })).toHaveAttribute("href", "https://medlineplus.gov/asthma.html");
  });

  it("restores and removes a private conversation from history", async () => {
    mockedAssistantApi.history.mockResolvedValue({
      items: [{
        id: "history-1", question: "How long can an acute cough last?", answer: "An acute cough can last a few weeks.",
        explanation: "Source summary.", limitations: "General information only.", professional_care: "Ask a qualified professional.",
        sources: [], retrieval_status: "sources_retrieved", generation: "extractive", conversation_id: "history-1",
        caution: "Educational use only.", created_at: "2026-11-26T00:00:00Z",
      }],
      total: 1, page: 1, page_size: 30, total_pages: 1,
    });
    mockedAssistantApi.getConversation.mockResolvedValue({
      id: "history-1", question: "How long can an acute cough last?", title: "Cough question",
      answer: "An acute cough can last a few weeks.", explanation: "Source summary.", limitations: "General information only.",
      professional_care: "Ask a qualified professional.", sources: [], retrieval_status: "sources_retrieved",
      generation: "extractive", conversation_id: "history-1", caution: "Educational use only.", created_at: "2026-11-26T00:00:00Z",
      messages: [
        { id: "m1", turn_index: 1, role: "user", content: "How long can an acute cough last?", created_at: "2026-11-26T00:00:00Z" },
        { id: "m2", turn_index: 1, role: "assistant", content: "An acute cough can last a few weeks.", response: { answer: "An acute cough can last a few weeks.", explanation: "Source summary.", limitations: "General information only.", professional_care: "Ask a qualified professional.", sources: [], retrieval_status: "sources_retrieved", generation: "extractive", conversation_id: "history-1", caution: "Educational use only." }, created_at: "2026-11-26T00:00:00Z" },
      ],
    });
    mockedAssistantApi.deleteConversation.mockResolvedValue(undefined);
    render(<AssistantPage />);
    fireEvent.click(await screen.findByRole("button", { name: /26\/11\/2026/ }));
    expect(await screen.findByText("An acute cough can last a few weeks.")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Delete conversation: How long can an acute cough last/ }));
    await waitFor(() => expect(mockedAssistantApi.deleteConversation).toHaveBeenCalledWith("history-1"));
  });

  it("restores a dashboard-linked conversation from its query parameter", async () => {
    window.history.replaceState({}, "", "/assistant?conversation=linked-thread");
    mockedAssistantApi.getConversation.mockResolvedValue({
      id: "linked-thread", title: "Headache follow-up", question: "How should I deal with it?",
      answer: "The approved source describes broad self-care information.", explanation: "", limitations: "",
      professional_care: "", sources: [], retrieval_status: "sources_retrieved",
      generation: "local_evidence_template", conversation_id: "linked-thread", caution: "Education only.",
      created_at: "2026-11-29T00:00:00Z", messages: [
        { id: "linked-u", turn_index: 1, role: "user", content: "How should I deal with it?", created_at: "2026-11-29T00:00:00Z" },
      ],
    });
    render(<AssistantPage />);
    expect(await screen.findByText("How should I deal with it?")).toBeInTheDocument();
    expect(mockedAssistantApi.getConversation).toHaveBeenCalledWith("linked-thread");
  });

  it("appends follow-up turns, sends the stable thread id, and starts cleanly", async () => {
    mockedAssistantApi.ask
      .mockResolvedValueOnce({
        answer: "A source describes headache warning signs.", explanation: "Local evidence.", limitations: "General information.",
        professional_care: "", sources: [], retrieval_status: "sources_retrieved", generation: "local_evidence_template",
        conversation_id: "thread-1", caution: "Education only.",
      })
      .mockResolvedValueOnce({
        answer: "The source does not provide recovery steps.", explanation: "Local evidence.", limitations: "General information.",
        professional_care: "", sources: [], retrieval_status: "no_relevant_source", generation: "no_generation",
        conversation_id: "thread-1", follow_up_resolved: true, caution: "Education only.",
      })
      .mockResolvedValueOnce({
        answer: "No related local evidence.", explanation: "No source.", limitations: "General information.",
        professional_care: "", sources: [], retrieval_status: "no_relevant_source", generation: "no_generation",
        conversation_id: "thread-2", caution: "Education only.",
      });
    render(<AssistantPage />);
    const input = screen.getByLabelText("Question");
    fireEvent.change(input, { target: { value: "I have a headache. What could cause it?" } });
    fireEvent.click(screen.getByRole("button", { name: /Ask/ }));
    expect(await screen.findByText("A source describes headache warning signs.")).toBeInTheDocument();
    fireEvent.change(input, { target: { value: "What can I do to recover from it?" } });
    fireEvent.click(screen.getByRole("button", { name: /Ask/ }));
    expect(await screen.findByText("The source does not provide recovery steps.")).toBeInTheDocument();
    expect(screen.getByText("I have a headache. What could cause it?")).toBeInTheDocument();
    expect(screen.getByText("What can I do to recover from it?")).toBeInTheDocument();
    expect(mockedAssistantApi.ask).toHaveBeenNthCalledWith(2, "What can I do to recover from it?", "thread-1");

    fireEvent.click(screen.getByRole("button", { name: /New/ }));
    fireEvent.change(input, { target: { value: "What is asthma?" } });
    fireEvent.click(screen.getByRole("button", { name: /Ask/ }));
    expect(await screen.findByText("No related local evidence.")).toBeInTheDocument();
    expect(mockedAssistantApi.ask).toHaveBeenNthCalledWith(3, "What is asthma?", undefined);
  });
});
