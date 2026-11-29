import { FormEvent, useCallback, useEffect, useState } from "react";
import { BookOpenText, Bot, MessageSquareText, Plus, Send, ShieldAlert, ThumbsDown, ThumbsUp, Trash2 } from "lucide-react";
import { assistantApi } from "../api";
import type { AssistantChatMessage, AssistantConversation, AssistantResponse } from "../types";

const ACTIVE_CONVERSATION_KEY = "healthwise_assistant_conversation";

function responseModeLabel(generation: string): string {
  if (generation === "local_evidence_template") return "Local evidence-based answer";
  if (generation === "local_extractive") return "Local extractive RAG";
  if (generation === "no_generation") return "Local retrieval · insufficient evidence";
  if (generation === "deterministic-safety") return "Deterministic safety response";
  if (generation === "safety_boundary") return "Safety guidance";
  return generation === "extractive" ? "Local extractive RAG" : "Local response";
}

function retrievalModeLabel(mode: AssistantResponse["retrieval_mode"], status: AssistantResponse["live_search_status"]): string {
  if (mode === "live") return "Live MedlinePlus results";
  if (mode === "cached") return "Cached MedlinePlus results";
  if (mode === "local_fallback") return status === "unavailable" ? "Local evidence · live search unavailable" : "Local evidence · no live match";
  if (mode === "unavailable") return "Online and local evidence unavailable";
  if (mode === "no_results") return "No relevant live or local evidence";
  return "Local knowledge base";
}

function AssistantAnswerMessage({
  response,
  onRate,
  feedbackSent,
}: {
  response: AssistantResponse;
  onRate: (conversationId: string, helpful: boolean) => void;
  feedbackSent: boolean;
}) {
  return (
    <div className="chat-answer" aria-live="polite">
      <strong className="assistant-response-title"><Bot size={17} /> HealthWise AI <span>{responseModeLabel(response.generation)}</span></strong>
      <small className="muted assistant-retrieval-status">{retrievalModeLabel(response.retrieval_mode, response.live_search_status)}</small>
      {response.follow_up_resolved && <small className="muted">Follow-up interpreted with the previous question</small>}
      <section className="assistant-evidence-section" aria-label="What this could mean">
        <h3>What this could mean</h3>
        <p className="assistant-answer-text">{response.answer}</p>
      </section>
      {response.explanation && <p className="assistant-explanation">{response.explanation}</p>}
      {response.sections?.length ? response.sections.map((section) => (
        <section className={`assistant-evidence-section${section.key === "warning_signs" ? " warning" : ""}`} key={section.key}>
          <h3>{section.title}</h3>
          <ul>{section.statements.map((statement) => <li key={statement.id}>
            {statement.text}
            {!!statement.source_passage_ids?.length && <small className="passage-reference">Evidence passage: {statement.source_passage_ids.join(", ")}</small>}
          </li>)}</ul>
          {section.statements.some((statement) => statement.validation_note) && <details><summary>Evidence and validation notes</summary><ul>{section.statements.map((statement) => <li key={`${statement.id}-note`}>{statement.validation_note}</li>)}</ul></details>}
        </section>
      )) : <>
        {!!response.common_causes?.length && <section className="assistant-evidence-section"><h3>Common possible causes in these sources</h3><ul>{response.common_causes.map((item, index) => <li key={`${index}-${item}`}>{item}</li>)}</ul></section>}
        {!!response.self_care?.length && <section className="assistant-evidence-section"><h3>General steps described by sources</h3><ul>{response.self_care.map((item, index) => <li key={`${index}-${item}`}>{item}</li>)}</ul></section>}
        {!!response.warning_signs?.length && <section className="assistant-evidence-section warning"><h3>Warning signs mentioned by sources</h3>{response.warning_signs_intro && <p>{response.warning_signs_intro}</p>}<ul>{response.warning_signs.map((item, index) => <li key={`${index}-${item}`}>{item}</li>)}</ul></section>}
        {!!response.follow_up_questions?.length && <section className="assistant-evidence-section"><h3>Questions that may help a clinician</h3><ul>{response.follow_up_questions.map((item) => <li key={item}>{item}</li>)}</ul></section>}
      </>}
      {!!response.relevance_audit?.length && <details className="assistant-relevance-audit"><summary>How sources were screened</summary><ul>{response.relevance_audit.map((decision, index) => <li key={`${String(decision.source_id ?? index)}-${index}`}><strong>{String(decision.title ?? "Source")}: {decision.accepted ? "selected" : "not selected"}</strong>{Array.isArray(decision.reasons) && <ul>{decision.reasons.map((reason, reasonIndex) => <li key={reasonIndex}>{String(reason)}</li>)}</ul>}</li>)}</ul><small>Screening uses topic, intent, population, source and date heuristics; it is not a medical entailment check.</small></details>}
      {response.sources.length > 0 && (
        <div className="citation-list">
          <strong><BookOpenText size={16} /> References used</strong>
          {response.sources.some((source) => source.provider === "MedlinePlus Web Service") && <small>Source material is attributed to MedlinePlus. HealthWise AI is not endorsed by MedlinePlus or the National Library of Medicine.</small>}
          {response.sources.map((source, index) => (
            <div className="citation-item" key={source.id}>
              <a href={source.url} target="_blank" rel="noreferrer">
                <span className="citation-number">{index + 1}</span>
                <span><b>{source.title}</b><small>Source: {source.source}, {source.publisher || "publisher not specified"}{source.updated_date ? ` · Updated ${source.updated_date}` : ""}</small>{source.description && <small>{source.description}</small>}<small>{source.retrieved_at ? `Retrieved ${new Date(source.retrieved_at).toLocaleString()}` : "Retrieval date unavailable"}{source.from_cache ? " · Cached; not freshly retrieved" : ""}</small></span>
              </a>
              {!!source.passages?.length && <div className="citation-passages">{source.passages.map((passage) => <details key={passage.id}><summary>Evidence passage {passage.id}</summary><p>{passage.excerpt}</p></details>)}</div>}
            </div>
          ))}
        </div>
      )}
      {response.retrieval_status === "no_relevant_source" && <p className="assistant-explanation">The available approved sources do not contain sufficiently relevant information for this question. You can search the Knowledge Center or contact a qualified healthcare professional for personal concerns.</p>}
      <div className="assistant-boundary-grid">
        {response.limitations && <div><strong>Limitations</strong><p>{response.limitations}</p></div>}
        {response.professional_care && <div><strong>When to seek care</strong><p>{response.professional_care}</p></div>}
      </div>
      <div className="assistant-answer-footer">
        <small>{response.caution}</small>
        {response.conversation_id && <div className="assistant-feedback" aria-label="Rate this answer">
          <span>{feedbackSent ? "Thanks for your feedback" : "Was this useful?"}</span>
          <button type="button" aria-label="Helpful answer" disabled={feedbackSent} onClick={() => onRate(response.conversation_id!, true)}><ThumbsUp size={15} /></button>
          <button type="button" aria-label="Not helpful" disabled={feedbackSent} onClick={() => onRate(response.conversation_id!, false)}><ThumbsDown size={15} /></button>
        </div>}
      </div>
    </div>
  );
}

export default function AssistantPage() {
  const requestedConversationId = new URLSearchParams(window.location.search).get("conversation");
  const [question, setQuestion] = useState("");
  const [conversationId, setConversationId] = useState(() => localStorage.getItem(ACTIVE_CONVERSATION_KEY));
  const [messages, setMessages] = useState<AssistantChatMessage[]>([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [history, setHistory] = useState<AssistantConversation[]>([]);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [feedbackSent, setFeedbackSent] = useState<Set<string>>(() => new Set());

  const loadHistory = useCallback(async () => {
    try {
      const response = await assistantApi.history({ page_size: 30 });
      setHistory(response.items);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Conversation history could not be loaded.");
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadHistory();
    const savedId = requestedConversationId || localStorage.getItem(ACTIVE_CONVERSATION_KEY);
    if (savedId) {
      void assistantApi.getConversation(savedId).then((conversation) => {
        setConversationId(conversation.id);
        setMessages(conversation.messages ?? []);
      }).catch(() => {
        localStorage.removeItem(ACTIVE_CONVERSATION_KEY);
        setConversationId(null);
      });
    }
  }, [loadHistory, requestedConversationId]);

  async function ask(event: FormEvent) {
    event.preventDefault();
    const submittedQuestion = question.trim();
    if (!submittedQuestion || loading) return;
    setLoading(true);
    setError("");
    try {
      const response = await assistantApi.ask(submittedQuestion, conversationId ?? undefined);
      const nextConversationId = response.conversation_id;
      if (nextConversationId) {
        setConversationId(nextConversationId);
        localStorage.setItem(ACTIVE_CONVERSATION_KEY, nextConversationId);
      }
      const turnIndex = Math.floor(messages.length / 2) + 1;
      const timestamp = new Date().toISOString();
      setMessages((current) => [
        ...current,
        { id: `local-user-${Date.now()}`, turn_index: turnIndex, role: "user", content: submittedQuestion, created_at: timestamp },
        { id: `local-assistant-${Date.now()}`, turn_index: turnIndex, role: "assistant", content: response.answer, response, created_at: timestamp },
      ]);
      setQuestion("");
      await loadHistory();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "The assistant request failed.");
    } finally {
      setLoading(false);
    }
  }

  async function rateAnswer(targetConversationId: string, helpful: boolean) {
    if (feedbackSent.has(targetConversationId)) return;
    try {
      await assistantApi.feedback({ conversation_id: targetConversationId, helpful });
      setFeedbackSent((current) => new Set(current).add(targetConversationId));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Feedback could not be recorded.");
    }
  }

  async function removeConversation(targetConversationId: string) {
    try {
      await assistantApi.deleteConversation(targetConversationId);
      setHistory((items) => items.filter((item) => item.id !== targetConversationId));
      if (targetConversationId === conversationId) startNewConversation();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Conversation could not be deleted.");
    }
  }

  async function restoreConversation(item: AssistantConversation) {
    setLoading(true);
    setError("");
    try {
      const conversation = await assistantApi.getConversation(item.id);
      setConversationId(conversation.id);
      localStorage.setItem(ACTIVE_CONVERSATION_KEY, conversation.id);
      setMessages(conversation.messages ?? []);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Conversation could not be opened.");
    } finally {
      setLoading(false);
    }
  }

  function startNewConversation() {
    setConversationId(null);
    setMessages([]);
    setQuestion("");
    localStorage.removeItem(ACTIVE_CONVERSATION_KEY);
    setError("");
  }

  return (
    <div className="page assistant-page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">Source grounded health education</div>
          <h1>Ask a general health question</h1>
        </div>
      </div>
      <div className="assistant-disclaimer" role="note">
        <ShieldAlert size={18} />
        <span>Educational information only. This assistant does not diagnose, prescribe, or advise changing prescribed medicines. Avoid sharing names or other identifying details.</span>
      </div>

      <div className="assistant-layout">
        <section className="assistant-panel" aria-label="Health information chat">
          {messages.length === 0 && !loading && (
            <div className="chat-empty">
              <Bot size={32} />
              <p>Answers are based on approved health education sources. Each response shows the references used and where the information may be limited.</p>
            </div>
          )}
          {messages.map((message) => (
            <article className={`chat-message ${message.role}`} key={message.id}>
              {message.role === "user" ? (
                <div className="assistant-question"><strong>You asked</strong><p>{message.content}</p></div>
              ) : message.response ? (
                <AssistantAnswerMessage
                  response={message.response}
                  feedbackSent={feedbackSent.has(message.response.conversation_id ?? "")}
                  onRate={(id, helpful) => void rateAnswer(id, helpful)}
                />
              ) : <div className="chat-answer"><strong>HealthWise AI</strong><p>{message.content}</p></div>}
            </article>
          ))}
          {loading && <div className="loading-message" role="status">Searching approved sources and preparing a grounded answer…</div>}
          {error && <div className="error" role="alert">{error}</div>}
          <form onSubmit={ask} aria-busy={loading}>
            <label className="sr-only" htmlFor="assistant-question">Question</label>
            <input id="assistant-question" value={question} onChange={(event) => setQuestion(event.target.value)} placeholder="Ask a general health education question…" required maxLength={500} />
            <button className="button primary" type="submit" disabled={loading || !question.trim()}>{loading ? "Searching…" : <><Send size={15} /> Ask</>}</button>
          </form>
        </section>

        <aside className="assistant-history panel" aria-label="Conversation history">
          <div className="assistant-history-heading"><h2><MessageSquareText size={18} /> Conversations</h2><button type="button" className="button secondary" onClick={startNewConversation}><Plus size={15} /> New</button><span>{history.length}</span></div>
          {historyLoading ? <p className="muted" role="status">Loading your history…</p> : history.length === 0 ? (
            <p className="muted">Your questions will appear here. Conversation history is private to your account and can be removed.</p>
          ) : (
            <ul>{history.map((item) => <li key={item.id}>
              <button type="button" className="assistant-history-item" onClick={() => void restoreConversation(item)}>
                <span>{item.title || item.question}</span><small>{item.turn_count ?? 1} turns · {new Date(item.updated_at ?? item.created_at).toLocaleDateString()}</small>
              </button>
              <button type="button" className="assistant-delete-button" aria-label={`Delete conversation: ${item.question}`} onClick={() => void removeConversation(item.id)}><Trash2 size={15} /></button>
            </li>)}</ul>
          )}
        </aside>
      </div>
    </div>
  );
}
