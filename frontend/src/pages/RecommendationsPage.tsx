import { FormEvent, useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Bookmark,
  CheckCircle2,
  History,
  IndianRupee,
  Languages,
  MapPin,
  ShieldCheck,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import { providerApi, recommendationApi, userApi } from "../api";
import { DemoNotice, EmptyState, ErrorAlert, SkeletonGrid } from "../components/UiPrimitives";
import { useToast } from "../context/ToastContext";
import type {
  RecommendationHistoryRecord,
  RecommendationResponse,
  StrategyMetadata,
} from "../types";

const STRATEGY_LABELS: Record<string, string> = {
  cold_start_content: "Cold-Start Content Matching",
  cold_start_diverse_fallback: "Cold-Start Diverse Fallback",
  limited_history_hybrid: "Limited-History Content-Priority Hybrid",
  limited_history_content_priority: "Limited-History Content Priority",
  hybrid_rrf: "Adaptive Hybrid (Reciprocal Rank Fusion)",
  hybrid_weighted: "Weighted Hybrid",
  content_fallback_no_cf: "Content Fallback (No CF Overlap)",
  content_only: "Content-Only",
};

function StrategyBanner({ meta }: { meta: StrategyMetadata }) {
  const label = STRATEGY_LABELS[meta.strategy_used] || meta.strategy_used;
  return (
    <div className="panel strategy-banner">
      <div className="strategy-header">
        <div>
          <div className="eyebrow">
            <Sparkles size={14} /> Active recommendation strategy
          </div>
          <h3>{label}</h3>
        </div>
        <div className="strategy-badges">
          {meta.user_history_tier && (
            <span className="match-chip">Tier: {meta.user_history_tier.replace(/_/g, " ")}</span>
          )}
          {meta.weights && (
            <span className="match-chip">
              Weights: {Math.round(meta.weights.content * 100)}% content /{" "}
              {Math.round(meta.weights.collaborative * 100)}% collaborative
            </span>
          )}
          {meta.diversity_applied && (
            <span className="match-chip">
              Diversity re-ranked
              {meta.intra_list_diversity !== null && meta.intra_list_diversity !== undefined
                ? ` (ILD ${meta.intra_list_diversity.toFixed(2)})`
                : ""}
            </span>
          )}
        </div>
      </div>
      {meta.fallback_reason && <p className="muted">{meta.fallback_reason}</p>}
    </div>
  );
}

export default function RecommendationsPage() {
  const { showToast } = useToast();
  const [tab, setTab] = useState<"discover" | "history">("discover");

  const [specialties, setSpecialties] = useState<string[]>([]);
  const [selectedSpecialty, setSelectedSpecialty] = useState("");
  const [location, setLocation] = useState("");
  const [consultationType, setConsultationType] = useState<"" | "in-person" | "video" | "hybrid">("");
  const [languagesText, setLanguagesText] = useState("");
  const [maxBudget, setMaxBudget] = useState("");
  const [minExperience, setMinExperience] = useState("");
  const [excludeSaved, setExcludeSaved] = useState(true);

  const [result, setResult] = useState<RecommendationResponse | null>(null);
  const [history, setHistory] = useState<RecommendationHistoryRecord[]>([]);
  const [savedIds, setSavedIds] = useState<string[]>([]);
  const [feedbackSent, setFeedbackSent] = useState<Record<string, boolean>>({});
  const [loading, setLoading] = useState(false);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [error, setError] = useState("");

  const loadHistory = useCallback(async () => {
    setHistoryLoading(true);
    try {
      const res = await recommendationApi.history({ page: 1, page_size: 15 });
      setHistory(res.items);
    } catch {
      // Handled when viewing history tab
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    providerApi
      .specialties()
      .then((list) => setSpecialties(list.map((item) => item.name)))
      .catch(() => undefined);

    providerApi
      .listSaved()
      .then((saved) => setSavedIds(saved.map((p) => p.id)))
      .catch(() => undefined);

    userApi
      .getPreferences()
      .then((prefs) => {
        if (prefs.preferred_specialties.length) {
          setSelectedSpecialty((prev) => prev || prefs.preferred_specialties[0]);
        }
        if (prefs.preferred_locations.length) {
          setLocation((prev) => prev || prefs.preferred_locations[0]);
        }
        if (prefs.preferred_consultation_types.length) {
          const ct = prefs.preferred_consultation_types[0];
          if (ct === "in-person" || ct === "video" || ct === "hybrid") {
            setConsultationType((prev) => prev || ct);
          }
        }
        if (prefs.preferred_languages.length) {
          setLanguagesText((prev) => prev || prefs.preferred_languages.join(", "));
        }
        if (prefs.max_budget_inr !== null && prefs.max_budget_inr !== undefined) {
          setMaxBudget((prev) => prev || String(prefs.max_budget_inr));
        }
        if (prefs.min_experience_years !== null && prefs.min_experience_years !== undefined) {
          setMinExperience((prev) => prev || String(prefs.min_experience_years));
        }
      })
      .catch(() => undefined);

    void loadHistory();
  }, [loadHistory]);

  async function runRecommendations(event?: FormEvent) {
    event?.preventDefault();
    if (!selectedSpecialty) {
      setError("Please select an explicit specialty to generate recommendations.");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const parsedLanguages = languagesText
        .split(",")
        .map((item) => item.trim())
        .filter(Boolean);

      const response = await recommendationApi.recommend({
        requested_specialty: selectedSpecialty,
        location: location.trim() || null,
        consultation_type: consultationType || null,
        languages: parsedLanguages.length ? parsedLanguages : null,
        max_budget_inr: maxBudget.trim() ? Number(maxBudget) : null,
        min_experience_years: minExperience.trim() ? Number(minExperience) : null,
        exclude_saved: excludeSaved,
        top_k: 10,
      });
      setResult(response);
      void loadHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not generate recommendations.");
    } finally {
      setLoading(false);
    }
  }

  async function toggleSave(providerId: string, providerName: string) {
    const isSaved = savedIds.includes(providerId);
    try {
      if (isSaved) {
        await providerApi.unsave(providerId);
        setSavedIds((prev) => prev.filter((id) => id !== providerId));
        showToast(`Removed ${providerName} from saved providers.`, "info");
      } else {
        await providerApi.save(providerId);
        setSavedIds((prev) => [...prev, providerId]);
        showToast(`Saved ${providerName} to your shortlist.`, "success");
      }
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Failed to update saved provider.", "error");
    }
  }

  async function sendFeedback(recommendationId: string, useful: boolean) {
    try {
      await recommendationApi.feedback({ recommendation_id: recommendationId, useful });
      setFeedbackSent((prev) => ({ ...prev, [recommendationId]: useful }));
      showToast("Feedback recorded. Thank you!", "success");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Unable to record feedback.", "error");
    }
  }

  return (
    <div className="page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">Personalized matching</div>
          <h1>Provider recommendations</h1>
        </div>
        <div className="tab-switch" role="tablist" aria-label="Recommendation views">
          <button
            type="button"
            role="tab"
            aria-selected={tab === "discover"}
            className={`button ${tab === "discover" ? "primary" : ""}`}
            onClick={() => setTab("discover")}
          >
            <Sparkles size={15} /> Match finder
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "history"}
            className={`button ${tab === "history" ? "primary" : ""}`}
            onClick={() => {
              setTab("history");
              void loadHistory();
            }}
          >
            <History size={15} /> History ({history.length})
          </button>
        </div>
      </div>

      <DemoNotice compact />

      {tab === "discover" && (
        <>
          <form className="panel rec-filter-panel" onSubmit={runRecommendations}>
            <div className="rec-form-grid">
              <label>
                Selected specialty *
                <select
                  value={selectedSpecialty}
                  onChange={(e) => setSelectedSpecialty(e.target.value)}
                  required
                >
                  <option value="">Choose a specialty…</option>
                  {specialties.map((item) => (
                    <option key={item} value={item}>
                      {item}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Preferred location
                <input
                  value={location}
                  onChange={(e) => setLocation(e.target.value)}
                  placeholder="e.g. Mumbai"
                />
              </label>
              <label>
                Consultation mode
                <select
                  value={consultationType}
                  onChange={(e) => setConsultationType(e.target.value as typeof consultationType)}
                >
                  <option value="">Any mode</option>
                  <option value="in-person">In-person</option>
                  <option value="video">Video</option>
                  <option value="hybrid">Hybrid</option>
                </select>
              </label>
              <label>
                Preferred languages
                <input
                  value={languagesText}
                  onChange={(e) => setLanguagesText(e.target.value)}
                  placeholder="English, Hindi"
                />
              </label>
              <label>
                Max budget (INR)
                <input
                  type="number"
                  min={0}
                  value={maxBudget}
                  onChange={(e) => setMaxBudget(e.target.value)}
                  placeholder="Optional"
                />
              </label>
              <label>
                Min experience (years)
                <input
                  type="number"
                  min={0}
                  max={80}
                  value={minExperience}
                  onChange={(e) => setMinExperience(e.target.value)}
                  placeholder="Optional"
                />
              </label>
            </div>
            <div className="rec-form-footer">
              <label className="checkbox-label">
                <input
                  type="checkbox"
                  checked={excludeSaved}
                  onChange={(e) => setExcludeSaved(e.target.checked)}
                />
                Exclude providers already saved in my shortlist
              </label>
              <button type="submit" className="button primary" disabled={loading}>
                <Sparkles size={16} /> {loading ? "Ranking providers…" : "Generate recommendations"}
              </button>
            </div>
          </form>

          {error && <ErrorAlert message={error} />}
          {loading && <SkeletonGrid count={4} />}

          {!loading && !result && !error && (
            <EmptyState
              icon={<Sparkles size={28} />}
              title="Ready to rank matching demo providers"
              description="Choose an explicitly selected specialty and adjust your preferences above, then click Generate recommendations."
            />
          )}

          {!loading && result && (
            <div className="rec-results-stack">
              {result.strategy_metadata && <StrategyBanner meta={result.strategy_metadata} />}

              {result.follow_up && <div className="follow-up">{result.follow_up}</div>}

              {result.items.length === 0 ? (
                <EmptyState
                  title="No eligible providers matched"
                  description="Try relaxing your budget/experience limits or unchecking 'Exclude saved providers'."
                />
              ) : (
                <>
                  <div className="rec-cards-list">
                    {result.items.map((item) => {
                      const isSaved = savedIds.includes(item.provider_id);
                      return (
                        <article className="panel rec-result-card" key={item.provider_id}>
                          <div className="rec-card-top">
                            <div className="rec-title-group">
                              <span className="rank">#{item.rank}</span>
                              <div>
                                <h3>
                                  <Link to={`/providers/${encodeURIComponent(item.provider_id)}`}>
                                    {item.provider_name}
                                  </Link>
                                </h3>
                                <div className="provider-meta-row">
                                  <span>{item.specialty}</span>
                                  <span>
                                    <MapPin size={14} /> {item.location}
                                  </span>
                                  <span>{item.consultation_type}</span>
                                  {item.consultation_fee_inr !== null &&
                                    item.consultation_fee_inr !== undefined && (
                                      <span>
                                        <IndianRupee size={13} /> {item.consultation_fee_inr}
                                      </span>
                                    )}
                                  {item.languages && item.languages.length > 0 && (
                                    <span>
                                      <Languages size={13} /> {item.languages.join(", ")}
                                    </span>
                                  )}
                                </div>
                              </div>
                            </div>

                            <div className="rec-score-pill" title="Preference alignment score only">
                              <small>Alignment score</small>
                              <strong>{item.ranking_score.toFixed(2)}</strong>
                            </div>
                          </div>

                          <div className="chip-row">
                            {item.matched_attributes.map((attr) => (
                              <span key={attr} className="match-chip">
                                <CheckCircle2 size={13} /> {attr}
                              </span>
                            ))}
                          </div>

                          <p className="rec-explanation">{item.explanation}</p>

                          <div className="rec-card-footer">
                            <div className="rec-footer-meta">
                              <span className="badge">SYNTHETIC DEMO · NOT VERIFIED</span>
                              {item.score_breakdown && (
                                <small className="muted">
                                  Content {item.score_breakdown.content_score.toFixed(2)} · CF{" "}
                                  {item.score_breakdown.collaborative_score.toFixed(2)}
                                  {item.score_breakdown.is_new_provider ? " · New provider" : ""}
                                </small>
                              )}
                            </div>

                            <div className="rec-card-actions">
                              <button
                                type="button"
                                className={`save-button ${isSaved ? "saved" : ""}`}
                                onClick={() => void toggleSave(item.provider_id, item.provider_name)}
                              >
                                <Bookmark size={15} fill={isSaved ? "currentColor" : "none"} />
                                {isSaved ? "Saved" : "Save"}
                              </button>
                              <Link
                                className="button"
                                to={`/providers/${encodeURIComponent(item.provider_id)}`}
                              >
                                View details
                              </Link>
                            </div>
                          </div>
                        </article>
                      );
                    })}
                  </div>

                  {result.recommendation_id && (
                    <div className="panel feedback-bar">
                      <div className="feedback-text">
                        <ShieldCheck size={17} />
                        <span>
                          Were these preference matches helpful? (Scores indicate preference
                          alignment, not medical outcomes.)
                        </span>
                      </div>
                      <div className="feedback-actions">
                        <button
                          type="button"
                          className={`button ${
                            feedbackSent[result.recommendation_id] === true ? "primary" : ""
                          }`}
                          onClick={() => void sendFeedback(result.recommendation_id!, true)}
                        >
                          <ThumbsUp size={15} /> Helpful
                        </button>
                        <button
                          type="button"
                          className={`button ${
                            feedbackSent[result.recommendation_id] === false ? "primary" : ""
                          }`}
                          onClick={() => void sendFeedback(result.recommendation_id!, false)}
                        >
                          <ThumbsDown size={15} /> Needs work
                        </button>
                      </div>
                    </div>
                  )}
                </>
              )}
            </div>
          )}
        </>
      )}

      {tab === "history" && (
        <div className="rec-history-list">
          {historyLoading && (
            <div className="panel" role="status">
              Loading recommendation history…
            </div>
          )}
          {!historyLoading && history.length === 0 && (
            <EmptyState
              icon={<History size={28} />}
              title="No recommendation history yet"
              description="Generate recommendations in the Match finder tab to see saved runs here."
            />
          )}
          {!historyLoading &&
            history.map((entry) => (
              <article className="panel history-card" key={entry.id}>
                <div className="panel-heading">
                  <div>
                    <strong>{entry.requested_specialty || "Provider Recommendation"}</strong>
                    <small className="muted">
                      {" "}
                      · {new Date(entry.created_at).toLocaleString()}
                    </small>
                  </div>
                  {entry.strategy_used && (
                    <span className="badge">
                      {STRATEGY_LABELS[entry.strategy_used] || entry.strategy_used}
                    </span>
                  )}
                </div>
                {entry.items.length > 0 ? (
                  <ol className="recommendation-items">
                    {entry.items.slice(0, 5).map((item) => (
                      <li key={`${entry.id}-${item.provider_id}-${item.rank}`} className="recommendation-item">
                        <div className="panel-heading">
                          <Link to={`/providers/${encodeURIComponent(item.provider_id)}`}>
                            <strong>
                              #{item.rank} {item.provider_name}
                            </strong>
                          </Link>
                          <small>{item.location} · {item.consultation_type}</small>
                        </div>
                        <p>{item.explanation}</p>
                      </li>
                    ))}
                  </ol>
                ) : (
                  <p className="muted">No matching items were recorded for this run.</p>
                )}
              </article>
            ))}
        </div>
      )}
    </div>
  );
}
