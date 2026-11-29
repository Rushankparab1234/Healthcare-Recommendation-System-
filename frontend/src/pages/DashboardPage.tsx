import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  ArrowRight,
  Bookmark,
  ClipboardList,
  Clock,
  SlidersHorizontal,
  Sparkles,
  UserRound,
} from "lucide-react";
import { api, assistantApi } from "../api";
import { ErrorAlert } from "../components/UiPrimitives";
import type {
  DashboardData,
  InteractionRecord,
  PaginatedResponse,
  AssistantConversation,
  UserPreferences,
} from "../types";

function formatDate(value: string) {
  return new Date(value).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

export default function DashboardPage() {
  const [data, setData] = useState<DashboardData | null>(null);
  const [preferences, setPreferences] = useState<UserPreferences | null>(null);
  const [recentViews, setRecentViews] = useState<InteractionRecord[]>([]);
  const [recentAssistantConversations, setRecentAssistantConversations] = useState<AssistantConversation[]>([]);
  const [error, setError] = useState("");
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    let active = true;
    setError("");

    api<DashboardData>("/api/v1/patients/me/dashboard")
      .then((dashboard) => {
        if (active) setData(dashboard);
      })
      .catch((cause: unknown) => {
        if (active) {
          setError(cause instanceof Error ? cause.message : "Unable to load your dashboard.");
        }
      });

    // Optional enrichment calls: ignore gracefully when mocked or unavailable in minimal views
    api<UserPreferences>("/api/v1/users/me/preferences")
      .then((prefs) => {
        if (active && prefs && Array.isArray(prefs.preferred_specialties)) {
          setPreferences(prefs);
        }
      })
      .catch(() => undefined);

    api<PaginatedResponse<InteractionRecord>>(
      "/api/v1/interactions?interaction_type=view&page_size=10",
    )
      .then((res) => {
        if (active && res && Array.isArray(res.items)) {
          const seen = new Set<string>();
          const unique: InteractionRecord[] = [];
          for (const item of res.items) {
            if (!seen.has(item.provider_id)) {
              seen.add(item.provider_id);
              unique.push(item);
            }
            if (unique.length >= 5) break;
          }
          setRecentViews(unique);
        }
      })
      .catch(() => undefined);

    assistantApi.history({ page_size: 5 })
      .then((response) => {
        if (active) setRecentAssistantConversations(response.items);
      })
      .catch(() => undefined);

    return () => {
      active = false;
    };
  }, [reloadKey]);

  const displayName = localStorage.getItem("healthwise_name") || "there";

  return (
    <div className="page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">Patient overview</div>
          <h1>Welcome back, {displayName}</h1>
        </div>
        <div className="heading-actions">
          <Link className="button" to="/providers">
            Browse providers
          </Link>
          <Link className="button primary" to="/recommendations">
            <Sparkles size={16} /> Get recommendations
          </Link>
        </div>
      </div>

      {error && <ErrorAlert message={error} onRetry={() => setReloadKey((k) => k + 1)} />}

      {!data && !error && (
        <div className="panel" role="status">
          Loading your patient dashboard…
        </div>
      )}

      {data && (
        <>
          <div className="stats-grid">
            <section className="stat-card">
              <span className="stat-icon teal">
                <ClipboardList />
              </span>
              <div>
                <small>Total assessments</small>
                <strong>{data.assessment_count}</strong>
              </div>
            </section>
            <section className="stat-card">
              <span className="stat-icon blue">
                <Activity />
              </span>
              <div>
                <small>Recommendations</small>
                <strong>{data.recommendation_count}</strong>
              </div>
            </section>
            <section className="stat-card">
              <span className="stat-icon gold">
                <UserRound />
              </span>
              <div>
                <small>Profile completed</small>
                <strong>{data.profile_completion.percentage}%</strong>
              </div>
            </section>
          </div>

          <section className="panel preference-summary-card">
            <div className="panel-heading">
              <h2>
                <SlidersHorizontal size={18} /> Discovery preferences
              </h2>
              <Link to="/onboarding">Edit onboarding wizard →</Link>
            </div>
            {preferences &&
            (preferences.preferred_specialties.length ||
              preferences.preferred_locations.length ||
              preferences.preferred_consultation_types.length ||
              preferences.preferred_languages.length) ? (
              <div className="pref-pill-grid">
                <div>
                  <small>Specialties</small>
                  <strong>{preferences.preferred_specialties.join(", ") || "Any"}</strong>
                </div>
                <div>
                  <small>Locations</small>
                  <strong>{preferences.preferred_locations.join(", ") || "Any"}</strong>
                </div>
                <div>
                  <small>Consultation</small>
                  <strong>{preferences.preferred_consultation_types.join(", ") || "Any"}</strong>
                </div>
                <div>
                  <small>Languages</small>
                  <strong>{preferences.preferred_languages.join(", ") || "Any"}</strong>
                </div>
                <div>
                  <small>Budget / Experience</small>
                  <strong>
                    {preferences.max_budget_inr !== null
                      ? `≤ INR ${preferences.max_budget_inr}`
                      : "No budget cap"}{" "}
                    ·{" "}
                    {preferences.min_experience_years !== null
                      ? `${preferences.min_experience_years}+ yrs`
                      : "Any exp."}
                  </strong>
                </div>
              </div>
            ) : (
              <div className="inline-cta-row">
                <p className="muted">
                  Set your specialty, location, language, and budget preferences to personalize
                  cold-start and hybrid recommendations.
                </p>
                <Link className="button" to="/onboarding">
                  Configure preferences <ArrowRight size={15} />
                </Link>
              </div>
            )}
          </section>

          <div className="content-grid dashboard-panels">
            <section className="panel">
              <div className="panel-heading">
                <h2>Recent recommendations</h2>
                <Link to="/recommendations">View all</Link>
              </div>
              {data.recent_recommendations.length ? (
                <ul className="activity-list">
                  {data.recent_recommendations.map((item) => (
                    <li key={item.id}>
                      <strong>Recommendation</strong>
                      <small>Recommendation ID: {item.id}</small>
                      <span>{formatDate(item.created_at)}</span>
                      {item.items.length ? (
                        <ol className="recommendation-items">
                          {item.items.map((recommendation) => (
                            <li
                              className="recommendation-item"
                              key={`${recommendation.provider_id ?? recommendation.provider_name}-${recommendation.rank}`}
                            >
                              <strong>
                                #{recommendation.rank} {recommendation.provider_name}
                              </strong>
                              <span>{recommendation.specialty}</span>
                              <p>{recommendation.explanation}</p>
                            </li>
                          ))}
                        </ol>
                      ) : (
                        <span>No provider matches were recorded.</span>
                      )}
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="muted">
                  Recommendations appear after you run discovery preferences or complete an
                  assessment with an explicitly selected specialty.
                </p>
              )}
            </section>

            <section className="panel">
              <div className="panel-heading">
                <h2>Recent assessments</h2>
                <Link to="/assessment">New</Link>
              </div>
              {data.recent_assessments.length ? (
                <ul className="activity-list">
                  {data.recent_assessments.map((item) => (
                    <li key={item.id}>
                      <strong>
                        {item.symptoms.length ? item.symptoms.join(", ") : "Symptom review"}
                      </strong>
                      <span>
                        {formatDate(item.created_at)} ·{" "}
                        {item.severity || "severity not specified"}
                      </span>
                      {item.emergency && <b className="badge danger">Urgent-care pathway</b>}
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="muted">No assessments recorded yet.</p>
              )}
            </section>
          </div>

          <div className="content-grid dashboard-panels">
            <section className="panel">
              <div className="panel-heading">
                <h2>
                  Saved demo providers <span className="badge">DEMO DATA</span>
                </h2>
                <Link to="/saved">
                  <Bookmark size={15} /> {data.saved_provider_count} saved
                </Link>
              </div>
              {data.saved_providers.length ? (
                <ul className="activity-list">
                  {data.saved_providers.map((provider) => (
                    <li key={provider.id}>
                      <Link to={`/providers/${provider.id}`}>
                        <strong>{provider.name}</strong>
                      </Link>
                      <span>
                        {provider.specialty} · {provider.location} · {provider.consultation_type}
                      </span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="muted">
                  Save a provider from discovery to see it here. Demo providers are not verified or
                  bookable.
                </p>
              )}
            </section>

            <section className="panel">
              <div className="panel-heading">
                <h2>
                  <Clock size={17} /> Recently viewed providers
                </h2>
                <Link to="/providers">Explore directory</Link>
              </div>
              {recentViews.length ? (
                <ul className="activity-list">
                  {recentViews.map((view) => (
                    <li key={view.id}>
                      <Link to={`/providers/${view.provider_id}`}>
                        <strong>{view.provider_name || view.provider_id}</strong>
                      </Link>
                      <span>
                        {view.provider_specialty || "Provider"} · Viewed {formatDate(view.created_at)}
                      </span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="muted">
                  Providers you inspect in detail will appear here. Viewing a provider never counts
                  as negative feedback.
                </p>
              )}
            </section>
          </div>

          <section className="panel">
            <div className="panel-heading">
              <h2>Recent assistant conversations</h2>
              <Link to="/assistant">Open health assistant</Link>
            </div>
            {recentAssistantConversations.length ? (
              <ul className="activity-list">
                {recentAssistantConversations.map((conversation) => (
                  <li key={conversation.id}>
                    <Link to={`/assistant?conversation=${encodeURIComponent(conversation.id)}`}>
                      <strong>{conversation.title || conversation.question}</strong>
                    </Link>
                    <span>{conversation.turn_count ?? 1} turns · {formatDate(conversation.updated_at ?? conversation.created_at)}</span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="muted">No assistant conversations yet. Ask a general health education question to start one.</p>
            )}
          </section>

          <section className="panel profile-progress">
            <div>
              <div className="eyebrow">Profile completeness</div>
              <p>
                {data.profile_completion.completed} of {data.profile_completion.total} profile
                fields completed.
              </p>
            </div>
            <progress
              value={data.profile_completion.percentage}
              max="100"
              aria-label="Profile completion"
            />
            <Link className="button" to="/profile">
              Review profile
            </Link>
          </section>

          <footer className="disclaimer">
            HealthWise AI provides navigation and general information only. It does not diagnose,
            prescribe, or claim clinical suitability.
          </footer>
        </>
      )}
    </div>
  );
}
