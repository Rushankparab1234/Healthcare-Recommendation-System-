import { FormEvent, useCallback, useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  ArrowLeft,
  ArrowRight,
  Bookmark,
  BriefcaseMedical,
  CalendarClock,
  IndianRupee,
  Languages,
  MapPin,
  Search,
  Stethoscope,
} from "lucide-react";
import { api } from "../api";
import { DemoNotice, EmptyState, ErrorAlert, SkeletonGrid } from "../components/UiPrimitives";
import { useToast } from "../context/ToastContext";
import type { PaginatedResponse, Provider } from "../types";

type DashboardSaved = { saved_providers: Provider[] };

const PAGE_SIZE = 8;

export default function ProviderDirectory() {
  const { showToast } = useToast();
  const [providers, setProviders] = useState<Provider[]>([]);
  const [total, setTotal] = useState(0);
  const [totalPages, setTotalPages] = useState(1);
  const [page, setPage] = useState(1);

  const [savedIds, setSavedIds] = useState<string[]>([]);
  const [search, setSearch] = useState("");
  const [specialty, setSpecialty] = useState("");
  const [specialtyOptions, setSpecialtyOptions] = useState<string[]>([]);
  const [location, setLocation] = useState("");
  const [consultationType, setConsultationType] = useState("");
  const [language, setLanguage] = useState("");
  const [maxBudget, setMaxBudget] = useState("");
  const [sortBy, setSortBy] = useState("name");
  const [sortOrder, setSortOrder] = useState<"asc" | "desc">("asc");

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [savingId, setSavingId] = useState("");

  const hasCustomQuery = Boolean(
    search.trim() ||
      specialty ||
      location.trim() ||
      consultationType ||
      language.trim() ||
      maxBudget.trim() ||
      sortBy !== "name" ||
      sortOrder !== "asc" ||
      page > 1,
  );

  const loadProviders = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const params = new URLSearchParams();
      if (search.trim()) params.set("search", search.trim());
      if (specialty) params.set("specialty", specialty);
      if (location.trim()) params.set("location", location.trim());
      if (consultationType) params.set("consultation_type", consultationType);
      if (language.trim()) params.set("language", language.trim());
      if (maxBudget.trim()) params.set("max_budget", maxBudget.trim());
      if (hasCustomQuery) {
        params.set("sort_by", sortBy);
        params.set("sort_order", sortOrder);
        params.set("page", String(page));
        params.set("page_size", String(PAGE_SIZE));
        params.set("envelope", "true");
      }

      const query = params.size ? `?${params.toString()}` : "";
      const result = await api<Provider[] | PaginatedResponse<Provider>>(
        `/api/v1/providers${query}`,
      );
      if (Array.isArray(result)) {
        setTotal(result.length);
        setTotalPages(Math.max(1, Math.ceil(result.length / PAGE_SIZE)));
        const start = (page - 1) * PAGE_SIZE;
        setProviders(result.slice(start, start + PAGE_SIZE));
      } else {
        setProviders(result.items);
        setTotal(result.total);
        setTotalPages(Math.max(1, result.total_pages));
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not load providers.");
    } finally {
      setLoading(false);
    }
  }, [
    consultationType,
    hasCustomQuery,
    language,
    location,
    maxBudget,
    page,
    search,
    sortBy,
    sortOrder,
    specialty,
  ]);

  useEffect(() => {
    void loadProviders();
  }, [loadProviders]);

  useEffect(() => {
    api<DashboardSaved>("/api/v1/patients/me/dashboard")
      .then((result) => setSavedIds(result.saved_providers.map((provider) => provider.id)))
      .catch((cause: unknown) =>
        setError(cause instanceof Error ? cause.message : "Could not load your saved providers."),
      );
  }, []);

  useEffect(() => {
    api<{ name: string }[]>("/api/v1/specialties")
      .then((result) => setSpecialtyOptions(result.map((item) => item.name)))
      .catch((cause: unknown) =>
        setError(cause instanceof Error ? cause.message : "Could not load specialty filters."),
      );
  }, []);

  async function submitSearch(event: FormEvent) {
    event.preventDefault();
    setPage(1);
    await loadProviders();
  }

  function clearFilters() {
    setSearch("");
    setSpecialty("");
    setLocation("");
    setConsultationType("");
    setLanguage("");
    setMaxBudget("");
    setSortBy("name");
    setSortOrder("asc");
    setPage(1);
  }

  async function toggleSaved(provider: Provider) {
    setSavingId(provider.id);
    setError("");
    setNotice("");
    const currentlySaved = savedIds.includes(provider.id);
    try {
      await api(`/api/v1/providers/${encodeURIComponent(provider.id)}/save`, {
        method: currentlySaved ? "DELETE" : "POST",
      });
      setSavedIds((current) =>
        currentlySaved ? current.filter((id) => id !== provider.id) : [...current, provider.id],
      );
      const message = currentlySaved
        ? "Provider removed from saved list."
        : "Demo provider saved to your dashboard.";
      setNotice(message);
      showToast(message, "success");
    } catch (cause) {
      const msg = cause instanceof Error ? cause.message : "Could not update saved providers.";
      setError(msg);
      showToast(msg, "error");
    } finally {
      setSavingId("");
    }
  }

  return (
    <div className="page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">Provider discovery</div>
          <h1>Explore demo providers</h1>
        </div>
        <Link className="button" to="/recommendations">
          Personalized recommendations
        </Link>
      </div>

      <DemoNotice />

      <form className="filter-bar provider-filters-extended" onSubmit={submitSearch}>
        <label>
          Search
          <input
            value={search}
            onChange={(event) => {
              setPage(1);
              setSearch(event.target.value);
            }}
            placeholder="Name, specialty, or city"
          />
        </label>
        <label>
          Specialty
          <select
            value={specialty}
            onChange={(event) => {
              setPage(1);
              setSpecialty(event.target.value);
            }}
          >
            <option value="">All specialties</option>
            {specialtyOptions.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
        </label>
        <label>
          Location
          <input
            value={location}
            onChange={(event) => {
              setPage(1);
              setLocation(event.target.value);
            }}
            placeholder="City"
          />
        </label>
        <label>
          Consultation
          <select
            value={consultationType}
            onChange={(event) => {
              setPage(1);
              setConsultationType(event.target.value);
            }}
          >
            <option value="">Any type</option>
            <option value="in-person">In person</option>
            <option value="video">Video</option>
            <option value="hybrid">Hybrid</option>
          </select>
        </label>
        <label>
          Language
          <input
            value={language}
            onChange={(event) => {
              setPage(1);
              setLanguage(event.target.value);
            }}
            placeholder="e.g. English, Hindi"
          />
        </label>
        <label>
          Max fee (INR)
          <input
            type="number"
            min={0}
            value={maxBudget}
            onChange={(event) => {
              setPage(1);
              setMaxBudget(event.target.value);
            }}
            placeholder="e.g. 1000"
          />
        </label>
        <label>
          Sort by
          <select
            value={`${sortBy}:${sortOrder}`}
            onChange={(event) => {
              const [col, ord] = event.target.value.split(":");
              setPage(1);
              setSortBy(col);
              setSortOrder((ord as "asc" | "desc") || "asc");
            }}
          >
            <option value="name:asc">Name (A–Z)</option>
            <option value="consultation_fee_inr:asc">Fee (Low to High)</option>
            <option value="consultation_fee_inr:desc">Fee (High to Low)</option>
            <option value="experience_years:desc">Experience (Highest)</option>
            <option value="availability_score:desc">Demo signal (Highest)</option>
          </select>
        </label>
        <div className="filter-actions">
          <button className="button primary" type="submit">
            <Search size={16} /> Search
          </button>
          {hasCustomQuery && (
            <button type="button" className="button" onClick={clearFilters}>
              Clear
            </button>
          )}
        </div>
      </form>

      {error && <ErrorAlert message={error} onRetry={() => void loadProviders()} />}
      {notice && (
        <div className="success" role="status">
          {notice}
        </div>
      )}

      {loading && <SkeletonGrid count={4} />}

      {!loading && !error && providers.length === 0 && (
        <EmptyState
          icon={<Stethoscope size={28} />}
          title="No providers match these filters"
          description="Try broadening your city, budget, or language filters."
          action={
            hasCustomQuery ? (
              <button type="button" className="button" onClick={clearFilters}>
                Reset filters
              </button>
            ) : undefined
          }
        />
      )}

      {!loading && providers.length > 0 && (
        <>
          <div className="results-summary-bar">
            <span>
              Showing {providers.length} of {total} synthetic providers (page {page} of {totalPages})
            </span>
          </div>
          <div className="provider-grid">
            {providers.map((provider) => {
              const isSaved = savedIds.includes(provider.id);
              return (
                <article className="provider-card" key={provider.id}>
                  <div className="provider-avatar">
                    <Stethoscope size={22} />
                  </div>
                  <div className="provider-card-body">
                    <h3>
                      <Link to={`/providers/${encodeURIComponent(provider.id)}`}>
                        {provider.name}
                      </Link>
                    </h3>
                    <p className="provider-specialty">{provider.specialty}</p>
                    <div className="provider-meta-row">
                      <span>
                        <MapPin size={14} /> {provider.location}
                      </span>
                      <span>{provider.consultation_type}</span>
                      {provider.consultation_fee_inr !== null &&
                        provider.consultation_fee_inr !== undefined && (
                          <span>
                            <IndianRupee size={13} /> {provider.consultation_fee_inr}
                          </span>
                        )}
                      {provider.experience_years !== null &&
                        provider.experience_years !== undefined && (
                          <span>{provider.experience_years} yrs exp.</span>
                        )}
                    </div>
                    {provider.languages && provider.languages.length > 0 && (
                      <div className="provider-meta-row">
                        <span>
                          <Languages size={13} /> {provider.languages.join(", ")}
                        </span>
                      </div>
                    )}
                    <small className="provider-warning">{provider.verification_status}</small>
                  </div>
                  <div className="provider-card-actions">
                    <button
                      type="button"
                      className={`save-button ${isSaved ? "saved" : ""}`}
                      onClick={() => void toggleSaved(provider)}
                      disabled={savingId === provider.id}
                      aria-label={`${isSaved ? "Unsave" : "Save"} ${provider.name}`}
                    >
                      <Bookmark size={16} fill={isSaved ? "currentColor" : "none"} />
                      {savingId === provider.id ? "Saving…" : isSaved ? "Saved" : "Save"}
                    </button>
                    <Link
                      className="text-link small-link"
                      to={`/providers/${encodeURIComponent(provider.id)}`}
                    >
                      Details →
                    </Link>
                  </div>
                </article>
              );
            })}
          </div>

          {totalPages > 1 && (
            <nav className="pagination-bar" aria-label="Provider pages">
              <button
                type="button"
                className="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
              >
                <ArrowLeft size={15} /> Previous
              </button>
              <span>
                Page {page} of {totalPages}
              </span>
              <button
                type="button"
                className="button"
                disabled={page >= totalPages}
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              >
                Next <ArrowRight size={15} />
              </button>
            </nav>
          )}
        </>
      )}
    </div>
  );
}

export function ProviderDetailPage() {
  const { providerId = "" } = useParams();
  const { showToast } = useToast();
  const [provider, setProvider] = useState<Provider | null>(null);
  const [isSaved, setIsSaved] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    setError("");
    api<Provider>(`/api/v1/providers/${encodeURIComponent(providerId)}?record_view=true`)
      .then(setProvider)
      .catch((cause: unknown) =>
        setError(cause instanceof Error ? cause.message : "Provider details unavailable."),
      );

    api<Provider[]>("/api/v1/providers/saved")
      .then((saved) => setIsSaved(saved.some((p) => p.id === providerId)))
      .catch(() => undefined);
  }, [providerId]);

  async function toggleSave() {
    if (!provider) return;
    setSaving(true);
    try {
      await api(`/api/v1/providers/${encodeURIComponent(provider.id)}/save`, {
        method: isSaved ? "DELETE" : "POST",
      });
      setIsSaved(!isSaved);
      showToast(
        isSaved ? "Removed from saved providers." : "Saved to your provider list.",
        "success",
      );
    } catch (cause) {
      showToast(cause instanceof Error ? cause.message : "Could not update saved state.", "error");
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">Provider details</div>
          <h1>{provider?.name || "Demo provider"}</h1>
        </div>
        <div className="heading-actions">
          {provider && (
            <button
              type="button"
              className={`button ${isSaved ? "primary" : ""}`}
              disabled={saving}
              onClick={() => void toggleSave()}
            >
              <Bookmark size={16} fill={isSaved ? "currentColor" : "none"} />
              {saving ? "Updating…" : isSaved ? "Saved" : "Save provider"}
            </button>
          )}
          <Link className="button" to="/providers">
            Back to directory
          </Link>
        </div>
      </div>

      {error && <ErrorAlert message={error} />}
      {!provider && !error && (
        <div className="panel" role="status">
          Loading provider details…
        </div>
      )}

      {provider && (
        <section className="panel provider-detail">
          <div className="detail-badges">
            <span className="badge">SYNTHETIC DEMO · NOT VERIFIED</span>
            <span className="match-chip">{provider.specialty}</span>
          </div>

          {provider.description && <p className="detail-description">{provider.description}</p>}

          <div className="detail-grid">
            <div className="detail-item">
              <MapPin size={17} />
              <div>
                <small>Location</small>
                <strong>{provider.location}</strong>
              </div>
            </div>
            <div className="detail-item">
              <Stethoscope size={17} />
              <div>
                <small>Consultation mode</small>
                <strong>{provider.consultation_type}</strong>
              </div>
            </div>
            <div className="detail-item">
              <Languages size={17} />
              <div>
                <small>Languages</small>
                <strong>
                  {provider.languages && provider.languages.length
                    ? provider.languages.join(", ")
                    : "Not specified"}
                </strong>
              </div>
            </div>
            <div className="detail-item">
              <BriefcaseMedical size={17} />
              <div>
                <small>Experience</small>
                <strong>
                  {provider.experience_years !== null && provider.experience_years !== undefined
                    ? `${provider.experience_years} years (synthetic)`
                    : "Not recorded"}
                </strong>
              </div>
            </div>
            <div className="detail-item">
              <IndianRupee size={17} />
              <div>
                <small>Consultation fee</small>
                <strong>
                  {provider.consultation_fee_inr !== null &&
                  provider.consultation_fee_inr !== undefined
                    ? `INR ${provider.consultation_fee_inr} (synthetic)`
                    : "Not recorded"}
                </strong>
              </div>
            </div>
            <div className="detail-item">
              <CalendarClock size={17} />
              <div>
                <small>Availability pattern</small>
                <strong>{provider.availability_pattern || "Not recorded"}</strong>
              </div>
            </div>
          </div>

          <div className="source-box">
            <strong>Verification &amp; availability notice</strong>
            <span>Verification: {provider.verification_status}</span>
            <span>Qualifications: {provider.qualification_information}</span>
            <span>Availability: {provider.availability.description}</span>
          </div>

          <p className="disclaimer">
            This entry is synthetic demonstration data, is not a verified healthcare professional,
            and does not support real appointment booking.
          </p>
        </section>
      )}
    </div>
  );
}
