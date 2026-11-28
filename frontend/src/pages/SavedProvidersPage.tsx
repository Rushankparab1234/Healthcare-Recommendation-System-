import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Bookmark, MapPin, Stethoscope, Trash2 } from "lucide-react";
import { providerApi } from "../api";
import { DemoNotice, EmptyState, ErrorAlert, SkeletonGrid } from "../components/UiPrimitives";
import { useToast } from "../context/ToastContext";
import type { Provider } from "../types";

export default function SavedProvidersPage() {
  const { showToast } = useToast();
  const [providers, setProviders] = useState<Provider[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [removingId, setRemovingId] = useState("");

  const loadSaved = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const items = await providerApi.listSaved();
      setProviders(items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load saved providers.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadSaved();
  }, [loadSaved]);

  async function removeSaved(provider: Provider) {
    setRemovingId(provider.id);
    try {
      await providerApi.unsave(provider.id);
      setProviders((prev) => prev.filter((item) => item.id !== provider.id));
      showToast(`Removed ${provider.name} from saved providers.`, "info");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Unable to remove provider.", "error");
    } finally {
      setRemovingId("");
    }
  }

  return (
    <div className="page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">Shortlist</div>
          <h1>Saved providers</h1>
        </div>
        <Link className="button" to="/providers">
          Explore directory
        </Link>
      </div>

      <DemoNotice compact />

      {error && <ErrorAlert message={error} onRetry={() => void loadSaved()} />}
      {loading && <SkeletonGrid count={2} />}

      {!loading && !error && providers.length === 0 && (
        <EmptyState
          icon={<Bookmark size={28} />}
          title="No saved providers yet"
          description="Save providers from Discovery or Recommendations to compare them here."
          action={
            <Link className="button primary" to="/providers">
              Find providers
            </Link>
          }
        />
      )}

      {!loading && providers.length > 0 && (
        <div className="provider-grid">
          {providers.map((provider) => (
            <article className="provider-card" key={provider.id}>
              <div className="provider-avatar">
                <Stethoscope size={22} />
              </div>
              <div className="provider-card-body">
                <h3>
                  <Link to={`/providers/${encodeURIComponent(provider.id)}`}>{provider.name}</Link>
                </h3>
                <p className="provider-specialty">{provider.specialty}</p>
                <div className="provider-meta-row">
                  <span>
                    <MapPin size={14} /> {provider.location}
                  </span>
                  <span>{provider.consultation_type}</span>
                </div>
                <small className="provider-warning">{provider.verification_status}</small>
              </div>
              <div className="provider-card-actions">
                <button
                  type="button"
                  className="save-button"
                  disabled={removingId === provider.id}
                  onClick={() => void removeSaved(provider)}
                  aria-label={`Remove ${provider.name}`}
                >
                  <Trash2 size={15} />
                  {removingId === provider.id ? "Removing…" : "Remove"}
                </button>
                <Link
                  className="text-link small-link"
                  to={`/providers/${encodeURIComponent(provider.id)}`}
                >
                  Open details →
                </Link>
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
