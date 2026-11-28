import { FormEvent, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { SlidersHorizontal, UserRound } from "lucide-react";
import { api } from "../api";
import { useAuth } from "../context/AuthContext";
import { useToast } from "../context/ToastContext";
import type { PatientProfile, UserPreferences } from "../types";

const emptyProfile: PatientProfile = {
  age: null,
  sex: null,
  location: null,
  medical_history: null,
  allergies: null,
  preferences: null,
  consent_research: false,
  consent_research_at: null,
};

const CONSULTATION_OPTIONS = ["in-person", "video", "hybrid"];

export default function ProfilePage() {
  const { user, logout, refreshUser } = useAuth();
  const { showToast } = useToast();

  const [fullName, setFullName] = useState(localStorage.getItem("healthwise_name") || "");
  const [profile, setProfile] = useState<PatientProfile>(emptyProfile);

  const [preferredSpecialties, setPreferredSpecialties] = useState("");
  const [preferredLocations, setPreferredLocations] = useState("");
  const [preferredConsults, setPreferredConsults] = useState<string[]>([]);
  const [preferredLanguages, setPreferredLanguages] = useState("");
  const [maxBudget, setMaxBudget] = useState("");
  const [minExperience, setMinExperience] = useState("");
  const [preferredAvailability, setPreferredAvailability] = useState("");

  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [savingPrefs, setSavingPrefs] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [prefNotice, setPrefNotice] = useState("");

  useEffect(() => {
    let active = true;
    api<PatientProfile | null>("/api/v1/patients/me")
      .then((saved) => {
        if (active) setProfile({ ...emptyProfile, ...saved });
      })
      .catch((cause: unknown) => {
        if (active) {
          setError(cause instanceof Error ? cause.message : "Unable to load your profile.");
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    api<UserPreferences>("/api/v1/users/me/preferences")
      .then((prefs) => {
        if (active && prefs && Array.isArray(prefs.preferred_specialties)) {
          setPreferredSpecialties(prefs.preferred_specialties.join(", "));
          setPreferredLocations(prefs.preferred_locations.join(", "));
          setPreferredConsults(prefs.preferred_consultation_types || []);
          setPreferredLanguages(prefs.preferred_languages.join(", "));
          setMaxBudget(
            prefs.max_budget_inr !== null && prefs.max_budget_inr !== undefined
              ? String(prefs.max_budget_inr)
              : "",
          );
          setMinExperience(
            prefs.min_experience_years !== null && prefs.min_experience_years !== undefined
              ? String(prefs.min_experience_years)
              : "",
          );
          setPreferredAvailability(prefs.preferred_availability || "");
        }
      })
      .catch(() => undefined);

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (user?.full_name) setFullName(user.full_name);
  }, [user]);

  function update<K extends keyof PatientProfile>(field: K, value: PatientProfile[K]) {
    setProfile((current) => ({ ...current, [field]: value }));
  }

  async function submitProfile(event: FormEvent) {
    event.preventDefault();
    setSaving(true);
    setError("");
    setNotice("");
    try {
      const saved = await api<{ profile: Partial<PatientProfile> }>("/api/v1/patients/me", {
        method: "PUT",
        body: JSON.stringify(profile),
      });
      setProfile((current) => ({ ...current, ...saved.profile }));
      if (fullName.trim().length >= 2 && user) {
        await api("/api/v1/users/me", {
          method: "PUT",
          body: JSON.stringify({ full_name: fullName.trim() }),
        }).catch(() => undefined);
        await refreshUser();
      }
      setNotice("Profile saved.");
      showToast("Personal profile saved.", "success");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Unable to save your profile.");
    } finally {
      setSaving(false);
    }
  }

  async function submitPreferences(event: FormEvent) {
    event.preventDefault();
    setSavingPrefs(true);
    setError("");
    setPrefNotice("");
    try {
      const splitList = (text: string) =>
        text
          .split(",")
          .map((item) => item.trim())
          .filter(Boolean);

      await api<UserPreferences>("/api/v1/users/me/preferences", {
        method: "PUT",
        body: JSON.stringify({
          preferred_specialties: splitList(preferredSpecialties),
          preferred_locations: splitList(preferredLocations),
          preferred_consultation_types: preferredConsults,
          preferred_languages: splitList(preferredLanguages),
          max_budget_inr: maxBudget.trim() ? Number(maxBudget) : null,
          min_experience_years: minExperience.trim() ? Number(minExperience) : null,
          preferred_availability: preferredAvailability.trim() || null,
        }),
      });
      setPrefNotice("Discovery preferences updated.");
      showToast("Discovery preferences updated.", "success");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Unable to update preferences.");
    } finally {
      setSavingPrefs(false);
    }
  }

  function toggleConsult(mode: string) {
    setPreferredConsults((prev) =>
      prev.includes(mode) ? prev.filter((item) => item !== mode) : [...prev, mode],
    );
  }

  return (
    <div className="page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">Account &amp; preferences</div>
          <h1>Profile &amp; discovery settings</h1>
        </div>
        <Link className="button" to="/onboarding">
          <SlidersHorizontal size={15} /> Launch onboarding wizard
        </Link>
      </div>

      <p className="page-intro">
        Profile data is private to your account. Optional fields are never used to diagnose or
        automatically infer a medical specialty.
      </p>

      {loading && (
        <div className="panel" role="status">
          Loading your profile…
        </div>
      )}

      {!loading && (
        <div className="profile-layout-grid">
          <form className="panel profile-form" onSubmit={submitProfile}>
            <h2>
              <UserRound size={18} /> Personal health profile
            </h2>
            {user && (
              <label>
                Full name
                <input
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  minLength={2}
                  maxLength={255}
                />
              </label>
            )}
            <div className="form-row">
              <label>
                Age
                <input
                  type="number"
                  min="0"
                  max="130"
                  value={profile.age ?? ""}
                  onChange={(event) =>
                    update("age", event.target.value ? Number(event.target.value) : null)
                  }
                />
              </label>
              <label>
                Sex (optional)
                <input
                  value={profile.sex ?? ""}
                  onChange={(event) => update("sex", event.target.value || null)}
                  maxLength={32}
                />
              </label>
            </div>
            <label>
              Location
              <input
                value={profile.location ?? ""}
                onChange={(event) => update("location", event.target.value || null)}
                maxLength={255}
              />
            </label>
            <label>
              Relevant medical history
              <textarea
                value={profile.medical_history ?? ""}
                onChange={(event) => update("medical_history", event.target.value || null)}
                maxLength={4000}
                rows={3}
              />
            </label>
            <label>
              Allergies
              <textarea
                value={profile.allergies ?? ""}
                onChange={(event) => update("allergies", event.target.value || null)}
                maxLength={2000}
                rows={2}
              />
            </label>
            <label>
              Healthcare preferences (notes)
              <textarea
                value={profile.preferences ?? ""}
                onChange={(event) => update("preferences", event.target.value || null)}
                maxLength={1000}
                rows={2}
              />
            </label>
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={profile.consent_research}
                onChange={(event) => update("consent_research", event.target.checked)}
              />{" "}
              Allow use of de-identified information for research (optional)
            </label>
            {profile.consent_research && profile.consent_research_at && (
              <p className="muted">
                Research consent recorded{" "}
                {new Date(profile.consent_research_at).toLocaleDateString()}.
              </p>
            )}
            {error && (
              <div className="error" role="alert">
                {error}
              </div>
            )}
            {notice && (
              <div className="success" role="status">
                {notice}
              </div>
            )}
            <button className="button primary" disabled={saving}>
              {saving ? "Saving…" : "Save profile"}
            </button>
          </form>

          <div className="profile-side-stack">
            <form className="panel profile-form" onSubmit={submitPreferences}>
              <h2>
                <SlidersHorizontal size={18} /> Recommendation preferences
              </h2>
              <label>
                Preferred specialties (comma-separated)
                <input
                  value={preferredSpecialties}
                  onChange={(e) => setPreferredSpecialties(e.target.value)}
                  placeholder="Cardiology, Pulmonology"
                />
              </label>
              <label>
                Preferred cities (comma-separated)
                <input
                  value={preferredLocations}
                  onChange={(e) => setPreferredLocations(e.target.value)}
                  placeholder="Mumbai, Pune"
                />
              </label>
              <div className="form-section">
                <span className="field-label-text">Consultation mode preferences</span>
                <div className="chip-selector">
                  {CONSULTATION_OPTIONS.map((mode) => (
                    <button
                      key={mode}
                      type="button"
                      className={`choice-chip ${preferredConsults.includes(mode) ? "selected" : ""}`}
                      onClick={() => toggleConsult(mode)}
                    >
                      {mode}
                    </button>
                  ))}
                </div>
              </div>
              <label>
                Preferred languages (comma-separated)
                <input
                  value={preferredLanguages}
                  onChange={(e) => setPreferredLanguages(e.target.value)}
                  placeholder="English, Hindi, Marathi"
                />
              </label>
              <div className="form-row">
                <label>
                  Max budget (INR)
                  <input
                    type="number"
                    min={0}
                    value={maxBudget}
                    onChange={(e) => setMaxBudget(e.target.value)}
                    placeholder="e.g. 1000"
                  />
                </label>
                <label>
                  Min experience (yrs)
                  <input
                    type="number"
                    min={0}
                    max={80}
                    value={minExperience}
                    onChange={(e) => setMinExperience(e.target.value)}
                    placeholder="e.g. 5"
                  />
                </label>
              </div>
              <label>
                Preferred availability window
                <input
                  value={preferredAvailability}
                  onChange={(e) => setPreferredAvailability(e.target.value)}
                  placeholder="Weekday mornings, Weekends"
                />
              </label>
              {prefNotice && (
                <div className="success" role="status">
                  {prefNotice}
                </div>
              )}
              <button type="submit" className="button primary" disabled={savingPrefs}>
                {savingPrefs ? "Updating preferences…" : "Save preferences"}
              </button>
            </form>

            {user && (
              <section className="panel account-card">
                <h2>Account</h2>
                <p className="muted">
                  Signed in as <strong>{user.email}</strong> ({user.role})
                </p>
                <button type="button" className="button" onClick={() => void logout()}>
                  Sign out of session
                </button>
              </section>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
