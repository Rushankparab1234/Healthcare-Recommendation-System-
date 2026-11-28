import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { ArrowLeft, ArrowRight, CheckCircle2, SlidersHorizontal } from "lucide-react";
import { providerApi, userApi } from "../api";
import { ErrorAlert } from "../components/UiPrimitives";
import { useToast } from "../context/ToastContext";

const FALLBACK_SPECIALTIES = [
  "Cardiology",
  "Dermatology",
  "Gastroenterology",
  "General Medicine",
  "Neurology",
  "Orthopedics",
  "Pulmonology",
];

const CITIES = ["Mumbai", "Pune", "Bengaluru", "Delhi", "Hyderabad", "Nashik", "Nagpur"];
const CONSULTATION_OPTIONS = [
  { value: "in-person", label: "In-person clinic visits" },
  { value: "video", label: "Video / online consultations" },
  { value: "hybrid", label: "Hybrid (both in-person & video)" },
];
const LANGUAGE_OPTIONS = ["English", "Hindi", "Marathi", "Gujarati", "Kannada", "Tamil", "Telugu"];
const AVAILABILITY_OPTIONS = [
  "Weekday mornings",
  "Weekday afternoons",
  "Weekday evenings",
  "Weekend mornings",
  "Weekend afternoons",
  "Flexible",
];

export default function OnboardingPage() {
  const navigate = useNavigate();
  const { showToast } = useToast();

  const [step, setStep] = useState(1);
  const [specialtyOptions, setSpecialtyOptions] = useState<string[]>(FALLBACK_SPECIALTIES);
  const [selectedSpecialties, setSelectedSpecialties] = useState<string[]>([]);
  const [selectedLocations, setSelectedLocations] = useState<string[]>([]);
  const [customLocation, setCustomLocation] = useState("");
  const [consultationTypes, setConsultationTypes] = useState<string[]>([]);
  const [languages, setLanguages] = useState<string[]>(["English"]);
  const [preferredAvailability, setPreferredAvailability] = useState("");
  const [maxBudget, setMaxBudget] = useState("");
  const [minExperience, setMinExperience] = useState("");
  const [validationError, setValidationError] = useState("");
  const [serverError, setServerError] = useState("");
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    providerApi
      .specialties()
      .then((items) => {
        if (items.length) setSpecialtyOptions(items.map((item) => item.name));
      })
      .catch(() => undefined);

    userApi
      .getPreferences()
      .then((prefs) => {
        if (prefs.preferred_specialties.length) setSelectedSpecialties(prefs.preferred_specialties);
        if (prefs.preferred_locations.length) setSelectedLocations(prefs.preferred_locations);
        if (prefs.preferred_consultation_types.length) {
          setConsultationTypes(prefs.preferred_consultation_types);
        }
        if (prefs.preferred_languages.length) setLanguages(prefs.preferred_languages);
        if (prefs.preferred_availability) setPreferredAvailability(prefs.preferred_availability);
        if (prefs.max_budget_inr !== null && prefs.max_budget_inr !== undefined) {
          setMaxBudget(String(prefs.max_budget_inr));
        }
        if (prefs.min_experience_years !== null && prefs.min_experience_years !== undefined) {
          setMinExperience(String(prefs.min_experience_years));
        }
      })
      .catch(() => undefined);
  }, []);

  function toggleValue(list: string[], value: string, setter: (next: string[]) => void) {
    setValidationError("");
    if (list.includes(value)) {
      setter(list.filter((item) => item !== value));
    } else {
      setter([...list, value]);
    }
  }

  function addCustomLocation() {
    const trimmed = customLocation.trim();
    if (!trimmed) return;
    if (!selectedLocations.some((loc) => loc.toLowerCase() === trimmed.toLowerCase())) {
      setSelectedLocations([...selectedLocations, trimmed]);
    }
    setCustomLocation("");
  }

  function validateStep(currentStep: number): boolean {
    setValidationError("");
    if (currentStep === 1 && selectedSpecialties.length === 0) {
      setValidationError("Select at least one specialty to personalize your recommendations.");
      return false;
    }
    if (currentStep === 2 && selectedLocations.length === 0 && consultationTypes.length === 0) {
      setValidationError("Select at least one preferred location or consultation type.");
      return false;
    }
    if (currentStep === 3 && languages.length === 0) {
      setValidationError("Select at least one preferred language.");
      return false;
    }
    if (currentStep === 4) {
      if (maxBudget.trim() && (Number.isNaN(Number(maxBudget)) || Number(maxBudget) < 0)) {
        setValidationError("Maximum budget must be a non-negative number.");
        return false;
      }
      if (
        minExperience.trim() &&
        (Number.isNaN(Number(minExperience)) || Number(minExperience) < 0 || Number(minExperience) > 80)
      ) {
        setValidationError("Minimum experience must be between 0 and 80 years.");
        return false;
      }
    }
    return true;
  }

  function handleNext() {
    if (validateStep(step)) {
      setStep((prev) => Math.min(4, prev + 1));
    }
  }

  async function handleFinish(destination: "/recommendations" | "/dashboard") {
    if (!validateStep(4)) return;
    setSaving(true);
    setServerError("");
    try {
      await userApi.updatePreferences({
        preferred_specialties: selectedSpecialties,
        preferred_locations: selectedLocations,
        preferred_consultation_types: consultationTypes,
        preferred_languages: languages,
        preferred_availability: preferredAvailability || null,
        max_budget_inr: maxBudget.trim() ? Number(maxBudget) : null,
        min_experience_years: minExperience.trim() ? Number(minExperience) : null,
      });
      showToast("Discovery preferences saved!", "success");
      navigate(destination, { replace: true });
    } catch (err) {
      setServerError(err instanceof Error ? err.message : "Could not save your preferences.");
    } finally {
      setSaving(false);
    }
  }

  const progressPercent = Math.round((step / 4) * 100);

  return (
    <div className="page onboarding-page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">
            <SlidersHorizontal size={15} /> Step {step} of 4 · Preference onboarding
          </div>
          <h1>Tailor your provider discovery</h1>
        </div>
        <button type="button" className="button ghost" onClick={() => navigate("/dashboard")}>
          Skip for now
        </button>
      </div>

      <div className="panel onboarding-card">
        <div className="onboarding-progress">
          <div className="progress-labels">
            <span className={step >= 1 ? "active" : ""}>1. Specialties</span>
            <span className={step >= 2 ? "active" : ""}>2. Location &amp; Mode</span>
            <span className={step >= 3 ? "active" : ""}>3. Languages &amp; Schedule</span>
            <span className={step >= 4 ? "active" : ""}>4. Budget &amp; Review</span>
          </div>
          <progress value={progressPercent} max={100} aria-label="Onboarding progress" />
        </div>

        {serverError && <ErrorAlert message={serverError} />}
        {validationError && (
          <div className="error" role="alert">
            {validationError}
          </div>
        )}

        {step === 1 && (
          <div className="onboarding-step">
            <h2>Which specialties are you looking to explore?</h2>
            <p className="muted">
              Select specialties already suggested by a clinician or areas you want to browse.
              HealthWise AI never infers a diagnosis or specialty automatically.
            </p>
            <div className="chip-selector">
              {specialtyOptions.map((item) => {
                const selected = selectedSpecialties.includes(item);
                return (
                  <button
                    key={item}
                    type="button"
                    className={`choice-chip ${selected ? "selected" : ""}`}
                    aria-pressed={selected}
                    onClick={() => toggleValue(selectedSpecialties, item, setSelectedSpecialties)}
                  >
                    {selected && <CheckCircle2 size={15} />}
                    {item}
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {step === 2 && (
          <div className="onboarding-step">
            <h2>Preferred cities &amp; consultation format</h2>
            <p className="muted">Choose your preferred cities and how you prefer to meet providers.</p>
            <div className="form-section">
              <h3>Cities</h3>
              <div className="chip-selector">
                {CITIES.map((city) => {
                  const selected = selectedLocations.includes(city);
                  return (
                    <button
                      key={city}
                      type="button"
                      className={`choice-chip ${selected ? "selected" : ""}`}
                      aria-pressed={selected}
                      onClick={() => toggleValue(selectedLocations, city, setSelectedLocations)}
                    >
                      {selected && <CheckCircle2 size={15} />}
                      {city}
                    </button>
                  );
                })}
              </div>
              <div className="inline-add-row">
                <input
                  value={customLocation}
                  onChange={(e) => setCustomLocation(e.target.value)}
                  placeholder="Add another city…"
                  aria-label="Add custom city"
                />
                <button type="button" className="button" onClick={addCustomLocation}>
                  Add city
                </button>
              </div>
            </div>

            <div className="form-section">
              <h3>Consultation mode</h3>
              <div className="chip-selector">
                {CONSULTATION_OPTIONS.map((opt) => {
                  const selected = consultationTypes.includes(opt.value);
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      className={`choice-chip ${selected ? "selected" : ""}`}
                      aria-pressed={selected}
                      onClick={() => toggleValue(consultationTypes, opt.value, setConsultationTypes)}
                    >
                      {selected && <CheckCircle2 size={15} />}
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        )}

        {step === 3 && (
          <div className="onboarding-step">
            <h2>Languages &amp; availability preferences</h2>
            <p className="muted">
              Select the languages you feel comfortable communicating in and any schedule preference.
            </p>
            <div className="form-section">
              <h3>Preferred languages</h3>
              <div className="chip-selector">
                {LANGUAGE_OPTIONS.map((lang) => {
                  const selected = languages.includes(lang);
                  return (
                    <button
                      key={lang}
                      type="button"
                      className={`choice-chip ${selected ? "selected" : ""}`}
                      aria-pressed={selected}
                      onClick={() => toggleValue(languages, lang, setLanguages)}
                    >
                      {selected && <CheckCircle2 size={15} />}
                      {lang}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="form-section">
              <label>
                Preferred availability window (optional)
                <select
                  value={preferredAvailability}
                  onChange={(e) => setPreferredAvailability(e.target.value)}
                >
                  <option value="">No preference</option>
                  {AVAILABILITY_OPTIONS.map((opt) => (
                    <option key={opt} value={opt}>
                      {opt}
                    </option>
                  ))}
                </select>
              </label>
            </div>
          </div>
        )}

        {step === 4 && (
          <div className="onboarding-step">
            <h2>Budget, experience &amp; review</h2>
            <p className="muted">
              Optional hard eligibility filters for consultation fees and years of experience.
            </p>
            <div className="form-row">
              <label>
                Maximum consultation fee (INR, optional)
                <input
                  type="number"
                  min={0}
                  max={100000}
                  placeholder="e.g. 1000"
                  value={maxBudget}
                  onChange={(e) => setMaxBudget(e.target.value)}
                />
              </label>
              <label>
                Minimum years of experience (optional)
                <input
                  type="number"
                  min={0}
                  max={80}
                  placeholder="e.g. 5"
                  value={minExperience}
                  onChange={(e) => setMinExperience(e.target.value)}
                />
              </label>
            </div>

            <div className="summary-box">
              <h3>Preference summary</h3>
              <ul>
                <li>
                  <strong>Specialties:</strong> {selectedSpecialties.join(", ") || "None selected"}
                </li>
                <li>
                  <strong>Locations:</strong> {selectedLocations.join(", ") || "Any"}
                </li>
                <li>
                  <strong>Consultation modes:</strong> {consultationTypes.join(", ") || "Any"}
                </li>
                <li>
                  <strong>Languages:</strong> {languages.join(", ") || "Any"}
                </li>
                <li>
                  <strong>Availability:</strong> {preferredAvailability || "Flexible"}
                </li>
                <li>
                  <strong>Budget / Experience:</strong>{" "}
                  {maxBudget ? `Up to INR ${maxBudget}` : "No budget cap"} ·{" "}
                  {minExperience ? `${minExperience}+ yrs` : "Any experience"}
                </li>
              </ul>
            </div>
          </div>
        )}

        <div className="onboarding-actions">
          <button
            type="button"
            className="button"
            disabled={step === 1 || saving}
            onClick={() => {
              setValidationError("");
              setStep((prev) => Math.max(1, prev - 1));
            }}
          >
            <ArrowLeft size={16} /> Back
          </button>

          {step < 4 ? (
            <button type="button" className="button primary" onClick={handleNext}>
              Continue <ArrowRight size={16} />
            </button>
          ) : (
            <div className="onboarding-finish-actions">
              <button
                type="button"
                className="button"
                disabled={saving}
                onClick={() => void handleFinish("/dashboard")}
              >
                Save &amp; go to dashboard
              </button>
              <button
                type="button"
                className="button primary"
                disabled={saving}
                onClick={() => void handleFinish("/recommendations")}
              >
                {saving ? "Saving…" : "Save & view recommendations"} <ArrowRight size={16} />
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
