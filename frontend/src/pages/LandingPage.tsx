import { Link } from "react-router-dom";
import {
  Activity,
  ArrowRight,
  BookmarkCheck,
  CheckCircle2,
  Compass,
  Filter,
  HeartPulse,
  Languages,
  MapPin,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Stethoscope,
} from "lucide-react";
import { getToken } from "../api";

export default function LandingPage() {
  const authenticated = Boolean(getToken());

  return (
    <div className="landing">
      <header className="topbar">
        <Link className="brand" to="/">
          <span className="brand-mark">
            <HeartPulse size={20} />
          </span>
          <span>
            HealthWise <b>AI</b>
          </span>
        </Link>

        <nav className="landing-nav" aria-label="Primary navigation">
          <a href="#how-it-works">How it works</a>
          <a href="#features">Features</a>
          <a href="#explanations">Transparency</a>
        </nav>

        <div className="topbar-actions">
          {authenticated ? (
            <Link className="button primary" to="/dashboard">
              Open dashboard <ArrowRight size={16} />
            </Link>
          ) : (
            <>
              <Link className="button ghost" to="/login">
                Sign in
              </Link>
              <Link className="button primary" to="/register">
                Create account
              </Link>
            </>
          )}
        </div>
      </header>

      <main>
        <section className="hero">
          <div className="hero-copy">
            <div className="eyebrow">
              <ShieldCheck size={16} /> Transparent healthcare navigation
            </div>
            <h1>
              Discover the right care pathway, <span>with clarity.</span>
            </h1>
            <p>
              HealthWise AI connects your stated preferences—specialty, location, consultation mode,
              language, and budget—with explainable provider recommendations and deterministic safety
              guidance. Built for transparent navigation without claiming to diagnose.
            </p>
            <div className="hero-cta-row">
              <Link className="button primary" to={authenticated ? "/recommendations" : "/register"}>
                {authenticated ? "View recommendations" : "Start preference onboarding"}{" "}
                <ArrowRight size={16} />
              </Link>
              <Link className="button" to={authenticated ? "/providers" : "/login"}>
                {authenticated ? "Explore provider directory" : "Sign in to account"}
              </Link>
            </div>
            <div className="hero-meta-notes">
              <span>
                <CheckCircle2 size={15} /> Explainable preference matching
              </span>
              <span>
                <CheckCircle2 size={15} /> Explicit specialty selection
              </span>
              <span>
                <CheckCircle2 size={15} /> Synthetic demo catalog labeled
              </span>
            </div>
          </div>

          <aside className="hero-card" aria-label="Recommendation transparency preview">
            <div className="card-label-row">
              <span className="card-label">Navigation preview</span>
              <span className="badge">ADAPTIVE MATCHING</span>
            </div>
            <div className="pulse-row">
              <span>
                <Stethoscope size={18} />
              </span>
              <div>
                <small>Explicit specialty filter</small>
                <strong>Cardiology · Mumbai · Video</strong>
              </div>
            </div>
            <div className="pulse-row">
              <span>
                <Languages size={18} />
              </span>
              <div>
                <small>Matched attributes</small>
                <strong>English, Marathi · Within INR 1,000</strong>
              </div>
            </div>
            <div className="pulse-row">
              <span>
                <Activity size={18} />
              </span>
              <div>
                <small>Ranking strategy</small>
                <strong>Content-based &amp; RRF hybrid fallback</strong>
              </div>
            </div>
            <div className="safety-note">
              <ShieldCheck size={16} />
              <span>
                Scores reflect preference alignment only—never clinical suitability or verified quality.
              </span>
            </div>
          </aside>
        </section>

        <section className="trust-strip" aria-label="Platform principles">
          <div>
            <strong>Explainable Ranking</strong>
            <span>Every result states which preferences matched</span>
          </div>
          <div>
            <strong>Safety Guardrails</strong>
            <span>Deterministic urgent-care override before ranking</span>
          </div>
          <div>
            <strong>New-Provider Fair</strong>
            <span>Attribute matching never penalizes zero-history providers</span>
          </div>
        </section>

        <section id="how-it-works" className="landing-section">
          <div className="section-header">
            <div className="eyebrow">Workflow</div>
            <h2>How HealthWise AI works</h2>
            <p>
              A structured four-step workflow designed around patient control, safety boundaries,
              and transparent recommendation logic.
            </p>
          </div>
          <div className="steps-grid">
            <article className="feature-card">
              <span className="step-num">01</span>
              <h3>Create your account</h3>
              <p>
                Register securely with Argon2-hashed credentials and manage your private health profile
                and optional research consent.
              </p>
            </article>
            <article className="feature-card">
              <span className="step-num">02</span>
              <h3>Set discovery preferences</h3>
              <p>
                Choose your target specialties, cities, in-person or video format, languages, budget
                ceiling, and experience range.
              </p>
            </article>
            <article className="feature-card">
              <span className="step-num">03</span>
              <h3>Adaptive hybrid matching</h3>
              <p>
                Cold-start users receive content-based matches; established profiles blend content
                similarity with save-pattern signals via Reciprocal Rank Fusion.
              </p>
            </article>
            <article className="feature-card">
              <span className="step-num">04</span>
              <h3>Inspect &amp; save providers</h3>
              <p>
                Compare preference-match badges, read plain-language explanations, save providers to
                your shortlist, and review history anytime.
              </p>
            </article>
          </div>
        </section>

        <section id="features" className="landing-section section-muted">
          <div className="section-header">
            <div className="eyebrow">Capabilities</div>
            <h2>Built for trustworthy healthcare discovery</h2>
          </div>
          <div className="features-grid">
            <article className="feature-card">
              <div className="feature-icon">
                <Filter size={20} />
              </div>
              <h3>Multi-attribute provider search</h3>
              <p>
                Filter across specialty, city, consultation mode, language, fee budget, and years of
                experience with server-side sorting and pagination.
              </p>
            </article>
            <article className="feature-card">
              <div className="feature-icon">
                <Sparkles size={20} />
              </div>
              <h3>Adaptive strategy selection</h3>
              <p>
                Switches cleanly between cold-start content matching, limited-history weighting, and
                RRF hybrid ranking without discarding new providers.
              </p>
            </article>
            <article className="feature-card">
              <div className="feature-icon">
                <BookmarkCheck size={20} />
              </div>
              <h3>Neutral interaction tracking</h3>
              <p>
                Recently viewed providers stay accessible on your dashboard without ever treating views
                as negative feedback in ranking.
              </p>
            </article>
            <article className="feature-card">
              <div className="feature-icon">
                <Compass size={20} />
              </div>
              <h3>Safety-gated navigation</h3>
              <p>
                Symptom checks screen for urgent warning phrases first and never infer an unverified
                medical diagnosis or specialty.
              </p>
            </article>
          </div>
        </section>

        <section id="explanations" className="landing-section">
          <div className="explanation-showcase">
            <div>
              <div className="eyebrow">
                <SlidersHorizontal size={15} /> Recommendation transparency
              </div>
              <h2>Clear explanations on every match</h2>
              <p>
                Each recommendation explains the exact attribute matches—specialty, location,
                consultation type, language, and budget—alongside the active ranking strategy.
              </p>
              <ul className="check-list">
                <li>
                  <MapPin size={16} /> Location and consultation-mode alignment clearly labeled
                </li>
                <li>
                  <Languages size={16} /> Language overlap and budget compatibility shown explicitly
                </li>
                <li>
                  <ShieldCheck size={16} /> Synthetic demonstration records clearly separated from
                  verified clinical credentials
                </li>
              </ul>
            </div>
            <div className="panel preview-card">
              <div className="preview-card-top">
                <span className="rank">1</span>
                <div>
                  <strong>Riverheart Demo Clinic</strong>
                  <small>Cardiology · Mumbai · Video · SYNTHETIC DEMO</small>
                </div>
                <span className="badge">Preference alignment: 0.91</span>
              </div>
              <div className="chip-row">
                <span className="match-chip">Specialty: Cardiology</span>
                <span className="match-chip">Location: Mumbai</span>
                <span className="match-chip">Mode: Video</span>
                <span className="match-chip">Language: English</span>
              </div>
              <p className="muted">
                Ranked using cold-start content matching for your explicitly selected specialty and
                preferences. Not a clinical suitability score.
              </p>
            </div>
          </div>
        </section>
      </main>

      <footer className="landing-footer">
        <div className="landing-footer-inner">
          <div>
            <strong>HealthWise AI</strong>
            <p className="muted">
              Educational healthcare navigation platform. All seeded provider and interaction records
              are synthetic and unverified. Not a substitute for professional medical care.
            </p>
          </div>
          <div className="footer-links">
            <Link to="/login">Sign in</Link>
            <Link to="/register">Register</Link>
            <Link to="/knowledge">Knowledge center</Link>
          </div>
        </div>
      </footer>
    </div>
  );
}
