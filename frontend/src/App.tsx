import { Link, NavLink, Navigate, Route, Routes } from "react-router-dom";
import {
  Bookmark,
  BookOpen,
  Bot,
  HeartPulse,
  LayoutDashboard,
  LogOut,
  MapPin,
  SlidersHorizontal,
  Sparkles,
  Stethoscope,
  UserRound,
} from "lucide-react";
import { getToken } from "./api";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { useAuth } from "./context/AuthContext";
import AssessmentPage from "./pages/AssessmentPage";
import AssistantPage from "./pages/AssistantPage";
import AuthPage from "./pages/AuthPage";
import DashboardPage from "./pages/DashboardPage";
import KnowledgeCenter, { KnowledgeArticlePage } from "./pages/KnowledgeCenter";
import LandingPage from "./pages/LandingPage";
import OnboardingPage from "./pages/OnboardingPage";
import ProfilePage from "./pages/ProfilePage";
import ProviderDirectory, { ProviderDetailPage } from "./pages/ProviderDirectory";
import RecommendationsPage from "./pages/RecommendationsPage";
import SavedProvidersPage from "./pages/SavedProvidersPage";

function Logo() {
  return (
    <Link className="brand" to="/">
      <span className="brand-mark">
        <HeartPulse size={20} />
      </span>
      <span>
        HealthWise <b>AI</b>
      </span>
    </Link>
  );
}

function Shell({ children }: { children: React.ReactNode }) {
  const { logout, user } = useAuth();
  const authenticated = Boolean(getToken());

  return (
    <div className="app-shell">
      <aside className="sidebar" aria-label="Application navigation">
        <Logo />
        <nav>
          <NavLink to="/dashboard">
            <LayoutDashboard size={18} /> <span>Dashboard</span>
          </NavLink>
          <NavLink to="/recommendations">
            <Sparkles size={18} /> <span>Recommendations</span>
          </NavLink>
          <NavLink to="/providers">
            <MapPin size={18} /> <span>Find providers</span>
          </NavLink>
          <NavLink to="/saved">
            <Bookmark size={18} /> <span>Saved providers</span>
          </NavLink>
          <NavLink to="/onboarding">
            <SlidersHorizontal size={18} /> <span>Onboarding</span>
          </NavLink>
          <NavLink to="/assessment">
            <Stethoscope size={18} /> <span>Symptom check</span>
          </NavLink>
          <NavLink to="/assistant">
            <Bot size={18} /> <span>Health assistant</span>
          </NavLink>
          <NavLink to="/knowledge">
            <BookOpen size={18} /> <span>Knowledge center</span>
          </NavLink>
          <NavLink to="/profile">
            <UserRound size={18} /> <span>Profile</span>
          </NavLink>
        </nav>

        <div className="sidebar-footer">
          {user && (
            <div className="sidebar-user">
              <strong>{user.full_name}</strong>
              <small>{user.role}</small>
            </div>
          )}
          {authenticated ? (
            <button type="button" className="logout" onClick={() => void logout()}>
              <LogOut size={18} /> <span>Sign out</span>
            </button>
          ) : (
            <Link className="sidebar-login" to="/login">
              Sign in
            </Link>
          )}
        </div>
      </aside>

      <main>
        <ErrorBoundary>{children}</ErrorBoundary>
      </main>
    </div>
  );
}

function Protected({ children }: { children: React.ReactNode }) {
  return getToken() ? <>{children}</> : <Navigate to="/login" replace />;
}

export default function App() {
  return (
    <ErrorBoundary>
      <Routes>
        <Route path="/" element={<LandingPage />} />
        <Route path="/login" element={<AuthPage mode="login" />} />
        <Route path="/register" element={<AuthPage mode="register" />} />
        <Route
          path="/onboarding"
          element={
            <Protected>
              <Shell>
                <OnboardingPage />
              </Shell>
            </Protected>
          }
        />
        <Route
          path="/dashboard"
          element={
            <Protected>
              <Shell>
                <DashboardPage />
              </Shell>
            </Protected>
          }
        />
        <Route
          path="/recommendations"
          element={
            <Protected>
              <Shell>
                <RecommendationsPage />
              </Shell>
            </Protected>
          }
        />
        <Route
          path="/providers"
          element={
            <Protected>
              <Shell>
                <ProviderDirectory />
              </Shell>
            </Protected>
          }
        />
        <Route
          path="/providers/:providerId"
          element={
            <Protected>
              <Shell>
                <ProviderDetailPage />
              </Shell>
            </Protected>
          }
        />
        <Route
          path="/saved"
          element={
            <Protected>
              <Shell>
                <SavedProvidersPage />
              </Shell>
            </Protected>
          }
        />
        <Route
          path="/assessment"
          element={
            <Protected>
              <Shell>
                <AssessmentPage />
              </Shell>
            </Protected>
          }
        />
        <Route
          path="/assistant"
          element={
            <Protected>
              <Shell>
                <AssistantPage />
              </Shell>
            </Protected>
          }
        />
        <Route
          path="/knowledge"
          element={
            <Protected>
              <Shell>
                <KnowledgeCenter />
              </Shell>
            </Protected>
          }
        />
        <Route
          path="/knowledge/:articleId"
          element={
            <Protected>
              <Shell>
                <KnowledgeArticlePage />
              </Shell>
            </Protected>
          }
        />
        <Route
          path="/profile"
          element={
            <Protected>
              <Shell>
                <ProfilePage />
              </Shell>
            </Protected>
          }
        />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </ErrorBoundary>
  );
}
