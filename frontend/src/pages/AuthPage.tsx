import { useState } from "react";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { Eye, EyeOff, HeartPulse, ShieldCheck } from "lucide-react";
import { z } from "zod";
import { useAuth } from "../context/AuthContext";
import { useToast } from "../context/ToastContext";

const loginSchema = z.object({
  email: z.string().trim().email("Enter a valid email address."),
  password: z.string().min(1, "Password is required."),
});

const registerSchema = z.object({
  full_name: z.string().trim().min(2, "Full name must be at least 2 characters.").max(255),
  email: z.string().trim().email("Enter a valid email address."),
  password: z
    .string()
    .min(12, "Password must be at least 12 characters.")
    .max(128, "Password must be 128 characters or fewer."),
});

type AuthFormValues = {
  full_name?: string;
  email: string;
  password: string;
};

export default function AuthPage({ mode }: { mode: "login" | "register" }) {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const expired = searchParams.get("expired") === "1";
  const { login, register: registerAccount } = useAuth();
  const { showToast } = useToast();

  const [showPassword, setShowPassword] = useState(false);
  const [serverError, setServerError] = useState("");

  const {
    register,
    handleSubmit,
    formState: { errors, isSubmitting },
  } = useForm<AuthFormValues>({
    resolver: zodResolver(mode === "login" ? loginSchema : registerSchema),
    defaultValues: { full_name: "", email: "", password: "" },
  });

  async function onSubmit(values: AuthFormValues) {
    setServerError("");
    try {
      if (mode === "login") {
        await login(values.email, values.password);
        showToast("Signed in successfully.", "success");
        navigate("/dashboard", { replace: true });
      } else {
        await registerAccount(values.full_name || "", values.email, values.password);
        showToast("Account created! Complete your discovery preferences.", "success");
        navigate("/onboarding", { replace: true });
      }
    } catch (err) {
      setServerError(err instanceof Error ? err.message : "Authentication failed.");
    }
  }

  return (
    <div className="auth-layout">
      <div className="auth-logo">
        <Link className="brand" to="/">
          <span className="brand-mark">
            <HeartPulse size={20} />
          </span>
          <span>
            HealthWise <b>AI</b>
          </span>
        </Link>
      </div>

      <form className="auth-card" onSubmit={handleSubmit(onSubmit)} noValidate>
        <div className="eyebrow">
          <ShieldCheck size={15} /> Secure account
        </div>
        <h1>{mode === "login" ? "Welcome back" : "Create your account"}</h1>
        <p className="auth-subtitle">
          {mode === "login"
            ? "Sign in to access your saved providers, preferences, and recommendations."
            : "Set up your account to personalize healthcare provider discovery."}
        </p>

        {expired && mode === "login" && (
          <div className="info-banner" role="status">
            Your session expired. Please sign in again to continue.
          </div>
        )}

        {mode === "register" && (
          <label>
            Full name
            <input
              type="text"
              autoComplete="name"
              placeholder="Aarav Sharma"
              aria-invalid={Boolean(errors.full_name)}
              {...register("full_name")}
            />
            {errors.full_name && <span className="field-error">{errors.full_name.message}</span>}
          </label>
        )}

        <label>
          Email address
          <input
            type="email"
            autoComplete="email"
            placeholder="you@example.com"
            aria-invalid={Boolean(errors.email)}
            {...register("email")}
          />
          {errors.email && <span className="field-error">{errors.email.message}</span>}
        </label>

        <label>
          Password
          <div className="password-input-wrap">
            <input
              type={showPassword ? "text" : "password"}
              autoComplete={mode === "login" ? "current-password" : "new-password"}
              placeholder={mode === "register" ? "At least 12 characters" : "Enter your password"}
              aria-invalid={Boolean(errors.password)}
              {...register("password")}
            />
            <button
              type="button"
              className="password-toggle"
              onClick={() => setShowPassword((prev) => !prev)}
              aria-label={showPassword ? "Hide password" : "Show password"}
            >
              {showPassword ? <EyeOff size={17} /> : <Eye size={17} />}
            </button>
          </div>
          {errors.password && <span className="field-error">{errors.password.message}</span>}
        </label>

        {serverError && (
          <div className="error" role="alert">
            {serverError}
          </div>
        )}

        <button className="button primary" type="submit" disabled={isSubmitting}>
          {isSubmitting
            ? mode === "login"
              ? "Signing in…"
              : "Creating account…"
            : mode === "login"
              ? "Sign in"
              : "Create account"}
        </button>

        <p className="auth-switch">
          {mode === "login" ? "New to HealthWise?" : "Already have an account?"}{" "}
          <Link to={mode === "login" ? "/register" : "/login"}>
            {mode === "login" ? "Create account" : "Sign in"}
          </Link>
        </p>
      </form>
    </div>
  );
}
