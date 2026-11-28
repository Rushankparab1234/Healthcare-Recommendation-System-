import { AlertCircle, Info, RefreshCw, ShieldAlert } from "lucide-react";

export function DemoNotice({ compact = false }: { compact?: boolean }) {
  return (
    <div className={`safety-banner ${compact ? "compact-banner" : ""}`}>
      <ShieldAlert size={18} />
      <div>
        <strong>Synthetic demonstration catalog</strong>
        <span>
          Displayed providers, fees, experience, and availability signals are synthetic and unverified.
          HealthWise AI does not diagnose, prescribe, or guarantee clinical suitability.
        </span>
      </div>
    </div>
  );
}

export function ErrorAlert({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div className="error error-banner" role="alert">
      <div className="error-banner-body">
        <AlertCircle size={18} />
        <span>{message}</span>
      </div>
      {onRetry && (
        <button type="button" className="button btn-sm" onClick={onRetry}>
          <RefreshCw size={14} /> Retry
        </button>
      )}
    </div>
  );
}

export function EmptyState({
  icon,
  title,
  description,
  action,
}: {
  icon?: React.ReactNode;
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="panel empty-state">
      {icon || <Info size={28} />}
      <strong>{title}</strong>
      <span>{description}</span>
      {action && <div className="empty-action">{action}</div>}
    </div>
  );
}

export function SkeletonGrid({ count = 4 }: { count?: number }) {
  return (
    <div className="provider-grid" aria-busy="true" aria-label="Loading providers">
      {Array.from({ length: count }).map((_, index) => (
        <div key={index} className="provider-card skeleton-card">
          <div className="skeleton-box skeleton-avatar" />
          <div className="skeleton-lines">
            <div className="skeleton-box skeleton-line-lg" />
            <div className="skeleton-box skeleton-line-md" />
            <div className="skeleton-box skeleton-line-sm" />
          </div>
        </div>
      ))}
    </div>
  );
}
