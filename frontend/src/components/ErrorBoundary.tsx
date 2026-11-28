import React from "react";
import { AlertTriangle, RefreshCw } from "lucide-react";

type State = { hasError: boolean; message: string };

export class ErrorBoundary extends React.Component<{ children: React.ReactNode }, State> {
  state: State = { hasError: false, message: "" };

  static getDerivedStateFromError(error: unknown): State {
    return {
      hasError: true,
      message: error instanceof Error ? error.message : "An unexpected interface error occurred.",
    };
  }

  handleReset = () => {
    this.setState({ hasError: false, message: "" });
  };

  render() {
    if (this.state.hasError) {
      return (
        <div className="page">
          <div className="panel empty-state" role="alert">
            <AlertTriangle size={32} />
            <strong>Something went wrong</strong>
            <p className="muted">{this.state.message}</p>
            <button type="button" className="button primary" onClick={this.handleReset}>
              <RefreshCw size={16} /> Try again
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
