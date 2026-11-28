import type {
  AuthTokenResponse,
  AssistantConversation,
  AssistantResponse,
  DashboardData,
  InteractionRecord,
  PaginatedResponse,
  PatientProfile,
  Provider,
  RecommendationHistoryRecord,
  RecommendationResponse,
  UserPreferences,
  UserSummary,
} from "./types";

const API_URL = (
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

console.info("[HealthWise] API Base URL:", API_URL);

const TOKEN_KEY = "healthwise_token";
const NAME_KEY = "healthwise_name";
const ROLE_KEY = "healthwise_role";

type UnauthorizedHandler = () => void;
let unauthorizedHandler: UnauthorizedHandler | null = null;

export function setUnauthorizedHandler(handler: UnauthorizedHandler | null): void {
  unauthorizedHandler = handler;
}

export function getToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setSessionStorage(token: string, fullName: string, role: string): void {
  localStorage.setItem(TOKEN_KEY, token);
  localStorage.setItem(NAME_KEY, fullName);
  localStorage.setItem(ROLE_KEY, role);
}

export function clearSessionStorage(): void {
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(NAME_KEY);
  localStorage.removeItem(ROLE_KEY);
}

export class ApiError extends Error {
  status: number;
  code?: string;

  constructor(message: string, status: number, code?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

export async function api<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers);
  if (options.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const token = getToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);

  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, { ...options, headers });
  } catch (error) {
    if (error instanceof TypeError) {
      throw new ApiError(
        `No HTTP response was received from the HealthWise API at ${API_URL}. Check that the backend is running and reachable. If it is reachable outside the browser, check the browser console and confirm CORS_ORIGINS includes this page's exact origin (${window.location.origin}). Browsers do not expose whether a failed fetch was caused by connectivity or CORS.`,
        0,
        "network_error",
      );
    }
    throw error;
  }

  if (response.status === 204) return undefined as T;

  const contentType = response.headers.get("content-type") || "";
  const body = contentType.includes("application/json")
    ? await response.json()
    : await response.text();

  if (!response.ok) {
    const detail =
      typeof body === "object" && body !== null && "detail" in body
        ? (body as { detail: unknown }).detail
        : body;
    const errorCode =
      typeof body === "object" &&
      body !== null &&
      "error" in body &&
      typeof (body as { error?: { code?: unknown } }).error?.code === "string"
        ? (body as { error: { code: string } }).error.code
        : undefined;

    const message = Array.isArray(detail)
      ? detail
          .map((item) =>
            typeof item === "object" && item !== null && "msg" in item
              ? String((item as { msg: unknown }).msg)
              : JSON.stringify(item),
          )
          .join("; ")
      : typeof detail === "string" && detail.trim()
        ? detail
        : "The request could not be completed.";

    if (response.status === 401 && token && !path.startsWith("/api/v1/auth/login")) {
      clearSessionStorage();
      unauthorizedHandler?.();
    }

    throw new ApiError(message, response.status, errorCode);
  }

  return body as T;
}

export const authApi = {
  login: (payload: { email: string; password: string }) =>
    api<AuthTokenResponse>("/api/v1/auth/login", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  register: (payload: { email: string; full_name: string; password: string }) =>
    api<AuthTokenResponse>("/api/v1/auth/register", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  logout: () =>
    api<{ status: string }>("/api/v1/auth/logout", {
      method: "POST",
    }),
};

export const userApi = {
  me: () => api<UserSummary>("/api/v1/users/me"),
  updateMe: (payload: Partial<PatientProfile> & { full_name?: string }) =>
    api<UserSummary>("/api/v1/users/me", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  getPreferences: () => api<UserPreferences>("/api/v1/users/me/preferences"),
  updatePreferences: (payload: Partial<UserPreferences>) =>
    api<UserPreferences>("/api/v1/users/me/preferences", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  getPatientProfile: () => api<PatientProfile | null>("/api/v1/patients/me"),
  updatePatientProfile: (payload: Partial<PatientProfile>) =>
    api<{ status: string; profile: Partial<PatientProfile> }>("/api/v1/patients/me", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  getDashboard: () => api<DashboardData>("/api/v1/patients/me/dashboard"),
};

export const providerApi = {
  listPaginated: (params: URLSearchParams) => {
    params.set("envelope", "true");
    return api<PaginatedResponse<Provider>>(`/api/v1/providers?${params.toString()}`);
  },
  listSaved: () => api<Provider[]>("/api/v1/providers/saved"),
  getDetail: (providerId: string, recordView = true) =>
    api<Provider>(
      `/api/v1/providers/${encodeURIComponent(providerId)}${recordView ? "?record_view=true" : ""}`,
    ),
  specialties: () => api<{ name: string; source: string }[]>("/api/v1/specialties"),
  save: (providerId: string) =>
    api<{ status: string; provider_id: string }>(
      `/api/v1/providers/${encodeURIComponent(providerId)}/save`,
      { method: "POST" },
    ),
  unsave: (providerId: string) =>
    api<void>(`/api/v1/providers/${encodeURIComponent(providerId)}/save`, {
      method: "DELETE",
    }),
};

export const interactionApi = {
  record: (payload: {
    provider_id: string;
    interaction_type: "view" | "save" | "unsave" | "click";
    context?: Record<string, unknown>;
  }) =>
    api<InteractionRecord>("/api/v1/interactions", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  list: (params?: { interaction_type?: string; page?: number; page_size?: number }) => {
    const query = new URLSearchParams();
    if (params?.interaction_type) query.set("interaction_type", params.interaction_type);
    if (params?.page) query.set("page", String(params.page));
    if (params?.page_size) query.set("page_size", String(params.page_size));
    const suffix = query.toString() ? `?${query.toString()}` : "";
    return api<PaginatedResponse<InteractionRecord>>(`/api/v1/interactions${suffix}`);
  },
};

export const recommendationApi = {
  recommend: (payload: {
    requested_specialty?: string | null;
    location?: string | null;
    consultation_type?: "in-person" | "video" | "hybrid" | null;
    languages?: string[] | null;
    max_budget_inr?: number | null;
    min_experience_years?: number | null;
    availability_pattern?: string | null;
    top_k?: number;
    exclude_saved?: boolean;
    assessment_id?: string | null;
  }) =>
    api<RecommendationResponse>("/api/v1/recommendations", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  history: (params?: { specialty?: string; page?: number; page_size?: number }) => {
    const query = new URLSearchParams();
    if (params?.specialty) query.set("specialty", params.specialty);
    if (params?.page) query.set("page", String(params.page));
    if (params?.page_size) query.set("page_size", String(params.page_size));
    const suffix = query.toString() ? `?${query.toString()}` : "";
    return api<PaginatedResponse<RecommendationHistoryRecord>>(
      `/api/v1/recommendations/history${suffix}`,
    );
  },
  feedback: (payload: { recommendation_id: string; useful: boolean; comment?: string }) =>
    api<{ status: string }>("/api/v1/feedback", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};

export const assistantApi = {
  ask: (question: string, contextConversationId?: string) =>
    api<AssistantResponse>("/api/v1/assistant", {
      method: "POST",
      body: JSON.stringify({ question, context_conversation_id: contextConversationId }),
    }),
  history: (params?: { page?: number; page_size?: number }) => {
    const query = new URLSearchParams();
    if (params?.page) query.set("page", String(params.page));
    if (params?.page_size) query.set("page_size", String(params.page_size));
    const suffix = query.toString() ? `?${query.toString()}` : "";
    return api<PaginatedResponse<AssistantConversation>>(`/api/v1/assistant/history${suffix}`);
  },
  getConversation: (id: string) =>
    api<AssistantConversation>(`/api/v1/assistant/history/${encodeURIComponent(id)}`),
  deleteConversation: (id: string) =>
    api<void>(`/api/v1/assistant/history/${encodeURIComponent(id)}`, { method: "DELETE" }),
  feedback: (payload: { conversation_id: string; helpful: boolean; comment?: string }) =>
    api<{ status: string }>("/api/v1/assistant/feedback", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};
