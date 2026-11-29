export type ProviderAvailability = {
  demo_signal: number;
  is_bookable: boolean;
  description: string;
};

export type Provider = {
  id: string;
  name: string;
  specialty: string;
  location: string;
  consultation_type: string;
  languages?: string[];
  experience_years?: number | null;
  consultation_fee_inr?: number | null;
  availability_pattern?: string | null;
  description?: string | null;
  is_active?: boolean;
  is_demo: boolean;
  verification_status: string;
  qualification_information: string;
  availability: ProviderAvailability;
  saved_at?: string;
};

export type PaginatedResponse<T> = {
  items: T[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
};

export type ScoreBreakdown = {
  content_score: number;
  collaborative_score: number;
  final_score: number;
  cf_available: boolean;
  cf_fallback_applied: boolean;
  is_new_provider: boolean;
};

export type StrategyMetadata = {
  strategy_used: string;
  configured_mode?: string;
  user_history_tier?: "new_user" | "limited_history" | "established_user";
  user_save_count?: number;
  cf_signals_used: boolean;
  cf_covered_candidates?: number;
  eligible_candidates?: number;
  new_providers_in_candidates?: number;
  weights?: {
    content: number;
    collaborative: number;
  };
  rrf_k?: number | null;
  diversity_applied?: boolean;
  intra_list_diversity?: number | null;
  fallback_reason?: string | null;
};

export type RecommendationItem = {
  rank: number;
  provider_id: string;
  provider_name: string;
  specialty: string;
  location: string;
  consultation_type: string;
  languages?: string[];
  experience_years?: number | null;
  consultation_fee_inr?: number | null;
  availability_pattern?: string | null;
  is_demo: boolean;
  ranking_score: number;
  score_breakdown?: ScoreBreakdown;
  matched_attributes: string[];
  explanation: string;
  data_completeness: string;
  verification_status: string;
  qualification_information: string;
  availability: ProviderAvailability;
};

export type SafetyResult = {
  status: string;
  emergency: boolean;
  warning_signs?: string[];
  follow_up_questions?: string[];
  guidance: string;
  normal_ranking_allowed: boolean;
};

export type RecommendationResponse = {
  recommendation_id: string | null;
  specialties: string[];
  items: RecommendationItem[];
  safety: SafetyResult;
  strategy_metadata?: StrategyMetadata;
  emergency_override: boolean;
  needs_more_information: boolean;
  follow_up?: string | null;
  limitations?: string;
};

export type RecommendationHistoryRecord = {
  id: string;
  assessment_id: string | null;
  requested_specialty: string | null;
  strategy_used: string | null;
  is_emergency: boolean;
  specialties: string[];
  items: RecommendationItem[];
  strategy_metadata?: StrategyMetadata | null;
  safety?: SafetyResult | null;
  created_at: string;
};

export type DashboardRecommendationItem = {
  provider_id: string | null;
  provider_name: string;
  specialty: string;
  rank: number;
  explanation: string;
};

export type DashboardRecommendation = {
  id: string;
  created_at: string;
  items: DashboardRecommendationItem[];
};

export type PatientProfile = {
  age: number | null;
  sex: string | null;
  location: string | null;
  medical_history: string | null;
  allergies: string | null;
  preferences: string | null;
  consent_research: boolean;
  consent_research_at: string | null;
};

export type UserSummary = {
  id: string;
  email: string;
  full_name: string;
  role: string;
  is_active: boolean;
  created_at: string;
  profile: PatientProfile | null;
};

export type UserPreferences = {
  preferred_specialties: string[];
  preferred_locations: string[];
  preferred_consultation_types: string[];
  preferred_languages: string[];
  max_budget_inr: number | null;
  min_experience_years: number | null;
  preferred_availability: string | null;
  updated_at?: string | null;
};

export type InteractionRecord = {
  id: string;
  user_id: string;
  provider_id: string;
  provider_name: string | null;
  provider_specialty: string | null;
  interaction_type: "view" | "save" | "unsave" | "click";
  context?: Record<string, unknown> | null;
  created_at: string;
};

export type AuthTokenResponse = {
  access_token: string;
  token_type: string;
  role: string;
  full_name: string;
};

export type AssistantCitation = {
  id: string;
  title: string;
  source: string;
  publisher?: string;
  url: string;
  category?: string;
  publication_date?: string | null;
  updated_date?: string | null;
  retrieved_at?: string;
  relevance?: number;
  version?: number;
  description?: string;
  provider?: string;
  from_cache?: boolean;
  passage_ids?: string[];
  passages?: { id: string; excerpt: string }[];
};

export type AssistantEvidenceStatement = {
  id: string;
  text: string;
  citation_ids: string[];
  source_passage_ids: string[];
  support_status: "source_linked_extractive" | "assistant_prompt" | "rejected";
  validation_note: string;
};

export type AssistantAnswerSection = {
  key: string;
  title: string;
  statements: AssistantEvidenceStatement[];
  evidence_status: "supported_passages" | "no_relevant_evidence" | "navigation_prompt";
};

export type AssistantResponse = {
  answer: string;
  explanation: string;
  common_causes?: string[];
  self_care?: string[];
  warning_signs?: string[];
  warning_signs_intro?: string;
  sections?: AssistantAnswerSection[];
  relevance_audit?: Array<Record<string, unknown>>;
  validation_decisions?: Array<Record<string, unknown>>;
  follow_up_questions?: string[];
  limitations: string;
  professional_care: string;
  sources: AssistantCitation[];
  retrieval_status: "sources_retrieved" | "no_relevant_source" | "emergency-safety";
  generation: string;
  intent?: string;
  follow_up_resolved?: boolean;
  retrieval_mode?: "live" | "cached" | "local_fallback" | "local_only" | "unavailable" | "no_results";
  live_search_status?: "live_results" | "cached_results" | "unavailable" | "disabled" | "no_results" | "filtered_results";
  conversation_id?: string;
  caution: string;
};

export type AssistantConversation = AssistantResponse & {
  id: string;
  title?: string;
  question: string;
  created_at: string;
  updated_at?: string;
  turn_count?: number;
  messages?: AssistantChatMessage[];
};

export type AssistantChatMessage = {
  id: string;
  turn_index: number;
  role: "user" | "assistant";
  content: string;
  response?: AssistantResponse | null;
  created_at: string;
};

export type DashboardData = {
  assessment_count: number;
  recommendation_count: number;
  saved_provider_count: number;
  profile_completion: { completed: number; total: number; percentage: number };
  recent_assessments: {
    id: string;
    created_at: string;
    severity: string | null;
    emergency: boolean;
    symptoms: string[];
  }[];
  recent_recommendations: DashboardRecommendation[];
  saved_providers: Provider[];
  recent_activity: { type: string; id: string; created_at: string }[];
};
