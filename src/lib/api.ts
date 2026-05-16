/**
 * MediSage AI — API Client
 * Dataset : Diabetes 130-US Hospitals (101,766 records)
 * Models  : Random Forest | SVM | XGBoost
 */

const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:5000/api";
const API_KEY  = import.meta.env.VITE_API_KEY  || "demo-key-change-in-production";

// ── Input ─────────────────────────────────────────────────────────────────────
export interface PatientInput {
  age:          number;
  hba1c:        number;
  glucose:      number;
  bmi:          number;
  gender?:      string;
  race?:        string;
  on_diabetes_meds?: 0 | 1;
  med_change?:       0 | 1;
  model?:       "RandomForest" | "SVM" | "XGBoost" | "best";
}

// ── Response ──────────────────────────────────────────────────────────────────
export interface MedPrediction {
  name:                string;
  prescribed:          boolean;
  probability:         number;
  probability_percent: number;
  model_used:          string;
  threshold:           number;
}

export interface SHAPFeature {
  name:     string;
  value:    number;
  rawValue: string;
  impact:   "increases" | "decreases";
}

export interface DiagnosisResult {
  available:           boolean;
  diabetic?:           boolean;
  probability?:        number;
  probability_percent?:number;
  risk_level?:         "low" | "moderate" | "high";
  diagnosis?:          string;
  model?:              string;
  dataset?:            string;
  auc?:                number;
  threshold?:          number;
}

export interface PredictResponse {
  success:                  boolean;
  dataset:                  string;
  n_patients_trained:       number;
  model_used:               string;
  diabetic:                 boolean;
  message?:                 string;
  recommended_medications:  string[];
  all_predictions:          MedPrediction[];
  shap_features:            SHAPFeature[];
  diagnosis:                DiagnosisResult;
  timestamp:                string;
}

export interface CompareRow {
  medication:  string;
  best_model:  string;
  RandomForest?: { probability: number; prescribed: boolean; threshold: number };
  SVM?:          { probability: number; prescribed: boolean; threshold: number };
  XGBoost?:      { probability: number; prescribed: boolean; threshold: number };
}

export interface CompareResponse {
  success:    boolean;
  comparison: CompareRow[];
  timestamp:  string;
}

export interface HealthResponse {
  status:      "healthy" | "degraded";
  loaded:      boolean;
  dataset:     string;
  n_patients:  number;
  medications: string[];
  timestamp:   string;
}

export interface RuleBasedRec {
  medication:       string;
  drug_class:       string;
  priority:         "first-line" | "second-line" | "adjunct" | "always";
  confidence:       number;
  rule:             string;
  rationale:        string;
  dosing:           string;
  contraindications: string[];
  monitoring:       string[];
}

export interface RuleBasedResponse {
  success:          boolean;
  guideline:        string;
  recommendations:  RuleBasedRec[];
  patient_inputs:   Record<string, number>;
  timestamp:        string;
}

// ── HTTP helpers ──────────────────────────────────────────────────────────────
async function post<T>(path: string, body: object): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method:  "POST",
    headers: { "Content-Type": "application/json", "X-API-Key": API_KEY },
    body:    JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as any).error || `Request failed: ${res.status}`);
  }
  return res.json();
}

async function get<T>(path: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "X-API-Key": API_KEY },
  });
  if (!res.ok) throw new Error(`Request failed: ${res.status}`);
  return res.json();
}

// ── Public API ────────────────────────────────────────────────────────────────
export const checkHealth = () => get<HealthResponse>("/health");
export const getInfo     = () => get<any>("/info");

export const predict    = (patient: PatientInput) =>
  post<PredictResponse>("/predict", patient);

export const compare = (patient: Omit<PatientInput, "model">) =>
  post<CompareResponse>("/compare", patient);

export const getRuleBased = (patient: Omit<PatientInput, "model">) =>
  post<RuleBasedResponse>("/rule_based", patient);

export async function isApiAvailable(): Promise<boolean> {
  try {
    const h = await checkHealth();
    return h.status === "healthy" && h.loaded;
  } catch {
    return false;
  }
}
