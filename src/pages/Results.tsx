import { Link } from "react-router-dom";
import { useState, useEffect } from "react";
import {
  RefreshCw, Lightbulb, AlertTriangle,
  Pill, ChevronRight, Download, BookOpen, Cpu,
  CheckCircle, AlertCircle, Info, ShieldCheck,
} from "lucide-react";
import SHAPChart from "@/components/SHAPChart";
import type { PredictResponse, MedPrediction, RuleBasedResponse, RuleBasedRec, DiagnosisResult } from "@/lib/api";

// ── Medication metadata ───────────────────────────────────────────────────────
const MED_META: Record<string, { class: string; note: string }> = {
  insulin:      { class: "Insulin",          note: "Basal/bolus therapy for severe hyperglycemia" },
  metformin:    { class: "Biguanide",         note: "First-line oral agent, weight-neutral" },
  glipizide:    { class: "Sulfonylurea",      note: "Stimulates insulin secretion" },
  glyburide:    { class: "Sulfonylurea",      note: "Use with caution in elderly / CKD" },
  glimepiride:  { class: "Sulfonylurea",      note: "CKD-safe sulfonylurea" },
  pioglitazone: { class: "Thiazolidinedione", note: "Cardioprotective, improves insulin sensitivity" },
  rosiglitazone:{ class: "Thiazolidinedione", note: "Monitor for fluid retention" },
  repaglinide:  { class: "Meglitinide",       note: "Short-acting, meal-time dosing" },
};

const PRIORITY_STYLE: Record<string, string> = {
  "first-line": "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border border-emerald-500/20",
  "second-line":"bg-amber-500/10  text-amber-600  dark:text-amber-400  border border-amber-500/20",
  "adjunct":    "bg-blue-500/10   text-blue-600   dark:text-blue-400   border border-blue-500/20",
  "always":     "bg-violet-500/10 text-violet-600 dark:text-violet-400 border border-violet-500/20",
};

function confLabel(prob: number): "high" | "medium" | "low" {
  return prob >= 0.6 ? "high" : prob >= 0.35 ? "medium" : "low";
}
const CONF_STYLE = {
  high:   "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400",
  medium: "bg-amber-500/10  text-amber-600  dark:text-amber-400",
  low:    "bg-muted text-muted-foreground",
};

// ── Main ──────────────────────────────────────────────────────────────────────
export default function Results() {
  const [ml,   setMl]   = useState<PredictResponse | null>(null);
  const [rule, setRule] = useState<RuleBasedResponse | null>(null);

  useEffect(() => {
    const rawMl   = sessionStorage.getItem("prediction");
    const rawRule = sessionStorage.getItem("rule_based");
    if (rawMl)   try { setMl(JSON.parse(rawMl));     } catch { /* ignore */ }
    if (rawRule) try { setRule(JSON.parse(rawRule));  } catch { /* ignore */ }
  }, []);

  if (!ml) {
    return (
      <div className="min-h-screen bg-background pt-20 flex items-center justify-center">
        <div className="text-center">
          <AlertTriangle className="w-14 h-14 text-amber-500 mx-auto mb-4" />
          <h2 className="text-2xl font-bold text-foreground mb-2">No Results Yet</h2>
          <p className="text-muted-foreground mb-6">Complete an assessment first.</p>
          <Link to="/assessment"
            className="inline-flex items-center gap-2 px-6 py-3 rounded-xl gradient-primary text-primary-foreground font-semibold shadow-medical">
            <Pill className="w-4 h-4" /> Start Assessment
          </Link>
        </div>
      </div>
    );
  }

  // ── Non-diabetic: show diagnosis result only ──────────────────────────────
  if (ml.diabetic === false) {
    const diag = ml.diagnosis;
    return (
      <div className="min-h-screen bg-background pt-20 flex items-center justify-center">
        <div className="max-w-lg w-full mx-4">
          <div className="bg-card rounded-2xl border border-emerald-500/30 shadow-card p-8 text-center">
            <div className="w-20 h-20 rounded-full bg-emerald-500/15 flex items-center justify-center mx-auto mb-6">
              <span className="text-4xl">✅</span>
            </div>
            <h2 className="text-2xl font-bold text-foreground mb-2">No Diabetes Detected</h2>
            <p className="text-muted-foreground mb-6">
              Based on the provided clinical parameters, this patient does not currently
              meet the diabetes diagnosis criteria.
            </p>

            {diag?.available && (
              <div className="bg-emerald-500/5 border border-emerald-500/20 rounded-xl p-4 mb-6 text-left space-y-3">
                <div className="flex justify-between text-sm">
                  <span className="text-muted-foreground">Diagnosis</span>
                  <span className="font-semibold text-emerald-600 dark:text-emerald-400">{diag.diagnosis}</span>
                </div>
                <div className="flex justify-between text-sm">
                  <span className="text-muted-foreground">Diabetes Probability</span>
                  <span className="font-mono font-bold text-foreground">{diag.probability_percent?.toFixed(1)}%</span>
                </div>
                <div className="flex justify-between text-sm">
                  <span className="text-muted-foreground">Risk Level</span>
                  <span className="font-semibold capitalize text-emerald-600 dark:text-emerald-400">{diag.risk_level}</span>
                </div>
                <div className="h-2 bg-muted rounded-full overflow-hidden">
                  <div className="h-full rounded-full bg-emerald-500"
                    style={{ width: `${diag.probability_percent}%` }} />
                </div>
                <p className="text-xs text-muted-foreground">
                  Model: {diag.model} · Dataset: {diag.dataset} · AUC: {diag.auc?.toFixed(3)}
                </p>
              </div>
            )}

            <p className="text-sm text-muted-foreground mb-6">
              {ml.message}
            </p>

            <div className="flex gap-3 justify-center">
              <Link to="/assessment"
                className="flex items-center gap-2 px-5 py-2.5 rounded-xl border border-border bg-card text-sm font-medium hover:bg-muted transition-colors">
                <RefreshCw className="w-4 h-4" /> New Assessment
              </Link>
            </div>

            <p className="text-xs text-muted-foreground mt-6">
              ⚕ Continue monitoring. Reassess if symptoms develop or risk factors change.
            </p>
          </div>
        </div>
      </div>
    );
  }

  const recommended = ml.all_predictions.filter(p => p.prescribed);
  const others      = ml.all_predictions.filter(p => !p.prescribed);

  return (
    <div className="min-h-screen bg-background pt-20 pb-12">
      <div className="max-w-7xl mx-auto px-4 sm:px-6">

        {/* Header */}
        <div className="flex items-center justify-between mb-8">
          <div>
            <div className="flex items-center gap-2 text-xs text-muted-foreground mb-2">
              <Link to="/" className="hover:text-primary">Dashboard</Link>
              <ChevronRight className="w-3 h-3" />
              <Link to="/assessment" className="hover:text-primary">Assessment</Link>
              <ChevronRight className="w-3 h-3" />
              <span className="text-primary font-medium">Results</span>
            </div>
            <h1 className="text-3xl font-bold text-foreground">Clinical Decision Report</h1>
            <p className="text-muted-foreground mt-1">
              {ml.dataset} · {ml.n_patients_trained.toLocaleString()} records ·
              Model: <span className="text-primary font-medium">{ml.model_used}</span>
            </p>
          </div>
          <div className="hidden sm:flex gap-3">
            <Link to="/assessment"
              className="flex items-center gap-2 px-4 py-2 rounded-lg border border-border bg-card text-sm font-medium hover:bg-muted transition-colors">
              <RefreshCw className="w-4 h-4" /> New Assessment
            </Link>
            <button className="flex items-center gap-2 px-4 py-2 rounded-lg gradient-primary text-primary-foreground text-sm font-medium shadow-medical hover:opacity-90">
              <Download className="w-4 h-4" /> Export
            </button>
          </div>
        </div>

        {/* ── DIAGNOSIS CHECK ───────────────────────────────────────── */}
        {ml.diagnosis?.available && <DiagnosisPanel diag={ml.diagnosis} />}

        {/* SHAP */}
        <div className="bg-card rounded-2xl border border-border shadow-card p-6 mb-8">
          <div className="flex items-center gap-2 mb-4">
            <Lightbulb className="w-5 h-5 text-primary" />
            <h2 className="font-bold text-foreground">SHAP Explainability — Feature Contributions</h2>
          </div>
          {ml.shap_features.length > 0
            ? <SHAPChart features={ml.shap_features} />
            : <p className="text-sm text-muted-foreground">SHAP not available for this model.</p>
          }
        </div>

        {/* ── CONSENSUS RECOMMENDATIONS ─────────────────────────────── */}
        {rule && <ConsensusPanel ml={ml} rule={rule} />}

        {/* ── TWO COLUMN LAYOUT ─────────────────────────────────────────── */}
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-6 mb-8">

          {/* ── LEFT: ML Predictions ──────────────────────────────────── */}
          <div className="space-y-4">
            {/* Header */}
            <div className="flex items-center gap-3 px-1">
              <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-blue-500 to-cyan-500 flex items-center justify-center shadow-lg">
                <Cpu className="w-5 h-5 text-white" />
              </div>
              <div>
                <h2 className="text-lg font-bold text-foreground">ML Model Predictions</h2>
                <p className="text-xs text-muted-foreground">
                  {ml.model_used} · Trained on {ml.n_patients_trained.toLocaleString()} hospital records
                </p>
              </div>
              <span className="ml-auto text-xs px-2 py-1 rounded-full bg-blue-500/10 text-blue-600 dark:text-blue-400 border border-blue-500/20 font-medium">
                Data-Driven
              </span>
            </div>

            {/* Recommended */}
            {recommended.length > 0 ? (
              <div className="space-y-3">
                <p className="text-xs font-semibold text-muted-foreground uppercase tracking-wide px-1">
                  Recommended ({recommended.length})
                </p>
                {recommended.map(p => <MLCard key={p.name} pred={p} highlight />)}
              </div>
            ) : (
              <div className="bg-muted/50 rounded-xl p-4 text-sm text-muted-foreground text-center">
                No medications crossed the recommendation threshold.
              </div>
            )}

            {/* Others */}
            {others.length > 0 && (
              <div className="space-y-3">
                <p className="text-xs font-semibold text-muted-foreground uppercase tracking-wide px-1">
                  Below Threshold ({others.length})
                </p>
                {others.map(p => <MLCard key={p.name} pred={p} />)}
              </div>
            )}
          </div>

          {/* ── RIGHT: Rule-Based Guidelines ──────────────────────────── */}
          <div className="space-y-4">
            {/* Header */}
            <div className="flex items-center gap-3 px-1">
              <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-emerald-500 to-teal-500 flex items-center justify-center shadow-lg">
                <BookOpen className="w-5 h-5 text-white" />
              </div>
              <div>
                <h2 className="text-lg font-bold text-foreground">ADA 2024 Guidelines</h2>
                <p className="text-xs text-muted-foreground">
                  Evidence-based clinical rules · Standards of Medical Care
                </p>
              </div>
              <span className="ml-auto text-xs px-2 py-1 rounded-full bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border border-emerald-500/20 font-medium">
                Rule-Based
              </span>
            </div>

            {rule ? (
              <div className="space-y-3">
                {rule.recommendations.map(r => <RuleCard key={r.medication} rec={r} />)}
              </div>
            ) : (
              <div className="bg-muted/50 rounded-xl p-4 text-sm text-muted-foreground text-center">
                Rule-based recommendations not available.
              </div>
            )}
          </div>
        </div>

        {/* ── CONCORDANCE PANEL ─────────────────────────────────────── */}
        {rule && <ConcordancePanel ml={ml} rule={rule} />}

        {/* Info bar */}
        <div className="bg-gradient-to-r from-primary/8 to-teal/8 border border-primary/20 rounded-2xl p-5 mb-6 grid grid-cols-2 sm:grid-cols-4 gap-4">
          <Stat label="Dataset"     value={ml.dataset} />
          <Stat label="Patients"    value={ml.n_patients_trained.toLocaleString()} />
          <Stat label="ML Model"    value={ml.model_used} />
          <Stat label="Guideline"   value="ADA 2024" />
        </div>

        {/* Disclaimer */}
        <div className="bg-muted/50 border border-border rounded-xl p-4 text-xs text-muted-foreground">
          <strong className="text-foreground">⚕ Clinical Disclaimer:</strong> This report is generated by an
          AI-assisted clinical decision support system. ML predictions are data-driven from 101,766 hospital
          records. Rule-based recommendations follow ADA 2024 Standards of Care. Neither constitutes a
          medical diagnosis or prescription. All decisions must be made by a licensed physician.
        </div>
      </div>
    </div>
  );
}

// ── ML Card ───────────────────────────────────────────────────────────────────
function MLCard({ pred, highlight = false }: { pred: MedPrediction; highlight?: boolean }) {
  const conf = confLabel(pred.probability);
  const meta = MED_META[pred.name];
  return (
    <div className={`rounded-xl border p-4 space-y-3 transition-shadow hover:shadow-medical ${
      highlight ? "border-blue-500/30 bg-blue-500/5" : "border-border bg-card"
    }`}>
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <Cpu className="w-3.5 h-3.5 text-blue-500" />
            <h3 className="font-bold text-foreground capitalize">{pred.name}</h3>
          </div>
          <p className="text-xs text-muted-foreground mt-0.5">{meta?.class ?? "Diabetes Medication"}</p>
        </div>
        <span className={`px-2 py-0.5 rounded-full text-xs font-semibold shrink-0 ${CONF_STYLE[conf]}`}>
          {conf} confidence
        </span>
      </div>
      {meta?.note && <p className="text-xs text-muted-foreground">{meta.note}</p>}
      <div className="space-y-1">
        <div className="flex justify-between text-xs">
          <span className="text-muted-foreground">ML Probability</span>
          <span className="font-mono font-bold text-blue-600 dark:text-blue-400">
            {pred.probability_percent.toFixed(1)}%
          </span>
        </div>
        <div className="h-2 bg-muted rounded-full overflow-hidden">
          <div className="h-full rounded-full bg-gradient-to-r from-blue-500 to-cyan-500"
            style={{ width: `${pred.probability_percent}%` }} />
        </div>
        <div className="flex justify-between text-xs text-muted-foreground">
          <span>{pred.model_used}</span>
          <span>threshold: {(pred.threshold * 100).toFixed(0)}%</span>
        </div>
      </div>
    </div>
  );
}

// ── Rule Card ─────────────────────────────────────────────────────────────────
function RuleCard({ rec }: { rec: RuleBasedRec }) {
  const [expanded, setExpanded] = useState(false);
  const PriorityIcon = rec.priority === "first-line" ? CheckCircle
    : rec.priority === "always" ? CheckCircle
    : rec.priority === "second-line" ? AlertCircle : Info;

  return (
    <div className="rounded-xl border border-border bg-card p-4 space-y-3 hover:shadow-medical transition-shadow">
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <BookOpen className="w-3.5 h-3.5 text-emerald-500" />
            <h3 className="font-bold text-foreground capitalize">{rec.medication}</h3>
          </div>
          <p className="text-xs text-muted-foreground mt-0.5">{rec.drug_class}</p>
        </div>
        <span className={`flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-semibold shrink-0 ${PRIORITY_STYLE[rec.priority] ?? PRIORITY_STYLE.adjunct}`}>
          <PriorityIcon className="w-3 h-3" />
          {rec.priority}
        </span>
      </div>

      {/* Rule trigger */}
      <div className="bg-muted/50 rounded-lg px-3 py-2">
        <p className="text-xs font-mono text-muted-foreground">IF: {rec.rule}</p>
      </div>

      {/* Confidence bar */}
      <div className="space-y-1">
        <div className="flex justify-between text-xs">
          <span className="text-muted-foreground">Guideline Confidence</span>
          <span className="font-mono font-bold text-emerald-600 dark:text-emerald-400">{rec.confidence}%</span>
        </div>
        <div className="h-2 bg-muted rounded-full overflow-hidden">
          <div className="h-full rounded-full bg-gradient-to-r from-emerald-500 to-teal-500"
            style={{ width: `${rec.confidence}%` }} />
        </div>
      </div>

      {/* Expand/collapse details */}
      <button
        onClick={() => setExpanded(e => !e)}
        className="text-xs text-primary hover:underline flex items-center gap-1"
      >
        {expanded ? "Hide details" : "Show rationale, dosing & monitoring"}
        <ChevronRight className={`w-3 h-3 transition-transform ${expanded ? "rotate-90" : ""}`} />
      </button>

      {expanded && (
        <div className="space-y-3 pt-1 border-t border-border">
          <div>
            <p className="text-xs font-semibold text-foreground mb-1">Rationale</p>
            <p className="text-xs text-muted-foreground leading-relaxed">{rec.rationale}</p>
          </div>
          <div>
            <p className="text-xs font-semibold text-foreground mb-1">Dosing</p>
            <p className="text-xs text-muted-foreground">{rec.dosing}</p>
          </div>
          {rec.contraindications.length > 0 && (
            <div>
              <p className="text-xs font-semibold text-foreground mb-1">Contraindications</p>
              <ul className="space-y-0.5">
                {rec.contraindications.map(c => (
                  <li key={c} className="flex items-start gap-1.5 text-xs text-red-600 dark:text-red-400">
                    <span className="mt-1 w-1 h-1 rounded-full bg-red-500 shrink-0" />
                    {c}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {rec.monitoring.length > 0 && (
            <div>
              <p className="text-xs font-semibold text-foreground mb-1">Monitoring</p>
              <ul className="space-y-0.5">
                {rec.monitoring.map(m => (
                  <li key={m} className="flex items-start gap-1.5 text-xs text-muted-foreground">
                    <span className="mt-1 w-1 h-1 rounded-full bg-primary shrink-0" />
                    {m}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// ── Consensus Panel ───────────────────────────────────────────────────────────
function ConsensusPanel({ ml, rule }: { ml: PredictResponse; rule: RuleBasedResponse }) {
  // ML recommended medications (prescribed = true)
  const mlMeds = ml.all_predictions
    .filter(p => p.prescribed)
    .map(p => p.name.toLowerCase());

  // Rule-based first-line medications
  const ruleMeds = rule.recommendations
    .filter(r => r.priority === "first-line" || r.priority === "always")
    .map(r => r.medication.split(" ")[0].toLowerCase());

  // Find consensus — medications both agree on
  const consensus = ml.all_predictions.filter(p => {
    const mlName = p.name.toLowerCase();
    return p.prescribed && ruleMeds.some(r => r.includes(mlName) || mlName.includes(r));
  });

  // Get rule details for consensus meds
  const getRuleRec = (medName: string) =>
    rule.recommendations.find(r =>
      r.medication.toLowerCase().includes(medName.toLowerCase()) ||
      medName.toLowerCase().includes(r.medication.split(" ")[0].toLowerCase())
    );

  if (consensus.length === 0) {
    return (
      <div className="bg-amber-500/5 border border-amber-500/30 rounded-2xl p-6 mb-8">
        <div className="flex items-center gap-3 mb-2">
          <ShieldCheck className="w-6 h-6 text-amber-500" />
          <h2 className="text-lg font-bold text-foreground">Consensus Recommendations</h2>
          <span className="ml-auto text-xs px-2 py-1 rounded-full bg-amber-500/10 text-amber-600 dark:text-amber-400 border border-amber-500/20">
            No Agreement
          </span>
        </div>
        <p className="text-sm text-muted-foreground">
          ML model and ADA guidelines do not agree on any medication for this patient profile.
          Review both outputs below and apply clinical judgment.
        </p>
      </div>
    );
  }

  return (
    <div className="bg-gradient-to-r from-emerald-500/8 to-teal-500/8 border border-emerald-500/30 rounded-2xl p-6 mb-8">
      <div className="flex items-center gap-3 mb-5">
        <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-emerald-500 to-teal-500 flex items-center justify-center shadow-lg">
          <ShieldCheck className="w-5 h-5 text-white" />
        </div>
        <div>
          <h2 className="text-lg font-bold text-foreground">
            Consensus Recommendations
          </h2>
          <p className="text-xs text-muted-foreground">
            Both ML model and ADA 2024 guidelines agree on these medications
          </p>
        </div>
        <span className="ml-auto text-xs px-3 py-1.5 rounded-full bg-emerald-500 text-white font-semibold shadow-sm">
          {consensus.length} agreed
        </span>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
        {consensus.map(pred => {
          const ruleRec = getRuleRec(pred.name);
          const meta    = MED_META[pred.name];
          return (
            <div key={pred.name}
              className="bg-card rounded-xl border border-emerald-500/30 p-5 space-y-3 shadow-card">
              {/* Header */}
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <CheckCircle className="w-4 h-4 text-emerald-500 shrink-0" />
                    <h3 className="font-bold text-foreground capitalize">{pred.name}</h3>
                  </div>
                  <p className="text-xs text-muted-foreground mt-0.5">{meta?.class ?? "Diabetes Medication"}</p>
                </div>
                <span className="text-xs px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border border-emerald-500/20 font-semibold shrink-0">
                  ✓ Agreed
                </span>
              </div>

              {/* Note */}
              {meta?.note && <p className="text-xs text-muted-foreground">{meta.note}</p>}

              {/* ML probability */}
              <div className="space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="text-muted-foreground flex items-center gap-1">
                    <Cpu className="w-3 h-3" /> ML Probability
                  </span>
                  <span className="font-mono font-bold text-blue-600 dark:text-blue-400">
                    {pred.probability_percent.toFixed(1)}%
                  </span>
                </div>
                <div className="h-1.5 bg-muted rounded-full overflow-hidden">
                  <div className="h-full rounded-full bg-gradient-to-r from-blue-500 to-cyan-500"
                    style={{ width: `${pred.probability_percent}%` }} />
                </div>
              </div>

              {/* Rule confidence */}
              {ruleRec && (
                <div className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="text-muted-foreground flex items-center gap-1">
                      <BookOpen className="w-3 h-3" /> Guideline Confidence
                    </span>
                    <span className="font-mono font-bold text-emerald-600 dark:text-emerald-400">
                      {ruleRec.confidence}%
                    </span>
                  </div>
                  <div className="h-1.5 bg-muted rounded-full overflow-hidden">
                    <div className="h-full rounded-full bg-gradient-to-r from-emerald-500 to-teal-500"
                      style={{ width: `${ruleRec.confidence}%` }} />
                  </div>
                  <p className="text-xs text-muted-foreground font-mono bg-muted/50 rounded px-2 py-1 mt-1">
                    IF: {ruleRec.rule}
                  </p>
                </div>
              )}
            </div>
          );
        })}
      </div>

      <p className="text-xs text-muted-foreground mt-4 text-center">
        ⚕ High clinical confidence — both data-driven ML and evidence-based guidelines support these medications.
        Always validate with a licensed physician before prescribing.
      </p>
    </div>
  );
}

// ── Diagnosis Panel ───────────────────────────────────────────────────────────
function DiagnosisPanel({ diag }: { diag: DiagnosisResult }) {
  const isDiabetic = diag.diabetic;
  const risk = diag.risk_level ?? "low";

  const colors = {
    high:     { bg: "border-red-500/30 bg-red-500/5",     text: "text-red-600 dark:text-red-400",     bar: "bg-red-500" },
    moderate: { bg: "border-amber-500/30 bg-amber-500/5", text: "text-amber-600 dark:text-amber-400", bar: "bg-amber-500" },
    low:      { bg: "border-emerald-500/30 bg-emerald-500/5", text: "text-emerald-600 dark:text-emerald-400", bar: "bg-emerald-500" },
  };
  const c = colors[risk];

  return (
    <div className={`rounded-2xl border p-6 mb-8 ${c.bg}`}>
      <div className="flex items-start justify-between gap-4">
        <div className="flex items-center gap-4">
          <div className={`w-14 h-14 rounded-xl flex items-center justify-center text-2xl font-bold shrink-0 ${
            isDiabetic ? "bg-red-500/15" : "bg-emerald-500/15"
          }`}>
            {isDiabetic ? "⚠️" : "✅"}
          </div>
          <div>
            <h2 className="text-xl font-bold text-foreground">
              Diabetes Diagnosis: <span className={c.text}>{diag.diagnosis}</span>
            </h2>
            <p className="text-sm text-muted-foreground mt-1">
              PIMA Indians dataset model · {diag.model} · AUC {diag.auc?.toFixed(3)}
            </p>
          </div>
        </div>
        <div className="text-right shrink-0">
          <p className={`text-4xl font-bold ${c.text}`}>{diag.probability_percent?.toFixed(1)}%</p>
          <p className="text-xs text-muted-foreground">diabetes probability</p>
        </div>
      </div>

      <div className="mt-4 space-y-2">
        <div className="flex justify-between text-sm">
          <span className="text-muted-foreground">Risk Level</span>
          <span className={`font-semibold capitalize ${c.text}`}>{risk}</span>
        </div>
        <div className="h-3 bg-muted rounded-full overflow-hidden">
          <div className={`h-full rounded-full ${c.bar} transition-all duration-700`}
            style={{ width: `${diag.probability_percent}%` }} />
        </div>
        <p className="text-xs text-muted-foreground">
          {isDiabetic
            ? "Patient shows indicators consistent with diabetes. Medication recommendations below are appropriate."
            : "Patient does not currently meet diabetes diagnosis threshold. Monitor and reassess if symptoms develop."
          }
          {" "}Threshold: {((diag.threshold ?? 0.5) * 100).toFixed(0)}%
        </p>
      </div>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <p className="text-xs text-muted-foreground">{label}</p>
      <p className="font-semibold text-foreground">{value}</p>
    </div>
  );
}

// ── Concordance Panel ─────────────────────────────────────────────────────────
function ConcordancePanel({ ml, rule }: { ml: PredictResponse; rule: RuleBasedResponse }) {
  const mlMeds   = new Set(ml.recommended_medications.map(m => m.toLowerCase()));
  const ruleMeds = new Set(
    rule.recommendations
      .filter(r => r.priority === "first-line" || r.priority === "always")
      .map(r => r.medication.split(" ")[0].toLowerCase())   // first word e.g. "metformin"
  );

  const agree    = [...mlMeds].filter(m => [...ruleMeds].some(r => r.includes(m) || m.includes(r)));
  const mlOnly   = [...mlMeds].filter(m => ![...ruleMeds].some(r => r.includes(m) || m.includes(r)));
  const ruleOnly = [...ruleMeds].filter(r => ![...mlMeds].some(m => r.includes(m) || m.includes(r)));

  const concordanceRate = mlMeds.size === 0 && ruleMeds.size === 0 ? 100
    : Math.round(agree.length / Math.max(Math.max(mlMeds.size, ruleMeds.size), 1) * 100);

  const statusColor = concordanceRate >= 60
    ? "border-emerald-500/30 bg-emerald-500/5"
    : concordanceRate >= 30
    ? "border-amber-500/30 bg-amber-500/5"
    : "border-red-500/30 bg-red-500/5";

  const statusText = concordanceRate >= 60
    ? "High Agreement — Both approaches align on key medications"
    : concordanceRate >= 30
    ? "Partial Agreement — Some differences between ML and guidelines"
    : "Low Agreement — ML and guidelines diverge significantly";

  const statusIcon = concordanceRate >= 60 ? "✅" : concordanceRate >= 30 ? "⚠️" : "❌";

  return (
    <div className={`rounded-2xl border p-6 mb-6 ${statusColor}`}>
      <div className="flex items-start justify-between mb-4">
        <div>
          <h2 className="font-bold text-foreground flex items-center gap-2">
            {statusIcon} ML vs Guidelines — Concordance Analysis
          </h2>
          <p className="text-sm text-muted-foreground mt-1">{statusText}</p>
        </div>
        <div className="text-right shrink-0">
          <p className="text-3xl font-bold text-foreground">{concordanceRate}%</p>
          <p className="text-xs text-muted-foreground">agreement</p>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mb-4">
        {/* Agree */}
        <div className="bg-emerald-500/10 rounded-xl p-3 border border-emerald-500/20">
          <p className="text-xs font-semibold text-emerald-600 dark:text-emerald-400 mb-2">
            ✓ Both Agree ({agree.length})
          </p>
          {agree.length > 0
            ? agree.map(m => <p key={m} className="text-xs text-foreground capitalize">{m}</p>)
            : <p className="text-xs text-muted-foreground">No overlap</p>
          }
        </div>
        {/* ML only */}
        <div className="bg-blue-500/10 rounded-xl p-3 border border-blue-500/20">
          <p className="text-xs font-semibold text-blue-600 dark:text-blue-400 mb-2">
            🤖 ML Only ({mlOnly.length})
          </p>
          {mlOnly.length > 0
            ? mlOnly.map(m => <p key={m} className="text-xs text-foreground capitalize">{m}</p>)
            : <p className="text-xs text-muted-foreground">None</p>
          }
          {mlOnly.length > 0 && (
            <p className="text-xs text-muted-foreground mt-1">
              Learned from hospital data — may reflect complex/severe cases
            </p>
          )}
        </div>
        {/* Rule only */}
        <div className="bg-amber-500/10 rounded-xl p-3 border border-amber-500/20">
          <p className="text-xs font-semibold text-amber-600 dark:text-amber-400 mb-2">
            📋 Guidelines Only ({ruleOnly.length})
          </p>
          {ruleOnly.length > 0
            ? ruleOnly.map(m => <p key={m} className="text-xs text-foreground capitalize">{m}</p>)
            : <p className="text-xs text-muted-foreground">None</p>
          }
          {ruleOnly.length > 0 && (
            <p className="text-xs text-muted-foreground mt-1">
              ADA standard of care — consider if ML threshold not met
            </p>
          )}
        </div>
      </div>

      {/* Clinical interpretation */}
      <div className="bg-background/60 rounded-xl p-4 text-xs text-muted-foreground leading-relaxed">
        <strong className="text-foreground">Clinical Interpretation: </strong>
        {concordanceRate >= 60
          ? "Strong concordance between data-driven ML and evidence-based guidelines. Both approaches support the same treatment direction — high clinical confidence."
          : concordanceRate >= 30
          ? "Partial concordance. The ML model may be capturing patient complexity from hospital data (e.g., severity, comorbidities) that simple rules don't account for. Use clinical judgment to reconcile differences."
          : "Low concordance. The ML model was trained on hospitalized patients (130-US dataset, 1999-2008) who tend to be more severely ill. For outpatient/newly diagnosed patients, ADA guidelines are more appropriate. For complex inpatients, ML predictions may be more relevant."
        }
      </div>
    </div>
  );
}
