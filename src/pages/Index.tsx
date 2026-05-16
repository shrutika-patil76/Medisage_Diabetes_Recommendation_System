import { Link } from "react-router-dom";
import {
  Brain, Shield, Lightbulb, BarChart3, ChevronRight,
  Pill, FlaskConical, CheckCircle, Zap, Database, TrendingUp,
} from "lucide-react";

const stats = [
  { value: "0.894", label: "Best AUC", sub: "Insulin prediction" },
  { value: "0.773", label: "Avg AUC-ROC", sub: "All medications" },
  { value: "3", label: "ML Models", sub: "XGBoost · RF · SVM" },
  { value: "101K+", label: "Records", sub: "Training dataset" },
];

const features = [
  { icon: Brain,    color: "from-blue-500 to-cyan-500",    title: "Ensemble ML",         desc: "XGBoost, Random Forest & SVM trained with class-weight balancing on 101,766 hospital records" },
  { icon: Shield,   color: "from-violet-500 to-purple-600", title: "Risk Stratification", desc: "Low / Moderate / High classification from HbA1c, glucose, BMI, and age in real time" },
  { icon: Pill,     color: "from-emerald-500 to-teal-500",  title: "8 Medications",       desc: "Insulin, Metformin, Glipizide, Glyburide, Glimepiride, Pioglitazone, Rosiglitazone, Repaglinide" },
  { icon: Lightbulb,color: "from-amber-400 to-orange-500",  title: "SHAP Explainability", desc: "Per-feature contribution bars showing exactly which biomarkers drove each recommendation" },
  { icon: BarChart3, color: "from-pink-500 to-rose-500",   title: "Performance Analytics",desc: "AUC up to 0.894, per-medication threshold optimization, confusion matrix & ROC curves" },
  { icon: Zap,      color: "from-sky-400 to-blue-500",     title: "Instant Inference",   desc: "6-input clinical form — Age, HbA1c, Glucose, BMI, medication status — results in <500ms" },
];

const guidelines = [
  { condition: "HbA1c < 7% + BMI > 25",          recommendation: "Lifestyle Modification",    type: "low"      },
  { condition: "HbA1c 7–9% + Low CV Risk",        recommendation: "Metformin (First-Line)",    type: "moderate" },
  { condition: "High Cardiovascular Risk",         recommendation: "SGLT-2 Inhibitors",         type: "moderate" },
  { condition: "HbA1c > 9% + High Glucose",       recommendation: "Insulin + Metformin",       type: "high"     },
] as const;

const riskColor = { low: "text-emerald-400", moderate: "text-amber-400", high: "text-rose-400" };
const riskBg    = { low: "border-emerald-500/20 bg-emerald-500/5", moderate: "border-amber-500/20 bg-amber-500/5", high: "border-rose-500/20 bg-rose-500/5" };

export default function Index() {
  return (
    <div className="min-h-screen bg-background text-foreground overflow-x-hidden">

      {/* ── HERO ─────────────────────────────────────────────────────────── */}
      <section className="relative min-h-screen flex items-center justify-center pt-16 pb-12 overflow-hidden px-4">

        {/* Animated background blobs */}
        <div className="absolute inset-0 pointer-events-none">
          <div className="absolute top-1/4 left-1/4 w-96 h-96 rounded-full bg-blue-600/20 blur-[120px] float" />
          <div className="absolute bottom-1/4 right-1/4 w-80 h-80 rounded-full bg-cyan-500/15 blur-[100px] float-delay" />
          <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[600px] h-[600px] rounded-full bg-violet-600/8 blur-[150px]" />
        </div>

        {/* Grid overlay */}
        <div className="absolute inset-0 opacity-[0.04]" style={{
          backgroundImage: "linear-gradient(white 1px, transparent 1px), linear-gradient(90deg, white 1px, transparent 1px)",
          backgroundSize: "48px 48px",
        }} />

        <div className="relative w-full max-w-7xl mx-auto text-center">

          {/* Badge */}
          <div className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full glass mb-10 animate-fade-in-up">
            <div className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
            <span className="text-sm text-muted-foreground font-medium tracking-widest uppercase">
              XAI-Powered Clinical Decision Support
            </span>
          </div>

          {/* Headline */}
          <h1 className="text-6xl sm:text-7xl lg:text-8xl font-bold leading-[1.05] mb-8 animate-fade-in-up" style={{ animationDelay: "0.1s" }}>
            AI-Powered
            <span className="block gradient-text mt-2">Diabetes Medication</span>
            <span className="block text-foreground mt-1">Recommendation</span>
          </h1>

          <p className="text-xl sm:text-2xl text-muted-foreground max-w-4xl mx-auto leading-relaxed mb-12 animate-fade-in-up" style={{ animationDelay: "0.2s" }}>
            Combining XGBoost, Random Forest & SVM with SHAP explainability to transform
            patient biomarkers into transparent, guideline-aligned prescribing guidance.
          </p>

          {/* CTAs */}
          <div className="flex flex-col sm:flex-row items-center justify-center gap-5 mb-16 animate-fade-in-up" style={{ animationDelay: "0.3s" }}>
            <Link
              to="/assessment"
              className="group flex items-center gap-3 px-10 py-5 rounded-2xl font-semibold text-lg text-white bg-gradient-to-r from-blue-500 to-cyan-500 hover:from-blue-400 hover:to-cyan-400 shadow-lg shadow-blue-500/30 hover:shadow-blue-500/50 transition-all duration-300 hover:scale-105"
            >
              <FlaskConical className="w-6 h-6" />
              Start Patient Assessment
              <ChevronRight className="w-5 h-5 group-hover:translate-x-1 transition-transform" />
            </Link>
            <Link
              to="/performance"
              className="flex items-center gap-3 px-10 py-5 rounded-2xl font-semibold text-lg text-muted-foreground glass hover:text-foreground transition-all duration-300"
            >
              <BarChart3 className="w-6 h-6" />
              View Model Performance
            </Link>
          </div>

          {/* Stats row */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-6 animate-fade-in-up" style={{ animationDelay: "0.4s" }}>
            {stats.map(({ value, label, sub }) => (
              <div key={label} className="glass rounded-2xl p-6 hover:border-blue-500/30 transition-colors card-hover">
                <p className="text-4xl font-bold gradient-text stat-glow">{value}</p>
                <p className="text-base font-semibold text-foreground mt-2">{label}</p>
                <p className="text-sm text-muted-foreground mt-1">{sub}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── FEATURES ─────────────────────────────────────────────────────── */}
      <section className="py-24 relative px-4">
        <div className="absolute inset-0 bg-gradient-to-b from-transparent via-blue-950/20 to-transparent pointer-events-none" />
        <div className="max-w-7xl mx-auto">

          <div className="text-center mb-16">
            <span className="text-sm font-semibold text-cyan-400 uppercase tracking-widest">Capabilities</span>
            <h2 className="text-5xl font-bold text-foreground mt-3 mb-4">Key System Features</h2>
            <p className="text-xl text-muted-foreground max-w-2xl mx-auto">Clinical-grade ML pipeline built for real-world diabetes management</p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-6">
            {features.map(({ icon: Icon, color, title, desc }) => (
              <div key={title} className="group glass rounded-2xl p-7 hover:border-white/20 card-hover cursor-default">
                <div className={`w-14 h-14 rounded-xl bg-gradient-to-br ${color} flex items-center justify-center mb-5 shadow-lg group-hover:scale-110 transition-transform duration-300`}>
                  <Icon className="w-7 h-7 text-white" />
                </div>
                <h3 className="font-bold text-lg text-foreground mb-3">{title}</h3>
                <p className="text-base text-muted-foreground leading-relaxed">{desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── DATASET STRIP ────────────────────────────────────────────────── */}
      <section className="py-16 border-y border-white/5 px-4">
        <div className="max-w-7xl mx-auto">
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-8">
            {[
              { icon: Database, label: "130-US Hospital Dataset", value: "101,766 records", color: "text-blue-400" },
              { icon: TrendingUp, label: "NHANES 2013–2018",       value: "3,105 diabetic patients", color: "text-cyan-400" },
              { icon: BarChart3,  label: "CDC BRFSS 2021",         value: "71,366 diabetic patients", color: "text-violet-400" },
            ].map(({ icon: Icon, label, value, color }) => (
              <div key={label} className="flex items-center gap-5 glass rounded-2xl p-6">
                <div className="w-14 h-14 rounded-xl bg-muted flex items-center justify-center shrink-0">
                  <Icon className={`w-7 h-7 ${color}`} />
                </div>
                <div>
                  <p className="text-sm text-muted-foreground font-medium mb-1">{label}</p>
                  <p className={`text-lg font-bold ${color}`}>{value}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── ADA GUIDELINES ───────────────────────────────────────────────── */}
      <section className="py-24 px-4">
        <div className="max-w-6xl mx-auto">
          <div className="text-center mb-14">
            <span className="text-sm font-semibold text-amber-400 uppercase tracking-widest">ADA 2024 Guidelines</span>
            <h2 className="text-5xl font-bold text-foreground mt-3 mb-4">Clinical Decision Rules</h2>
            <p className="text-xl text-muted-foreground">Evidence-based medication mapping used by the recommendation engine</p>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-5">
            {guidelines.map(({ condition, recommendation, type }) => (
              <div key={condition} className={`flex items-start gap-5 p-6 rounded-2xl border ${riskBg[type]} transition-all hover:scale-[1.02] duration-200`}>
                <CheckCircle className={`w-6 h-6 mt-0.5 shrink-0 ${riskColor[type]}`} />
                <div>
                  <p className="text-sm font-mono text-muted-foreground mb-2">IF: {condition}</p>
                  <p className={`text-base font-bold ${riskColor[type]}`}>→ {recommendation}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── CTA ──────────────────────────────────────────────────────────── */}
      <section className="py-24 relative overflow-hidden px-4">
        <div className="absolute inset-0 pointer-events-none">
          <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[500px] h-[500px] rounded-full bg-blue-600/15 blur-[120px]" />
        </div>
        <div className="relative max-w-4xl mx-auto text-center">
          <div className="glass rounded-3xl p-14">
            <div className="w-20 h-20 rounded-2xl bg-gradient-to-br from-blue-500 to-cyan-500 flex items-center justify-center mx-auto mb-8 glow-blue">
              <FlaskConical className="w-10 h-10 text-white" />
            </div>
            <h2 className="text-5xl font-bold text-foreground mb-5">Ready to Analyze a Patient?</h2>
            <p className="text-xl text-muted-foreground mb-10 leading-relaxed max-w-2xl mx-auto">
              Enter clinical biomarkers and receive an instant ML-powered risk assessment
              with explainable medication recommendations.
            </p>
            <Link
              to="/assessment"
              className="group inline-flex items-center gap-3 px-12 py-5 rounded-2xl font-bold text-lg text-white bg-gradient-to-r from-blue-500 to-cyan-500 hover:from-blue-400 hover:to-cyan-400 shadow-xl shadow-blue-500/30 hover:shadow-blue-500/50 transition-all duration-300 hover:scale-105"
            >
              <FlaskConical className="w-6 h-6" />
              Begin Clinical Assessment
              <ChevronRight className="w-6 h-6 group-hover:translate-x-1 transition-transform" />
            </Link>
            <p className="text-sm text-muted-foreground mt-8">⚕ For clinical support use only — not a substitute for medical judgment</p>
          </div>
        </div>
      </section>

    </div>
  );
}
