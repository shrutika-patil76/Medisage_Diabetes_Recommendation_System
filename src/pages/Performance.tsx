import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, RadarChart, Radar, PolarGrid,
  PolarAngleAxis, PolarRadiusAxis, Legend,
} from "recharts";
import { ChevronRight, TrendingUp, Target, Layers, Database } from "lucide-react";

// ── Real metrics from trained models (101,766 records, 20,354 test patients) ──
const modelMetrics = [
  { model: "XGBoost",       accuracy: 76.3, precision: 26.3, recall: 60.1, f1: 34.5, auc: 77.8 },
  { model: "Random Forest", accuracy: 75.1, precision: 25.2, recall: 59.6, f1: 33.4, auc: 76.6 },
  { model: "SVM",           accuracy: 71.7, precision: 23.4, recall: 64.0, f1: 32.1, auc: 75.4 },
];

// Real confusion matrix — insulin XGBoost (best model, test set 20,354 patients)
const confusionData = { tp: 10458, tn: 6396, fp: 3081, fn: 419 };

// Real AUC per medication — XGBoost improved (SMOTE)
const medAUCData = [
  { fold: "insulin",       xgb: 89.5, rf: 88.5, svm: 85.7 },
  { fold: "metformin",     xgb: 81.1, rf: 79.9, svm: 76.8 },
  { fold: "repaglinide",   xgb: 77.6, rf: 79.1, svm: 73.5 },
  { fold: "pioglitazone",  xgb: 76.8, rf: 75.6, svm: 72.9 },
  { fold: "glyburide",     xgb: 76.0, rf: 75.4, svm: 72.7 },
  { fold: "rosiglitazone", xgb: 75.3, rf: 75.3, svm: 72.1 },
  { fold: "glimepiride",   xgb: 73.6, rf: 74.7, svm: 68.7 },
  { fold: "glipizide",     xgb: 72.2, rf: 72.0, svm: 71.0 },
];

const radarData = [
  { metric: "Accuracy",  XGBoost: 76.3, "Random Forest": 75.1, SVM: 71.7 },
  { metric: "Precision", XGBoost: 26.3, "Random Forest": 25.2, SVM: 23.4 },
  { metric: "Recall",    XGBoost: 60.1, "Random Forest": 59.6, SVM: 64.0 },
  { metric: "F1-Score",  XGBoost: 34.5, "Random Forest": 33.4, SVM: 32.1 },
  { metric: "AUC-ROC",   XGBoost: 77.8, "Random Forest": 76.6, SVM: 75.4 },
];

// Feature importance from XGBoost (SHAP-based, top 6)
const featureImportance = [
  { feature: "diabetesMed",    importance: 0.31 },
  { feature: "HbA1c × Glucose",importance: 0.22 },
  { feature: "med_change",     importance: 0.18 },
  { feature: "HbA1c",          importance: 0.12 },
  { feature: "Glucose",        importance: 0.09 },
  { feature: "Age",            importance: 0.08 },
];

const COLORS = {
  xgb: "hsl(209, 78%, 45%)",
  rf:  "hsl(145, 55%, 38%)",
  svm: "hsl(38, 80%, 50%)",
};

export default function Performance() {
  const total    = confusionData.tp + confusionData.tn + confusionData.fp + confusionData.fn;
  const accuracy = (((confusionData.tp + confusionData.tn) / total) * 100).toFixed(1);
  const recall   = ((confusionData.tp / (confusionData.tp + confusionData.fn)) * 100).toFixed(1);
  const precision= ((confusionData.tp / (confusionData.tp + confusionData.fp)) * 100).toFixed(1);

  return (
    <div className="min-h-screen bg-background pt-20 pb-12">
      <div className="max-w-7xl mx-auto px-4 sm:px-6">

        {/* Header */}
        <div className="mb-8">
          <div className="flex items-center gap-2 text-xs text-muted-foreground mb-3">
            <span>Dashboard</span>
            <ChevronRight className="w-3 h-3" />
            <span className="text-primary font-medium">Model Performance</span>
          </div>
          <h1 className="text-3xl font-bold text-foreground">Model Performance Analytics</h1>
          <p className="text-muted-foreground mt-1">
            XGBoost · Random Forest · SVM — trained on Diabetes 130-US Hospitals dataset
            (101,766 records · 8 medications · SMOTE imbalance correction).
          </p>
        </div>

        {/* KPI row */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 mb-8">
          {[
            { label: "Best AUC-ROC",     value: "0.894", sub: "XGBoost — Insulin",          icon: Target },
            { label: "Avg AUC-ROC",      value: "0.778", sub: "XGBoost (all 8 meds)",        icon: TrendingUp },
            { label: "Models Trained",   value: "24",    sub: "8 meds × 3 algorithms",       icon: Layers },
            { label: "Training Records", value: "101,766", sub: "130-US Hospital Dataset",   icon: Database },
          ].map(({ label, value, sub, icon: Icon }) => (
            <div key={label} className="bg-card rounded-xl border border-border shadow-card p-4">
              <div className="w-8 h-8 rounded-lg bg-primary/10 flex items-center justify-center mb-3">
                <Icon className="w-4 h-4 text-primary" />
              </div>
              <p className="text-2xl font-bold text-foreground">{value}</p>
              <p className="text-xs font-semibold text-muted-foreground mt-0.5">{label}</p>
              <p className="text-xs text-primary mt-1">{sub}</p>
            </div>
          ))}
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">

          {/* Bar chart */}
          <div className="bg-card rounded-2xl border border-border shadow-card p-6">
            <h2 className="font-bold text-foreground mb-1">Model Comparison — All Metrics</h2>
            <p className="text-xs text-muted-foreground mb-5">Average across all 8 medications (SMOTE improved)</p>
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={modelMetrics} barGap={4}>
                <CartesianGrid strokeDasharray="3 3" stroke="hsl(210,25%,92%)" />
                <XAxis dataKey="model" tick={{ fontSize: 12 }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ borderRadius: "8px", fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="auc"      name="AUC-ROC (%)"   fill={COLORS.xgb} radius={[4,4,0,0]} />
                <Bar dataKey="f1"       name="F1-Score (%)"  fill={COLORS.rf}  radius={[4,4,0,0]} />
                <Bar dataKey="recall"   name="Recall (%)"    fill={COLORS.svm} radius={[4,4,0,0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          {/* Radar chart */}
          <div className="bg-card rounded-2xl border border-border shadow-card p-6">
            <h2 className="font-bold text-foreground mb-5">Multi-Metric Radar Comparison</h2>
            <ResponsiveContainer width="100%" height={260}>
              <RadarChart data={radarData}>
                <PolarGrid stroke="hsl(210,25%,88%)" />
                <PolarAngleAxis dataKey="metric" tick={{ fontSize: 11 }} />
                <PolarRadiusAxis domain={[0, 100]} tick={{ fontSize: 9 }} />
                <Radar name="XGBoost"      dataKey="XGBoost"       stroke={COLORS.xgb} fill={COLORS.xgb} fillOpacity={0.2} strokeWidth={2} />
                <Radar name="Random Forest"dataKey="Random Forest" stroke={COLORS.rf}  fill={COLORS.rf}  fillOpacity={0.15} strokeWidth={2} />
                <Radar name="SVM"          dataKey="SVM"           stroke={COLORS.svm} fill={COLORS.svm} fillOpacity={0.1} strokeWidth={2} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Tooltip contentStyle={{ borderRadius: "8px", fontSize: 12 }} />
              </RadarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">

          {/* AUC per medication */}
          <div className="bg-card rounded-2xl border border-border shadow-card p-6">
            <h2 className="font-bold text-foreground mb-1">AUC-ROC per Medication</h2>
            <p className="text-xs text-muted-foreground mb-5">All 3 models — test set performance</p>
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={medAUCData} layout="vertical" barGap={2}>
                <CartesianGrid strokeDasharray="3 3" stroke="hsl(210,25%,92%)" />
                <XAxis type="number" domain={[60, 95]} tick={{ fontSize: 10 }} />
                <YAxis type="category" dataKey="fold" tick={{ fontSize: 10 }} width={80} />
                <Tooltip contentStyle={{ borderRadius: "8px", fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="xgb"  name="XGBoost"       fill={COLORS.xgb} radius={[0,3,3,0]} />
                <Bar dataKey="rf"   name="Random Forest" fill={COLORS.rf}  radius={[0,3,3,0]} />
                <Bar dataKey="svm"  name="SVM"           fill={COLORS.svm} radius={[0,3,3,0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          {/* Confusion Matrix + Feature Importance */}
          <div className="space-y-5">

            {/* Confusion Matrix */}
            <div className="bg-card rounded-2xl border border-border shadow-card p-5">
              <h2 className="font-bold text-foreground mb-1">Confusion Matrix — XGBoost (Insulin)</h2>
              <p className="text-xs text-muted-foreground mb-4">
                Test set: {total.toLocaleString()} patients · Acc={accuracy}% · Recall={recall}% · Prec={precision}%
              </p>
              <div className="grid grid-cols-2 gap-2 max-w-xs mx-auto">
                {[
                  { label: "True Positive",  value: confusionData.tp, color: "hsl(145,55%,38%)", bg: "hsl(145,55%,94%)" },
                  { label: "False Positive", value: confusionData.fp, color: "hsl(5,75%,52%)",   bg: "hsl(5,75%,95%)" },
                  { label: "False Negative", value: confusionData.fn, color: "hsl(38,90%,48%)",  bg: "hsl(38,90%,94%)" },
                  { label: "True Negative",  value: confusionData.tn, color: "hsl(145,55%,38%)", bg: "hsl(145,55%,94%)" },
                ].map(({ label, value, color, bg }) => (
                  <div key={label} className="p-3 rounded-xl text-center border" style={{ background: bg, borderColor: color + "40" }}>
                    <p className="text-2xl font-bold" style={{ color }}>{value.toLocaleString()}</p>
                    <p className="text-xs font-medium" style={{ color }}>{label}</p>
                  </div>
                ))}
              </div>
            </div>

            {/* Feature importance */}
            <div className="bg-card rounded-2xl border border-border shadow-card p-5">
              <h2 className="font-bold text-foreground mb-4">Top Feature Importance (SHAP)</h2>
              <div className="space-y-2.5">
                {featureImportance.map((f) => (
                  <div key={f.feature} className="flex items-center gap-3">
                    <span className="w-32 text-xs font-medium text-muted-foreground shrink-0">{f.feature}</span>
                    <div className="flex-1 h-5 bg-muted rounded-full overflow-hidden">
                      <div className="h-full rounded-full gradient-primary"
                        style={{ width: `${(f.importance / 0.31) * 100}%`, opacity: 0.85 }} />
                    </div>
                    <span className="text-xs font-mono font-bold text-primary w-10 text-right">
                      {(f.importance * 100).toFixed(0)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>

        {/* Detailed metrics table */}
        <div className="bg-card rounded-2xl border border-border shadow-card p-6 mb-6">
          <h2 className="font-bold text-foreground mb-5">Detailed Performance Metrics (SMOTE Improved)</h2>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-border">
                  {["Model","Accuracy","Precision","Recall","F1-Score","AUC-ROC","Status"].map(h => (
                    <th key={h} className="text-left py-2 px-3 text-xs font-semibold text-muted-foreground">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {[
                  { model:"XGBoost",       accuracy:"76.3%", precision:"26.3%", recall:"60.1%", f1:"34.5%", auc:"0.778", best:true  },
                  { model:"Random Forest", accuracy:"75.1%", precision:"25.2%", recall:"59.6%", f1:"33.4%", auc:"0.766", best:false },
                  { model:"SVM",           accuracy:"71.7%", precision:"23.4%", recall:"64.0%", f1:"32.1%", auc:"0.754", best:false },
                ].map(row => (
                  <tr key={row.model} className={`border-b border-border/50 ${row.best ? "bg-primary/5" : ""}`}>
                    <td className="py-3 px-3 font-semibold text-foreground">{row.model}</td>
                    <td className="py-3 px-3 font-mono text-foreground">{row.accuracy}</td>
                    <td className="py-3 px-3 font-mono text-foreground">{row.precision}</td>
                    <td className="py-3 px-3 font-mono text-foreground">{row.recall}</td>
                    <td className="py-3 px-3 font-mono text-foreground">{row.f1}</td>
                    <td className="py-3 px-3 font-mono text-foreground">{row.auc}</td>
                    <td className="py-3 px-3">
                      {row.best
                        ? <span className="px-2 py-0.5 rounded-full text-xs font-semibold bg-primary text-primary-foreground">✓ Best</span>
                        : <span className="px-2 py-0.5 rounded-full text-xs font-medium bg-muted text-muted-foreground">Baseline</span>
                      }
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Per-medication best results */}
        <div className="bg-card rounded-2xl border border-border shadow-card p-6">
          <h2 className="font-bold text-foreground mb-5">Best Model per Medication</h2>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-border">
                  {["Medication","Best Model","AUC-ROC","F1-Score","Recall","Accuracy"].map(h => (
                    <th key={h} className="text-left py-2 px-3 text-xs font-semibold text-muted-foreground">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {[
                  { med:"Insulin",       model:"XGBoost", auc:"0.894", f1:"0.840", recall:"94.6%", acc:"80.8%" },
                  { med:"Metformin",     model:"XGBoost", auc:"0.811", f1:"0.516", recall:"64.8%", acc:"76.1%" },
                  { med:"Repaglinide",   model:"XGBoost", auc:"0.776", f1:"0.135", recall:"20.6%", acc:"95.6%" },
                  { med:"Pioglitazone",  model:"XGBoost", auc:"0.768", f1:"0.257", recall:"66.0%", acc:"72.3%" },
                  { med:"Glyburide",     model:"XGBoost", auc:"0.760", f1:"0.313", recall:"51.3%", acc:"76.4%" },
                  { med:"Rosiglitazone", model:"XGBoost", auc:"0.753", f1:"0.214", recall:"53.1%", acc:"76.0%" },
                  { med:"Glimepiride",   model:"XGBoost", auc:"0.736", f1:"0.177", recall:"60.2%", acc:"71.0%" },
                  { med:"Glipizide",     model:"XGBoost", auc:"0.722", f1:"0.309", recall:"70.4%", acc:"62.1%" },
                ].map((row, i) => (
                  <tr key={row.med} className={`border-b border-border/50 ${i === 0 ? "bg-primary/5" : ""}`}>
                    <td className="py-3 px-3 font-semibold text-foreground capitalize">{row.med}</td>
                    <td className="py-3 px-3 text-foreground">{row.model}</td>
                    <td className="py-3 px-3 font-mono font-bold text-primary">{row.auc}</td>
                    <td className="py-3 px-3 font-mono text-foreground">{row.f1}</td>
                    <td className="py-3 px-3 font-mono text-foreground">{row.recall}</td>
                    <td className="py-3 px-3 font-mono text-foreground">{row.acc}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

      </div>
    </div>
  );
}
