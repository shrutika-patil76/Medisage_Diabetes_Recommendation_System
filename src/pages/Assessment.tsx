import { useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  Droplets, Weight, Clock, User, ChevronRight,
  FlaskConical, AlertCircle, Pill, Activity,
} from "lucide-react";
import { Label } from "@/components/ui/label";
import { Input } from "@/components/ui/input";
import { Slider } from "@/components/ui/slider";
import {
  Select, SelectContent, SelectItem,
  SelectTrigger, SelectValue,
} from "@/components/ui/select";
import { predict, getRuleBased, isApiAvailable, type PatientInput } from "@/lib/api";
import { toast } from "sonner";

const SLIDERS = [
  { key: "age",    label: "Age",           icon: Clock,        min: 18,  max: 100, step: 1,   unit: "years", normal: "—" },
  { key: "hba1c",  label: "HbA1c",         icon: FlaskConical, min: 4,   max: 15,  step: 0.1, unit: "%",     normal: "<5.7" },
  { key: "glucose",label: "Fasting Glucose",icon: Droplets,    min: 50,  max: 500, step: 1,   unit: "mg/dL", normal: "70-99" },
  { key: "bmi",    label: "BMI",            icon: Weight,       min: 15,  max: 60,  step: 0.1, unit: "kg/m²", normal: "18.5-24.9" },
];

const DEFAULTS: Record<string, number> = {
  age: 55, hba1c: 7.5, glucose: 160, bmi: 30,
};

export default function Assessment() {
  const navigate = useNavigate();
  const [nums, setNums]     = useState(DEFAULTS);
  const [gender, setGender] = useState("Female");
  const [race, setRace]     = useState("Caucasian");
  const [model, setModel]   = useState<"RandomForest" | "SVM" | "XGBoost" | "best">("XGBoost");
  const [onMeds, setOnMeds] = useState<0 | 1>(1);
  const [loading, setLoading] = useState(false);

  const setNum = (k: string, v: number) => setNums(p => ({ ...p, [k]: v }));

  const handleAnalyze = async () => {
    setLoading(true);
    try {
      const available = await isApiAvailable();
      if (!available) {
        toast.error("Backend not running", {
          description: "Start it with: python api/app.py",
        });
        setLoading(false);
        return;
      }

      const patient: PatientInput = {
        age:              nums.age,
        hba1c:            nums.hba1c,
        glucose:          nums.glucose,
        bmi:              nums.bmi,
        gender,
        race,
        on_diabetes_meds: onMeds,
        model,
      };

      // Call both ML prediction and rule-based in parallel
      const [mlResult, ruleResult] = await Promise.all([
        predict(patient),
        getRuleBased(patient),
      ]);

      sessionStorage.setItem("prediction",  JSON.stringify(mlResult));
      sessionStorage.setItem("rule_based",  JSON.stringify(ruleResult));
      navigate("/results");
    } catch (err) {
      toast.error("Analysis failed", {
        description: err instanceof Error ? err.message : "Unknown error",
      });
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-background pt-20 pb-12">
      <div className="max-w-5xl mx-auto px-4 sm:px-6">

        {/* Header */}
        <div className="mb-8">
          <h1 className="text-3xl font-bold text-foreground">Patient Assessment</h1>
          <p className="text-muted-foreground mt-1">
            Enter clinical parameters to generate medication recommendations from the
            130-US Hospitals dataset (101,766 records).
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">

          {/* Clinical Biomarkers */}
          <div className="lg:col-span-2 bg-card rounded-2xl border border-border shadow-card p-6">
            <div className="flex items-center gap-2 mb-6">
              <FlaskConical className="w-5 h-5 text-primary" />
              <h2 className="font-bold text-foreground">Clinical Biomarkers</h2>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-8">
              {SLIDERS.map(({ key, label, icon: Icon, min, max, step, unit, normal }) => (
                <div key={key} className="space-y-3">
                  <div className="flex items-center justify-between">
                    <Label className="flex items-center gap-2 text-sm font-semibold text-foreground">
                      <Icon className="w-4 h-4 text-primary" />
                      {label}
                    </Label>
                    <span className="text-xs bg-muted px-2 py-0.5 rounded-full text-muted-foreground">
                      Normal: {normal}
                    </span>
                  </div>
                  <Slider
                    min={min} max={max} step={step}
                    value={[nums[key]]}
                    onValueChange={([v]) => setNum(key, v)}
                  />
                  <div className="flex items-center justify-between">
                    <span className="text-xs text-muted-foreground">{min}</span>
                    <div className="flex items-center gap-1">
                      <Input
                        type="number"
                        value={nums[key]}
                        onChange={e => setNum(key, parseFloat(e.target.value) || 0)}
                        className="w-20 h-7 text-center text-sm font-bold border-primary/30 focus:border-primary"
                      />
                      <span className="text-xs text-muted-foreground">{unit}</span>
                    </div>
                    <span className="text-xs text-muted-foreground">{max}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Sidebar */}
          <div className="space-y-5">

            {/* Demographics & Settings */}
            <div className="bg-card rounded-2xl border border-border shadow-card p-5 space-y-4">
              <div className="flex items-center gap-2 mb-1">
                <User className="w-5 h-5 text-primary" />
                <h2 className="font-bold text-foreground">Patient Info</h2>
              </div>

              <div className="space-y-2">
                <Label className="text-sm font-semibold">Biological Sex</Label>
                <Select value={gender} onValueChange={setGender}>
                  <SelectTrigger><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="Female">Female</SelectItem>
                    <SelectItem value="Male">Male</SelectItem>
                    <SelectItem value="Unknown">Unknown</SelectItem>
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-2">
                <Label className="text-sm font-semibold">Race / Ethnicity</Label>
                <Select value={race} onValueChange={setRace}>
                  <SelectTrigger><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="Caucasian">Caucasian</SelectItem>
                    <SelectItem value="AfricanAmerican">African American</SelectItem>
                    <SelectItem value="Hispanic">Hispanic</SelectItem>
                    <SelectItem value="Asian">Asian</SelectItem>
                    <SelectItem value="Other">Other</SelectItem>
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-2">
                <Label className="text-sm font-semibold">Currently on Diabetes Meds?</Label>
                <Select value={String(onMeds)} onValueChange={v => setOnMeds(Number(v) as 0 | 1)}>
                  <SelectTrigger><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="1">Yes</SelectItem>
                    <SelectItem value="0">No</SelectItem>
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-2">
                <Label className="text-sm font-semibold">ML Model</Label>
                <Select value={model} onValueChange={v => setModel(v as typeof model)}>
                  <SelectTrigger><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="XGBoost">XGBoost</SelectItem>
                    <SelectItem value="RandomForest">Random Forest</SelectItem>
                    <SelectItem value="SVM">SVM</SelectItem>
                    <SelectItem value="best">Best per Medication</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </div>

            {/* Summary */}
            <div className="bg-card rounded-2xl border border-border shadow-card p-5 space-y-2">
              <h3 className="text-sm font-bold text-foreground flex items-center gap-2">
                <Activity className="w-4 h-4" /> Input Summary
              </h3>
              {SLIDERS.map(({ key, label, unit }) => (
                <div key={key} className="flex justify-between text-xs">
                  <span className="text-muted-foreground">{label}</span>
                  <span className="font-mono font-bold">{nums[key]} {unit}</span>
                </div>
              ))}
              <div className="flex justify-between text-xs pt-1 border-t border-border">
                <span className="text-muted-foreground">Model</span>
                <span className="font-mono font-bold text-primary">{model}</span>
              </div>
            </div>

            {/* Disclaimer */}
            <div className="flex items-start gap-3 bg-primary/5 border border-primary/20 rounded-xl p-4">
              <AlertCircle className="w-5 h-5 text-primary shrink-0 mt-0.5" />
              <p className="text-xs text-foreground/80">
                <strong>Clinical Disclaimer:</strong> AI decision support only.
                All recommendations require physician validation.
              </p>
            </div>

            {/* Submit */}
            <button
              onClick={handleAnalyze}
              disabled={loading}
              className="w-full py-3 rounded-xl font-semibold text-primary-foreground gradient-primary shadow-medical hover:opacity-90 transition-all flex items-center justify-center gap-2 disabled:opacity-60 disabled:cursor-not-allowed"
            >
              {loading ? (
                <>
                  <div className="w-4 h-4 border-2 border-primary-foreground/30 border-t-primary-foreground rounded-full animate-spin" />
                  Analyzing...
                </>
              ) : (
                <>
                  <Pill className="w-4 h-4" />
                  Run ML Analysis
                  <ChevronRight className="w-4 h-4" />
                </>
              )}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
