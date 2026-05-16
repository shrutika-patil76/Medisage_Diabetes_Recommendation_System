import { Pill, CheckCircle, AlertTriangle, Info } from "lucide-react";

interface MedicationCardProps {
  name: string;
  class: string;
  mechanism: string;
  indication: string;
  confidence: number;
  priority: "first-line" | "second-line" | "adjunct";
  considerations: string[];
}

const priorityConfig = {
  "first-line": {
    label: "First-Line Therapy",
    className: "risk-low",
    icon: CheckCircle,
  },
  "second-line": {
    label: "Second-Line Option",
    className: "risk-moderate",
    icon: AlertTriangle,
  },
  adjunct: {
    label: "Adjunct Therapy",
    className: "",
    icon: Info,
  },
};

export default function MedicationCard(props: MedicationCardProps) {
  const cfg = priorityConfig[props.priority];
  const Icon = cfg.icon;

  return (
    <div className="bg-card rounded-xl border border-border shadow-card p-5 space-y-4 hover:shadow-medical transition-shadow duration-200">
      {/* Header */}
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-start gap-3">
          <div className="w-10 h-10 rounded-xl gradient-primary flex items-center justify-center shrink-0 shadow-medical">
            <Pill className="w-5 h-5 text-primary-foreground" />
          </div>
          <div>
            <h3 className="font-bold text-foreground text-base">{props.name}</h3>
            <p className="text-xs text-muted-foreground font-medium">{props.class}</p>
          </div>
        </div>
        <span className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold ${cfg.className || "bg-secondary text-secondary-foreground border border-border"}`}>
          <Icon className="w-3 h-3" />
          {cfg.label}
        </span>
      </div>

      {/* Confidence bar */}
      <div className="space-y-1.5">
        <div className="flex justify-between text-xs">
          <span className="text-muted-foreground font-medium">Recommendation Confidence</span>
          <span className="font-bold text-primary">{props.confidence}%</span>
        </div>
        <div className="h-2 bg-muted rounded-full overflow-hidden">
          <div
            className="h-full rounded-full gradient-primary transition-all duration-700"
            style={{ width: `${props.confidence}%` }}
          />
        </div>
      </div>

      {/* Mechanism */}
      <div className="bg-muted/50 rounded-lg p-3">
        <p className="text-xs font-semibold text-foreground mb-1">Mechanism of Action</p>
        <p className="text-xs text-muted-foreground leading-relaxed">{props.mechanism}</p>
      </div>

      {/* Indication */}
      <div>
        <p className="text-xs font-semibold text-foreground mb-1">Clinical Indication</p>
        <p className="text-xs text-muted-foreground leading-relaxed">{props.indication}</p>
      </div>

      {/* Considerations */}
      <div>
        <p className="text-xs font-semibold text-foreground mb-2">Key Considerations</p>
        <ul className="space-y-1">
          {props.considerations.map((c, i) => (
            <li key={i} className="flex items-start gap-2 text-xs text-muted-foreground">
              <span className="mt-1 w-1.5 h-1.5 rounded-full bg-primary shrink-0" />
              {c}
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
