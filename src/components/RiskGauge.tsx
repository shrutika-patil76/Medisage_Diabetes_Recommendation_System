interface RiskGaugeProps {
  score: number; // 0-100
  level: "low" | "moderate" | "high";
}

const levelConfig = {
  low: {
    label: "Low Risk",
    color: "hsl(145, 55%, 38%)",
    bg: "hsl(145, 55%, 94%)",
    border: "hsl(145, 55%, 38%)",
    description: "Lifestyle modifications recommended",
  },
  moderate: {
    label: "Moderate Risk",
    color: "hsl(38, 90%, 48%)",
    bg: "hsl(38, 90%, 94%)",
    border: "hsl(38, 90%, 48%)",
    description: "Oral hypoglycemic agents indicated",
  },
  high: {
    label: "High Risk",
    color: "hsl(5, 75%, 52%)",
    bg: "hsl(5, 75%, 95%)",
    border: "hsl(5, 75%, 52%)",
    description: "Insulin therapy may be required",
  },
};

export default function RiskGauge({ score, level }: RiskGaugeProps) {
  const cfg = levelConfig[level];
  const circumference = 2 * Math.PI * 54;
  const dashOffset = circumference - (circumference * score) / 100;

  return (
    <div className="flex flex-col items-center gap-4">
      <div className="relative w-36 h-36">
        <svg viewBox="0 0 120 120" className="w-full h-full -rotate-90">
          {/* Background track */}
          <circle
            cx="60"
            cy="60"
            r="54"
            fill="none"
            stroke="hsl(210, 25%, 90%)"
            strokeWidth="10"
            strokeLinecap="round"
          />
          {/* Progress arc */}
          <circle
            cx="60"
            cy="60"
            r="54"
            fill="none"
            stroke={cfg.color}
            strokeWidth="10"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={dashOffset}
            style={{ transition: "stroke-dashoffset 1s ease-in-out" }}
          />
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center">
          <span className="text-3xl font-bold text-foreground">{score}</span>
          <span className="text-xs text-muted-foreground font-medium">Risk Score</span>
        </div>
      </div>
      <div
        className="px-4 py-2 rounded-xl text-sm font-semibold text-center border"
        style={{ background: cfg.bg, color: cfg.color, borderColor: cfg.border }}
      >
        <div>{cfg.label}</div>
        <div className="text-xs font-normal mt-0.5 opacity-80">{cfg.description}</div>
      </div>
    </div>
  );
}
