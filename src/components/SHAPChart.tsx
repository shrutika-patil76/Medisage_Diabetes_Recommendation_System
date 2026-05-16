interface SHAPFeature {
  name: string;
  value: number;   // SHAP contribution -1 to 1
  rawValue: string;
}

interface SHAPChartProps {
  features: SHAPFeature[];
}

export default function SHAPChart({ features }: SHAPChartProps) {
  const maxAbs = Math.max(...features.map((f) => Math.abs(f.value)));

  return (
    <div className="space-y-3">
      {features.map((f) => {
        const pct = (Math.abs(f.value) / maxAbs) * 100;
        const positive = f.value > 0;
        return (
          <div key={f.name} className="flex items-center gap-3">
            <span className="w-28 text-xs font-medium text-muted-foreground text-right shrink-0">
              {f.name}
            </span>
            <div className="flex-1 flex items-center gap-2">
              {/* Negative side */}
              <div className="flex-1 flex justify-end">
                {!positive && (
                  <div
                    className="h-5 rounded-l-md"
                    style={{
                      width: `${pct}%`,
                      background: "hsl(209, 78%, 45%)",
                      opacity: 0.85,
                    }}
                  />
                )}
              </div>
              {/* Center axis */}
              <div className="w-px h-6 bg-border" />
              {/* Positive side */}
              <div className="flex-1">
                {positive && (
                  <div
                    className="h-5 rounded-r-md"
                    style={{
                      width: `${pct}%`,
                      background: "hsl(5, 75%, 52%)",
                      opacity: 0.85,
                    }}
                  />
                )}
              </div>
            </div>
            <span className="w-16 text-xs font-mono text-foreground shrink-0">
              {f.rawValue}
            </span>
            <span
              className="w-12 text-xs font-mono text-right shrink-0"
              style={{ color: positive ? "hsl(5, 75%, 52%)" : "hsl(209, 78%, 45%)" }}
            >
              {positive ? "+" : ""}{f.value.toFixed(2)}
            </span>
          </div>
        );
      })}
      <div className="flex items-center justify-center gap-8 pt-2 border-t border-border">
        <div className="flex items-center gap-2">
          <div className="w-3 h-3 rounded-sm" style={{ background: "hsl(5, 75%, 52%)" }} />
          <span className="text-xs text-muted-foreground">Increases Risk</span>
        </div>
        <div className="flex items-center gap-2">
          <div className="w-3 h-3 rounded-sm" style={{ background: "hsl(209, 78%, 45%)" }} />
          <span className="text-xs text-muted-foreground">Decreases Risk</span>
        </div>
      </div>
    </div>
  );
}
