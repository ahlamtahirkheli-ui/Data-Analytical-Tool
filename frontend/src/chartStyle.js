// Shared chart colours and tooltip style, so every chart looks the same in light and dark mode.
export const AXIS = "#8a94a3";
export const GRID = "rgba(138,148,163,0.3)";
export const COLOURS = ["#1f77b4", "#e07b00", "#2ca02c", "#d62728", "#9467bd", "#8c564b"];

export const TOOLTIP = {
  contentStyle: { background: "var(--card)", border: "1px solid var(--line)", borderRadius: 8, color: "var(--text)" },
  labelStyle: { color: "var(--text)", fontWeight: 600 },
  itemStyle: { color: "var(--text)" },
};
export const BAR_CURSOR = { fill: "rgba(138,148,163,0.15)" };
export const LINE_CURSOR = { stroke: "rgba(138,148,163,0.6)" };