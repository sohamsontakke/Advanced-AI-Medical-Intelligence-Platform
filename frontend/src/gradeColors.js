// Severity gradient: teal (healthy) -> amber -> rust -> crimson (severe)
// Used consistently across the gauge, confidence bars, and history pills so
// color always encodes the same clinical meaning.
export const GRADE_COLORS = ["#2f8f86", "#4f9e6a", "#d9a441", "#c1512f", "#9c3448"];

export function gradeColor(idx) {
  return GRADE_COLORS[idx] ?? "#a9a49a";
}
