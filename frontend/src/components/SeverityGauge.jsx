import { gradeColor } from "../gradeColors";

// A 180-degree arc gauge with 5 ticks (KL 0-4). The needle rotation and
// active tick are driven by the predicted class index. This is the
// signature visual: it reads like a clinical dial, not a generic bar chart.
export default function SeverityGauge({ gradeIdx, confidence }) {
  const totalTicks = 5;
  const arcStart = -90;
  const arcEnd = 90;
  const angleFor = (i) => arcStart + (i / (totalTicks - 1)) * (arcEnd - arcStart);
  const needleAngle = angleFor(gradeIdx);

  const cx = 130;
  const cy = 130;
  const r = 100;

  const polar = (angleDeg, radius) => {
    const rad = ((angleDeg - 90) * Math.PI) / 180;
    return [cx + radius * Math.cos(rad), cy + radius * Math.sin(rad)];
  };

  const [nx, ny] = polar(needleAngle, r - 18);

  return (
    <svg viewBox="0 0 260 200" width="100%" height="auto">
      {/* base arc */}
      <path
        d={`M ${polar(-90, r).join(",")} A ${r} ${r} 0 0 1 ${polar(90, r).join(",")}`}
        fill="none"
        stroke="#2a313d"
        strokeWidth="10"
        strokeLinecap="round"
      />
      {/* colored segments */}
      {Array.from({ length: totalTicks - 1 }).map((_, i) => {
        const a1 = angleFor(i);
        const a2 = angleFor(i + 1);
        return (
          <path
            key={i}
            d={`M ${polar(a1, r).join(",")} A ${r} ${r} 0 0 1 ${polar(a2, r).join(",")}`}
            fill="none"
            stroke={gradeColor(i)}
            strokeWidth="10"
            strokeLinecap="butt"
            opacity={i <= gradeIdx - 1 || (gradeIdx === 0 && i === 0) ? 0.25 : 0.9}
          />
        );
      })}
      {/* ticks + labels */}
      {Array.from({ length: totalTicks }).map((_, i) => {
        const [tx, ty] = polar(angleFor(i), r + 20);
        return (
          <text
            key={i}
            x={tx}
            y={ty}
            fontFamily="IBM Plex Mono, monospace"
            fontSize="11"
            fill={i === gradeIdx ? gradeColor(gradeIdx) : "#a9a49a"}
            textAnchor="middle"
            fontWeight={i === gradeIdx ? 700 : 400}
          >
            {i}
          </text>
        );
      })}
      {/* needle */}
      <line x1={cx} y1={cy} x2={nx} y2={ny} stroke={gradeColor(gradeIdx)} strokeWidth="3" strokeLinecap="round" />
      <circle cx={cx} cy={cy} r="6" fill={gradeColor(gradeIdx)} />
      {/* center readout */}
      <text x={cx} y={cy + 38} textAnchor="middle" fontFamily="Space Grotesk, sans-serif" fontSize="22" fontWeight="700" fill="#f1ede4">
        KL {gradeIdx}
      </text>
      <text x={cx} y={cy + 60} textAnchor="middle" fontFamily="IBM Plex Mono, monospace" fontSize="11" fill="#a9a49a">
        {(confidence * 100).toFixed(1)}% confidence
      </text>
    </svg>
  );
}
