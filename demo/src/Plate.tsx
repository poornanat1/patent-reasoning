function Figure({ narrow }: { narrow: boolean }) {
  const ticks = Array.from({ length: 72 }, (_, i) => i * 5);
  const [w, h] = narrow ? [900, 820] : [1600, 760];
  const id = narrow ? "n" : "w";
  const font = "'Host Grotesk Variable', sans-serif";
  // The fills run past the viewBox, so a letterboxed plate stays dark edge to edge.
  const sheet = { x: -3000, y: -3000, width: w + 6000, height: h + 6000 };
  return (
    <svg className={`plate ${narrow ? "plate-narrow" : "plate-wide"}`} viewBox={`0 0 ${w} ${h}`}
      preserveAspectRatio="xMidYMid meet" role="img" aria-hidden={narrow || undefined}
      aria-label="A drawing in the style of a patent figure, with reference numerals 101, 102, 103 and 112">
      <defs>
        <filter id={`grain-${id}`} x="0" y="0" width="100%" height="100%">
          <feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="2" seed="7" />
          <feColorMatrix values="0 0 0 0 1  0 0 0 0 1  0 0 0 0 1  0 0 0 0.16 0" />
        </filter>
        <radialGradient id={`glow-${id}`} gradientUnits="userSpaceOnUse" cx={w / 2} cy={narrow ? 410 : 395}
          r={narrow ? 620 : 880}>
          <stop offset="0" stopColor="#3d4a3c" stopOpacity="0.9" />
          <stop offset="0.55" stopColor="#141714" stopOpacity="0.6" />
          <stop offset="1" stopColor="#0b0b0b" stopOpacity="0" />
        </radialGradient>
        <pattern id={`hatch-${id}`} width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <line x1="0" y1="0" x2="0" y2="7" stroke="#e8e6e0" strokeWidth="1" opacity="0.55" />
        </pattern>
      </defs>
      <rect {...sheet} fill="#0b0b0b" />
      <rect {...sheet} fill={`url(#glow-${id})`} />
      <g fill="none" stroke="#e8e6e0" strokeWidth={narrow ? 1.8 : 1.1} strokeLinecap="round">
        <g transform={narrow ? "translate(-350 20)" : undefined}>
        <g className="spin slow" style={{ transformOrigin: "800px 390px" }}>
          <circle cx="800" cy="390" r="300" opacity="0.55" />
          {ticks.map((a) => (
            <line key={a} x1="800" y1={a % 15 === 0 ? 78 : 86} x2="800" y2="96" opacity={a % 15 === 0 ? 0.9 : 0.45}
              transform={`rotate(${a} 800 390)`} />
          ))}
        </g>
        <g className="spin back" style={{ transformOrigin: "800px 390px" }}>
          <circle cx="800" cy="390" r="226" strokeDasharray="2 9" />
          <path d="M800 164 A226 226 0 0 1 1026 390" strokeWidth="2.2" />
          <circle cx="1026" cy="390" r="7" fill="#0b0b0b" />
          <circle cx="800" cy="164" r="7" fill="#0b0b0b" />
        </g>
        <circle cx="800" cy="390" r="150" />
        <path d="M800 240 A150 150 0 0 1 950 390 L800 390 Z" fill={`url(#hatch-${id})`} stroke="none" />
        <circle cx="800" cy="390" r="64" fill="#0b0b0b" />
        <circle cx="800" cy="390" r="64" />
        <circle cx="800" cy="390" r="5" fill="#e8e6e0" />
        <path d="M650 390 H950 M800 240 V540" opacity="0.5" />
        <path d="M588 178 1012 602 M1012 178 588 602" opacity="0.18" />
        </g>
        {/* leaders */}
        {narrow ? (
          <>
            <path d="M502 372 Q640 270 740 172 H772" />
            <path d="M356 336 Q240 250 168 172 H136" />
            <path d="M598 540 Q690 640 750 668 H776" />
            <path d="M250 540 Q200 630 150 668 H124" />
            <path d="M450 474 V736" strokeDasharray="5 6" opacity="0.6" />
          </>
        ) : (
          <>
            <path d="M852 352 Q1010 250 1180 214 H1262" />
            <path d="M706 316 Q560 220 430 196 H338" />
            <path d="M948 520 Q1090 600 1210 610 H1290" />
            <path d="M600 520 Q470 600 380 606 H300" />
            <path d="M800 454 V690" strokeDasharray="5 6" opacity="0.6" />
          </>
        )}
      </g>
      {narrow ? (
        <>
          <g fill="#e8e6e0" fontFamily={font} fontWeight="300" fontSize="46" letterSpacing="1">
            <text x="784" y="187">102</text>
            <text x="124" y="187" textAnchor="end">103</text>
            <text x="788" y="683">112</text>
            <text x="112" y="683" textAnchor="end">101</text>
          </g>
          <g fill="#e8e6e0" fontFamily={font} fontSize="24" letterSpacing="3.4" opacity="0.8">
            <text x="40" y="60">SHEET 1 OF 6</text>
            <text x="860" y="60" textAnchor="end">QWEN3-8B</text>
            <text x="450" y="786" textAnchor="middle">FIG. 1</text>
          </g>
        </>
      ) : (
        <>
          <g fill="#e8e6e0" fontFamily={font} fontWeight="300" fontSize="34" letterSpacing="1">
            <text x="1276" y="225">102</text>
            <text x="262" y="207">103</text>
            <text x="1304" y="621">112</text>
            <text x="226" y="617">101</text>
          </g>
          <g fill="#e8e6e0" fontFamily={font} fontSize="15" letterSpacing="2.4" opacity="0.8">
            <text x="48" y="60">SHEET 1 OF 6</text>
            <text x="1552" y="60" textAnchor="end">QWEN3-8B</text>
            <text x="800" y="722" textAnchor="middle">FIG. 1</text>
            <text x="48" y="722">CLAIM → EVIDENCE → DECISION</text>
            <text x="1552" y="722" textAnchor="end">2,821 HELD-OUT CLAIMS</text>
          </g>
        </>
      )}
      <rect {...sheet} filter={`url(#grain-${id})`} opacity="0.9" />
    </svg>
  );
}

/** The opening plate: a patent-style figure whose reference numerals are the four statutes.
 * Two drawings, one for wide screens and one for narrow ones; CSS shows the one that fits. */
export default function Plate() {
  return (
    <>
      <Figure narrow={false} />
      <Figure narrow />
    </>
  );
}
