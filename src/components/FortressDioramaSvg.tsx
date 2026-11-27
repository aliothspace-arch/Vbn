interface FortressDioramaSvgProps {
  levelIndex: number;
  active: boolean;
  unlocked: boolean;
  className?: string;
}

export function FortressDioramaSvg({
  levelIndex,
  active,
  unlocked,
  className = '',
}: FortressDioramaSvgProps) {
  const id = `fd-${levelIndex}`;
  const isSteel = levelIndex >= 15;
  const isGranite = levelIndex >= 9 && levelIndex < 15;
  const isCrystal = levelIndex >= 4 && levelIndex < 9;

  const primary = !unlocked
    ? '#2b303c'
    : isSteel
      ? active
        ? '#8ea4be'
        : '#5e7086'
      : isGranite
        ? active
          ? '#a9a29a'
          : '#77716a'
        : isCrystal
          ? active
            ? '#7fd9f2'
            : '#4da4bd'
          : active
            ? '#c98e4e'
            : '#8d6237';

  const shadow = !unlocked
    ? '#161922'
    : isSteel
      ? '#262e3a'
      : isGranite
        ? '#383430'
        : isCrystal
          ? '#1e4252'
          : '#3d2817';

  const glowColor = !unlocked
    ? 'rgba(255,255,255,0)'
    : isSteel
      ? '#ff8533'
      : isCrystal
        ? '#7cf0ff'
        : isGranite
          ? '#f7b955'
          : '#ffbe55';

  const stroke = !unlocked
    ? '#3a4150'
    : active
      ? '#fde39d'
      : 'rgba(232, 212, 174, 0.55)';

  // Shape silhouette variant per level architecture
  const variant = levelIndex % 3;

  return (
    <svg
      viewBox="0 0 180 100"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <defs>
        <radialGradient id={`${id}-aura`} cx="50%" cy="62%" r="50%">
          <stop offset="0%" stopColor={glowColor} stopOpacity={active ? 0.36 : 0.14} />
          <stop offset="100%" stopColor={glowColor} stopOpacity="0" />
        </radialGradient>
        <linearGradient id={`${id}-body`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={primary} stopOpacity={unlocked ? 0.95 : 0.6} />
          <stop offset="100%" stopColor={shadow} stopOpacity={unlocked ? 0.98 : 0.75} />
        </linearGradient>
      </defs>

      {/* Ambient horizon glow behind fortress */}
      <ellipse cx="90" cy="64" rx="74" ry="34" fill={`url(#${id}-aura)`} />

      {/* Ground plinth line */}
      <path
        d="M16 88H164"
        stroke={stroke}
        strokeOpacity={unlocked ? 0.45 : 0.2}
        strokeWidth="1.2"
        strokeLinecap="round"
      />
      <path
        d="M34 91H146"
        stroke={stroke}
        strokeOpacity={unlocked ? 0.2 : 0.1}
        strokeWidth="1"
        strokeLinecap="round"
      />

      {/* Era-specific architectural silhouette */}
      {levelIndex <= 2 && variant === 0 && (
        // 1: Choza del Leñador — Alpine log cabin & timber stack
        <g stroke={stroke} strokeWidth="1.35" strokeLinejoin="round">
          <rect x="44" y="54" width="64" height="34" fill={`url(#${id}-body)`} />
          <path d="M36 56L76 28L116 56H36Z" fill={`url(#${id}-body)`} />
          <rect x="68" y="66" width="16" height="22" fill={shadow} />
          <rect x="52" y="61" width="9" height="9" fill={unlocked ? glowColor : shadow} fillOpacity={unlocked ? 0.85 : 1} />
          <rect x="91" y="61" width="9" height="9" fill={unlocked ? glowColor : shadow} fillOpacity={unlocked ? 0.85 : 1} />
          <circle cx="126" cy="82" r="5.5" fill={`url(#${id}-body)`} />
          <circle cx="137" cy="82" r="5.5" fill={`url(#${id}-body)`} />
          <circle cx="131.5" cy="72.5" r="5.5" fill={`url(#${id}-body)`} />
        </g>
      )}

      {levelIndex <= 2 && variant === 1 && (
        // 2: Trinchera de Estacas — Wide spiked palisade + two flanking sheds
        <g stroke={stroke} strokeWidth="1.35" strokeLinejoin="round">
          <path d="M34 88V58L40 48L46 58V88H34Z" fill={`url(#${id}-body)`} />
          <path d="M48 88V54L54 44L60 54V88H48Z" fill={`url(#${id}-body)`} />
          <rect x="62" y="64" width="56" height="24" fill={`url(#${id}-body)`} />
          <path d="M58 64L90 48L122 64H58Z" fill={`url(#${id}-body)`} />
          <path d="M120 88V54L126 44L132 54V88H120Z" fill={`url(#${id}-body)`} />
          <path d="M134 88V58L140 48L146 58V88H134Z" fill={`url(#${id}-body)`} />
          <rect x="83" y="70" width="14" height="18" fill={unlocked ? glowColor : shadow} fillOpacity={unlocked ? 0.65 : 1} />
        </g>
      )}

      {levelIndex <= 2 && variant === 2 && (
        // 3: Pasarela del Aserradero — Forward trestle + rear tower linked by beam bridge
        <g stroke={stroke} strokeWidth="1.35" strokeLinejoin="round">
          <rect x="34" y="60" width="32" height="28" fill={`url(#${id}-body)`} />
          <rect x="108" y="36" width="36" height="52" fill={`url(#${id}-body)`} />
          <path d="M102 38L126 18L150 38H102Z" fill={`url(#${id}-body)`} />
          <rect x="52" y="52" width="68" height="7" fill={`url(#${id}-body)`} />
          <path d="M66 59L86 88M108 59L88 88" stroke={stroke} strokeWidth="1.4" />
          <rect x="120" y="48" width="12" height="14" fill={unlocked ? glowColor : shadow} fillOpacity={unlocked ? 0.8 : 1} />
        </g>
      )}

      {levelIndex >= 3 && levelIndex <= 5 && variant === 0 && (
        // 4: Atalaya del Carpintero — Slender 3-tier timber watchtower
        <g stroke={stroke} strokeWidth="1.35" strokeLinejoin="round">
          <path d="M66 88L72 58H108L114 88H66Z" fill={`url(#${id}-body)`} />
          <rect x="70" y="38" width="40" height="20" fill={`url(#${id}-body)`} />
          <path d="M63 38L90 15L117 38H63Z" fill={`url(#${id}-body)`} />
          <path d="M74 88L106 58M106 88L74 58" strokeOpacity="0.6" />
          <rect x="84" y="43" width="12" height="11" fill={unlocked ? glowColor : shadow} fillOpacity={unlocked ? 0.9 : 1} />
        </g>
      )}

      {levelIndex >= 3 && levelIndex <= 5 && variant === 1 && (
        // 5: Invernadero del Prado — Crystal glasshouse nave
        <g stroke={stroke} strokeWidth="1.35" strokeLinejoin="round">
          <path d="M40 88V48C40 34 62 22 90 22C118 22 140 34 140 48V88H40Z" fill={`url(#${id}-body)`} fillOpacity="0.72" />
          <path d="M62 88V36C62 29 74 22 90 22C106 22 118 29 118 36V88" strokeOpacity="0.8" />
          <path d="M40 54H140M40 70H140M90 22V88" strokeOpacity="0.55" />
          <polygon points="90,34 102,52 90,68 78,52" fill={unlocked ? glowColor : shadow} fillOpacity={unlocked ? 0.55 : 0.8} />
        </g>
      )}

      {levelIndex >= 3 && levelIndex <= 5 && variant === 2 && (
        // 6: Pérgola de los Faroles — Twin oak columns + elevated crystal bridge
        <g stroke={stroke} strokeWidth="1.35" strokeLinejoin="round">
          <rect x="40" y="42" width="22" height="46" fill={`url(#${id}-body)`} />
          <rect x="118" y="42" width="22" height="46" fill={`url(#${id}-body)`} />
          <rect x="34" y="34" width="112" height="11" fill={`url(#${id}-body)`} />
          <polygon points="90,14 106,34 74,34" fill={unlocked ? glowColor : shadow} fillOpacity={unlocked ? 0.72 : 0.8} />
          <circle cx="51" cy="54" r="4" fill={unlocked ? glowColor : shadow} />
          <circle cx="129" cy="54" r="4" fill={unlocked ? glowColor : shadow} />
        </g>
      )}

      {levelIndex >= 6 && levelIndex <= 8 && variant === 0 && (
        // 7: Pirámide de Cristal — Stepped 3-terrace crystal pyramid
        <g stroke={stroke} strokeWidth="1.35" strokeLinejoin="round">
          <polygon points="28,88 152,88 136,68 44,68" fill={`url(#${id}-body)`} />
          <polygon points="48,68 132,68 118,48 62,48" fill={`url(#${id}-body)`} />
          <polygon points="66,48 114,48 90,18" fill={`url(#${id}-body)`} />
          <polygon points="90,26 101,48 90,64 79,48" fill={unlocked ? glowColor : shadow} fillOpacity={unlocked ? 0.65 : 0.8} />
        </g>
      )}

      {levelIndex >= 6 && levelIndex <= 8 && variant === 1 && (
        // 8: Claustro en Herradura — U-shaped glazed cloister wings
        <g stroke={stroke} strokeWidth="1.35" strokeLinejoin="round">
          <rect x="30" y="40" width="26" height="48" fill={`url(#${id}-body)`} />
          <rect x="124" y="40" width="26" height="48" fill={`url(#${id}-body)`} />
          <rect x="56" y="60" width="68" height="28" fill={`url(#${id}-body)`} />
          <path d="M68 88V70C68 64 78 64 78 70V88M85 88V70C85 64 95 64 95 70V88M102 88V70C102 64 112 64 112 70V88" fill={shadow} />
          <path d="M26 40L43 24L60 40M120 40L137 24L154 40" fill={`url(#${id}-body)`} />
        </g>
      )}

      {levelIndex >= 6 && levelIndex <= 8 && variant === 2 && (
        // 9: Pórtico de Sillería — Romanesque stone arch gate
        <g stroke={stroke} strokeWidth="1.35" strokeLinejoin="round">
          <path d="M36 88V36H50V26H64V36H116V26H130V36H144V88H106V58C106 47 74 47 74 58V88H36Z" fill={`url(#${id}-body)`} />
          <rect x="84" y="66" width="12" height="22" fill={unlocked ? glowColor : shadow} fillOpacity={unlocked ? 0.45 : 0.9} />
        </g>
      )}

      {levelIndex >= 9 && levelIndex <= 11 && variant === 0 && (
        // 10: Acueducto del Desfiladero — Monumental 4-arch stone aqueduct
        <g stroke={stroke} strokeWidth="1.35" strokeLinejoin="round">
          <path
            d="M22 88V32H158V88H138V56C138 48 124 48 124 56V88H107V56C107 48 93 48 93 56V88H76V56C76 48 62 48 62 56V88H45V56C45 48 31 48 31 56V88H22Z"
            fill={`url(#${id}-body)`}
          />
          <path d="M22 32H158M22 40H158" strokeOpacity="0.6" />
          <circle cx="38" cy="27" r="2.5" fill={unlocked ? glowColor : shadow} />
          <circle cx="90" cy="27" r="2.5" fill={unlocked ? glowColor : shadow} />
          <circle cx="142" cy="27" r="2.5" fill={unlocked ? glowColor : shadow} />
        </g>
      )}

      {levelIndex >= 9 && levelIndex <= 11 && variant === 1 && (
        // 11: Bastión Asimétrico en L — Heavy left keep + right timber corral
        <g stroke={stroke} strokeWidth="1.35" strokeLinejoin="round">
          <path d="M32 88V24H44V16H56V24H68V16H80V24H88V88H32Z" fill={`url(#${id}-body)`} />
          <rect x="88" y="60" width="60" height="28" fill={`url(#${id}-body)`} />
          <rect x="52" y="38" width="16" height="22" rx="8" fill={unlocked ? glowColor : shadow} fillOpacity={unlocked ? 0.72 : 1} />
          <path d="M98 88V68M118 88V68M138 88V68" strokeOpacity="0.55" />
        </g>
      )}

      {levelIndex >= 9 && levelIndex <= 11 && variant === 2 && (
        // 12: Fortaleza en Cascada — 3 ascending terraces up to keep
        <g stroke={stroke} strokeWidth="1.35" strokeLinejoin="round">
          <rect x="26" y="66" width="38" height="22" fill={`url(#${id}-body)`} />
          <rect x="64" y="48" width="42" height="40" fill={`url(#${id}-body)`} />
          <path d="M106 88V24H118V16H130V24H142V16H152V88H106Z" fill={`url(#${id}-body)`} />
          <rect x="122" y="36" width="14" height="18" fill={unlocked ? glowColor : shadow} fillOpacity={unlocked ? 0.78 : 1} />
        </g>
      )}

      {levelIndex >= 12 && levelIndex <= 14 && variant === 0 && (
        // 13: Abadía de las Tres Agujas — Cathedral nave + asymmetric spires
        <g stroke={stroke} strokeWidth="1.35" strokeLinejoin="round">
          <path d="M40 88V44L52 18L64 44V88H40Z" fill={`url(#${id}-body)`} />
          <path d="M70 88V36L90 12L110 36V88H70Z" fill={`url(#${id}-body)`} />
          <path d="M116 88V50L128 24L140 50V88H116Z" fill={`url(#${id}-body)`} />
          <circle cx="90" cy="48" r="8" fill={unlocked ? glowColor : shadow} fillOpacity={unlocked ? 0.78 : 1} />
        </g>
      )}

      {levelIndex >= 12 && levelIndex <= 14 && variant === 1 && (
        // 14: Doble Muralla y Foso — Forward barbican + moat gap + rear citadel
        <g stroke={stroke} strokeWidth="1.35" strokeLinejoin="round">
          <path d="M26 88V50H38V42H50V50H62V88H26Z" fill={`url(#${id}-body)`} />
          <path d="M90 88V26H104V16H118V26H132V16H146V88H90Z" fill={`url(#${id}-body)`} />
          <path d="M62 88H90" stroke={unlocked ? '#67d8ff' : stroke} strokeWidth="2.2" />
          <rect x="110" y="42" width="16" height="22" fill={unlocked ? glowColor : shadow} fillOpacity={unlocked ? 0.72 : 1} />
        </g>
      )}

      {levelIndex >= 12 && levelIndex <= 14 && variant === 2 && (
        // 15: Búnker de Vigas de Hierro — Armored iron casemate roof
        <g stroke={stroke} strokeWidth="1.35" strokeLinejoin="round">
          <polygon points="28,88 38,44 142,44 152,88" fill={`url(#${id}-body)`} />
          <rect x="34" y="34" width="112" height="12" fill={`url(#${id}-body)`} />
          <rect x="54" y="54" width="72" height="10" fill={unlocked ? glowColor : shadow} fillOpacity={unlocked ? 0.85 : 1} />
          <circle cx="44" cy="40" r="1.5" fill={stroke} />
          <circle cx="90" cy="40" r="1.5" fill={stroke} />
          <circle cx="136" cy="40" r="1.5" fill={stroke} />
        </g>
      )}

      {levelIndex >= 15 && variant === 0 && (
        // 16: Puente Colgante Blindado — Twin steel pylons + suspended central keep
        <g stroke={stroke} strokeWidth="1.35" strokeLinejoin="round">
          <path d="M36 88V22L48 14L60 22V88H36Z" fill={`url(#${id}-body)`} />
          <path d="M120 88V22L132 14L144 22V88H120Z" fill={`url(#${id}-body)`} />
          <rect x="66" y="42" width="48" height="24" fill={`url(#${id}-body)`} />
          <path d="M48 20Q90 50 132 20" stroke={stroke} strokeWidth="1.3" fill="none" />
          <rect x="82" y="49" width="16" height="10" fill={unlocked ? glowColor : shadow} fillOpacity={unlocked ? 0.9 : 1} />
        </g>
      )}

      {levelIndex >= 15 && variant === 1 && (
        // 17: Zigurat de Acero y Granito — 4-tier armored mega-ziggurat
        <g stroke={stroke} strokeWidth="1.35" strokeLinejoin="round">
          <rect x="26" y="72" width="128" height="16" fill={`url(#${id}-body)`} />
          <rect x="40" y="56" width="100" height="16" fill={`url(#${id}-body)`} />
          <rect x="54" y="40" width="72" height="16" fill={`url(#${id}-body)`} />
          <rect x="70" y="22" width="40" height="18" fill={`url(#${id}-body)`} />
          <rect x="84" y="27" width="12" height="10" fill={unlocked ? glowColor : shadow} fillOpacity={unlocked ? 0.92 : 1} />
        </g>
      )}

      {levelIndex >= 15 && variant === 2 && (
        // 18: Gran Ciudadela Imperial — Triple-ring grand citadel
        <g stroke={stroke} strokeWidth="1.35" strokeLinejoin="round">
          <path d="M22 88V52H38V44H50V88H22Z" fill={`url(#${id}-body)`} />
          <path d="M130 88V44H142V52H158V88H130Z" fill={`url(#${id}-body)`} />
          <path d="M50 88V36H64V24H78V12L90 4L102 12V24H116V36H130V88H50Z" fill={`url(#${id}-body)`} />
          <path d="M78 88V62C78 52 102 52 102 62V88H78Z" fill={unlocked ? glowColor : shadow} fillOpacity={unlocked ? 0.72 : 1} />
          <rect x="85" y="26" width="10" height="16" fill={unlocked ? glowColor : shadow} fillOpacity={unlocked ? 0.92 : 1} />
        </g>
      )}
    </svg>
  );
}
