import type { BirdType } from '../game/types';

export function BirdPortraitSvg({
  type,
  size = 34,
}: {
  type: BirdType;
  size?: number;
}) {
  if (type === 'yellow') {
    // Lobo ("Colmillo Ártico")
    return (
      <svg width={size} height={size} viewBox="0 0 36 36" fill="none" aria-hidden="true">
        <path
          d="M8 15L6 4L14.5 10.5L18 9.5L21.5 10.5L30 4L28 15L31 22L24 30.5H12L5 22L8 15Z"
          fill="#8E9EAB"
          stroke="#1E2730"
          strokeWidth="2"
          strokeLinejoin="round"
        />
        <path d="M8.5 7.5L13 11L9.5 13.5Z" fill="#D5DFE8" />
        <path d="M27.5 7.5L23 11L26.5 13.5Z" fill="#D5DFE8" />
        <path d="M9 21L13.5 18.5L18 22L22.5 18.5L27 21L23 29.5H13Z" fill="#EDF3F7" />
        <circle cx="13.8" cy="17.5" r="2.2" fill="#D8F8FF" stroke="#182028" strokeWidth="1.1" />
        <circle cx="22.2" cy="17.5" r="2.2" fill="#D8F8FF" stroke="#182028" strokeWidth="1.1" />
        <circle cx="14.2" cy="17.5" r="1.05" fill="#131B24" />
        <circle cx="21.8" cy="17.5" r="1.05" fill="#131B24" />
        <path d="M10.5 14L16.5 16M25.5 14L19.5 16" stroke="#22303D" strokeWidth="2.1" strokeLinecap="round" />
        <path d="M15.5 22.5H20.5L18 25.5Z" fill="#1A2028" />
      </svg>
    );
  }

  if (type === 'black') {
    // Hipopótamo ("Ariete del Río")
    return (
      <svg width={size} height={size} viewBox="0 0 36 36" fill="none" aria-hidden="true">
        <circle cx="9.5" cy="9.5" r="3.4" fill="#635D73" stroke="#1D1924" strokeWidth="1.8" />
        <circle cx="26.5" cy="9.5" r="3.4" fill="#635D73" stroke="#1D1924" strokeWidth="1.8" />
        <circle cx="18" cy="17.5" r="10.5" fill="#5D576D" stroke="#1A1621" strokeWidth="2" />
        <ellipse cx="18" cy="24.5" rx="11.5" ry="7.2" fill="#7D738E" stroke="#1A1621" strokeWidth="2" />
        <circle cx="13.2" cy="22.5" r="1.5" fill="#2A2233" />
        <circle cx="22.8" cy="22.5" r="1.5" fill="#2A2233" />
        <path d="M10.5 28.5L12 24.5L13.8 28.5Z" fill="#FFFDF4" stroke="#221C29" strokeWidth="0.9" />
        <path d="M25.5 28.5L24 24.5L22.2 28.5Z" fill="#FFFDF4" stroke="#221C29" strokeWidth="0.9" />
        <circle cx="13.5" cy="15" r="2.2" fill="#FFFDF7" stroke="#1A1621" strokeWidth="1.1" />
        <circle cx="22.5" cy="15" r="2.2" fill="#FFFDF7" stroke="#1A1621" strokeWidth="1.1" />
        <circle cx="14" cy="15" r="1.1" fill="#17131E" />
        <circle cx="22" cy="15" r="1.1" fill="#17131E" />
        <path d="M10 12.2L16.5 13.8M26 12.2L19.5 13.8" stroke="#1A1621" strokeWidth="2.1" strokeLinecap="round" />
      </svg>
    );
  }

  if (type === 'zeus') {
    // Zeus ("Dios del Trueno")
    return (
      <svg width={size} height={size} viewBox="0 0 36 36" fill="none" aria-hidden="true">
        <path
          d="M27.5 4.5L23.5 11.5H27L24 17.5L31.5 9.5H27.5L30.5 4.5Z"
          fill="#67E8F9"
          stroke="#0F4C6E"
          strokeWidth="1.1"
          strokeLinejoin="round"
        />
        <path
          d="M8.5 11C10 6.5 26 6.5 27.5 11"
          stroke="#E5B73B"
          strokeWidth="2.6"
          strokeLinecap="round"
        />
        <circle cx="18" cy="17.5" r="9.5" fill="#E3B391" stroke="#36241B" strokeWidth="1.9" />
        <path
          d="M9.5 19.5C9.5 27.5 14 32 18 32.5C22 32 26.5 27.5 26.5 19.5C23.5 21.5 12.5 21.5 9.5 19.5Z"
          fill="#F4F7FC"
          stroke="#4E5B6B"
          strokeWidth="1.6"
          strokeLinejoin="round"
        />
        <path d="M11 13.5C13.5 12 16 12.8 17.5 14M25 13.5C22.5 12 20 12.8 18.5 14" stroke="#F8FAFC" strokeWidth="2.3" strokeLinecap="round" />
        <circle cx="14.2" cy="16.5" r="1.8" fill="#78F0FF" stroke="#1E3A5F" strokeWidth="1" />
        <circle cx="21.8" cy="16.5" r="1.8" fill="#78F0FF" stroke="#1E3A5F" strokeWidth="1" />
        <path d="M14.5 21.5C16.5 20 19.5 20 21.5 21.5" stroke="#CBD5E1" strokeWidth="1.8" strokeLinecap="round" />
      </svg>
    );
  }

  if (type === 'specter') {
    // Espectro ("Aparición Etérea")
    return (
      <svg width={size} height={size} viewBox="0 0 36 36" fill="none" aria-hidden="true">
        <circle cx="6.5" cy="13" r="2.1" fill="#5EFCE8" opacity="0.9" />
        <circle cx="29.5" cy="14" r="1.9" fill="#A78BFA" opacity="0.9" />
        <path
          d="M18 4.5C25.5 4.5 29.5 10.5 29 19.5L30.5 29.5L25 26L21.5 31.5L18 26.5L14.5 31.5L11 26L5.5 29.5L7 19.5C6.5 10.5 10.5 4.5 18 4.5Z"
          fill="#224354"
          stroke="#4CF4DC"
          strokeWidth="1.9"
          strokeLinejoin="round"
        />
        <ellipse cx="18" cy="16.5" rx="6.8" ry="6.2" fill="#0B131D" />
        <ellipse cx="15" cy="16.2" rx="2.1" ry="1.4" fill="#68FFF0" />
        <ellipse cx="21" cy="16.2" rx="2.1" ry="1.4" fill="#68FFF0" />
        <path d="M14 21.5L18 23.2L22 21.5" stroke="#4CF4DC" strokeWidth="1.4" strokeLinecap="round" />
      </svg>
    );
  }

  // Cocodrilo ("Colmillo Acorazado", type === 'red')
  return (
    <svg width={size} height={size} viewBox="0 0 36 36" fill="none" aria-hidden="true">
      <path d="M12 8L15 4.5L18 7.5L21 4.5L24 8" fill="#2A5828" stroke="#122B14" strokeWidth="1.5" strokeLinejoin="round" />
      <rect x="6" y="8" width="24" height="21" rx="9" fill="#3E763B" stroke="#132914" strokeWidth="2" />
      <ellipse cx="18" cy="23.5" rx="11" ry="6.5" fill="#59944F" stroke="#132914" strokeWidth="1.8" />
      <path d="M10.5 27.5L12 24L13.5 27.5M16.5 28L18 24.5L19.5 28M22.5 27.5L24 24L25.5 27.5" stroke="#FFFDF2" strokeWidth="1.5" strokeLinejoin="round" />
      <circle cx="13.5" cy="14.5" r="2.6" fill="#FCE65D" stroke="#132914" strokeWidth="1.2" />
      <circle cx="22.5" cy="14.5" r="2.6" fill="#FCE65D" stroke="#132914" strokeWidth="1.2" />
      <rect x="13.1" y="13" width="0.9" height="3.1" rx="0.4" fill="#101810" />
      <rect x="22" y="13" width="0.9" height="3.1" rx="0.4" fill="#101810" />
      <path d="M9.5 11.5L16.5 13M26.5 11.5L19.5 13" stroke="#132914" strokeWidth="2.1" strokeLinecap="round" />
    </svg>
  );
}

export function PigSocketSvg({ alive }: { alive: boolean }) {
  return (
    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <circle
        cx="12"
        cy="12.5"
        r="9"
        fill={alive ? '#67C43E' : 'rgba(255,255,255,0.08)'}
        stroke={alive ? '#1E3F12' : 'rgba(255,255,255,0.24)'}
        strokeWidth="1.8"
      />
      {alive ? (
        <>
          <ellipse cx="12" cy="14" rx="4.2" ry="3" fill="#8AE05E" stroke="#1E3F12" strokeWidth="1.1" />
          <circle cx="10.4" cy="14" r="0.9" fill="#1E3F12" />
          <circle cx="13.6" cy="14" r="0.9" fill="#1E3F12" />
          <circle cx="8" cy="10.5" r="1.6" fill="#FFFFFF" />
          <circle cx="16" cy="10.5" r="1.6" fill="#FFFFFF" />
          <circle cx="8.2" cy="10.5" r="0.7" fill="#151515" />
          <circle cx="15.8" cy="10.5" r="0.7" fill="#151515" />
        </>
      ) : (
        <path d="M8.5 9.5L15.5 15.5M15.5 9.5L8.5 15.5" stroke="rgba(255,255,255,0.35)" strokeWidth="1.6" strokeLinecap="round" />
      )}
    </svg>
  );
}

export function StarSvg({ filled, size = 34 }: { filled: boolean; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden="true">
      <path
        d="M16 2.5L20.1 10.8L29.2 12.1L22.6 18.5L24.2 27.6L16 23.3L7.8 27.6L9.4 18.5L2.8 12.1L11.9 10.8L16 2.5Z"
        fill={filled ? '#F7C625' : 'rgba(255,255,255,0.12)'}
        stroke={filled ? '#6E4905' : 'rgba(255,255,255,0.28)'}
        strokeWidth="1.8"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function LevelMaterialIcon({
  levelIndex,
  active,
  muted = false,
}: {
  levelIndex: number;
  active: boolean;
  muted?: boolean;
}) {
  const stroke = muted ? '#6a6054' : active ? '#f6d17a' : '#b7aa95';
  const accent = muted ? '#4d453c' : active ? '#ffab4c' : '#857762';

  // Era IV (Levels 15-18): Forged Metal & Citadel Steel Shield Emblem
  if (levelIndex >= 14) {
    return (
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true">
        <path
          d="M12 2.5L19.5 5.5V12C19.5 16.5 16.3 19.9 12 21.5C7.7 19.9 4.5 16.5 4.5 12V5.5L12 2.5Z"
          stroke={stroke}
          strokeWidth="1.5"
          strokeLinejoin="round"
          fill={muted ? 'rgba(95, 105, 118, 0.08)' : active ? 'rgba(175, 200, 228, 0.2)' : 'rgba(130, 145, 165, 0.12)'}
        />
        <path d="M12 5.2V18.5M7.5 9.5H16.5" stroke={accent} strokeWidth="1.25" strokeLinecap="round" />
        <circle cx="8" cy="6.5" r="0.9" fill={stroke} />
        <circle cx="16" cy="6.5" r="0.9" fill={stroke} />
      </svg>
    );
  }

  // Era II (Levels 5-8): Crystal & Glass Pavilion Emblem
  if (levelIndex >= 4 && levelIndex <= 7) {
    return (
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true">
        <path
          d="M12 2.5L20 9L12 21.5L4 9L12 2.5Z"
          stroke={stroke}
          strokeWidth="1.5"
          strokeLinejoin="round"
          fill={muted ? 'rgba(100, 110, 120, 0.06)' : active ? 'rgba(120, 200, 255, 0.18)' : 'rgba(140, 180, 210, 0.09)'}
        />
        <path d="M4 9H20M12 2.5V21.5M7.8 9L12 21.5L16.2 9" stroke={accent} strokeWidth="1.15" />
      </svg>
    );
  }

  // Era III (Levels 9-14): Fortified Granite Keep Emblem
  if (levelIndex >= 8) {
    return (
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true">
        <path
          d="M4 20V8H7V5H10V8H14V5H17V8H20V20H4Z"
          stroke={stroke}
          strokeWidth="1.5"
          strokeLinejoin="round"
          fill={muted ? 'rgba(100, 100, 100, 0.06)' : active ? 'rgba(240, 150, 75, 0.14)' : 'rgba(180, 170, 155, 0.07)'}
        />
        <path d="M10 20V14.5C10 13.4 10.9 12.5 12 12.5C13.1 12.5 14 13.4 14 14.5V20" stroke={accent} strokeWidth="1.3" />
        <path d="M4 12H20" stroke={stroke} strokeOpacity="0.45" strokeWidth="1" />
      </svg>
    );
  }

  // Era I (Levels 1-4): Fragile Timber Cabin & Watchtower Emblem
  return (
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M5 20L7.5 8H16.5L19 20H5Z"
        stroke={stroke}
        strokeWidth="1.5"
        strokeLinejoin="round"
        fill={muted ? 'rgba(100, 95, 90, 0.06)' : active ? 'rgba(220, 150, 65, 0.16)' : 'rgba(190, 145, 95, 0.09)'}
      />
      <path d="M6 8L12 3.2L18 8H6Z" stroke={stroke} strokeWidth="1.5" strokeLinejoin="round" />
      <path d="M8.5 13H15.5M9.5 17H14.5M12 8V20" stroke={accent} strokeWidth="1.15" />
    </svg>
  );
}

