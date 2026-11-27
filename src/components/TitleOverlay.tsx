import { useEffect, useMemo, useState, type CSSProperties } from 'react';
import {
  ArrowLeft,
  Check,
  Flame,
  Lock,
  Maximize2,
  Minimize2,
} from 'lucide-react';
import { LEVEL_COUNT, LEVEL_METADATA, type LevelMetadata } from '../game/levelMetadata';
import { BirdPortraitSvg, StarSvg } from './BirdIcons';
import { FortressDioramaSvg } from './FortressDioramaSvg';

interface TitleOverlayProps {
  selectedLevel: number;
  highestUnlockedIndex: number;
  levelRecords: Record<number, { bestScore: number; stars: number }>;
  isFullscreen: boolean;
  onSelectLevel: (idx: number) => void;
  onStart: (idx: number) => void;
  onBackToStart?: () => void;
  onToggleFullscreen: () => void;
}

interface ChapterRealm {
  index: number;
  numeral: string;
  shortTitle: string;
  fullTitle: string;
  backdropSrc: string;
  accentGlow: string;
  emberColor: string;
  items: { lvl: LevelMetadata; idx: number }[];
}

const CHAPTER_VISUALS: Record<
  string,
  { numeral: string; shortTitle: string; backdropSrc: string; accentGlow: string; emberColor: string }
> = {
  'I · Campamento del Bosque': {
    numeral: 'I',
    shortTitle: 'Bosque',
    backdropSrc: '/src/assets/images/biome_forest_camp_1795733922205.jpg',
    accentGlow: 'rgba(244, 178, 72, 0.24)',
    emberColor: '#ffbe55',
  },
  'II · Vigas y Cristales del Valle': {
    numeral: 'II',
    shortTitle: 'Valle',
    backdropSrc: '/src/assets/images/biome_crystal_valley_1795733922311.jpg',
    accentGlow: 'rgba(130, 224, 170, 0.22)',
    emberColor: '#a8f5c8',
  },
  'III · Pabellones de Cristal': {
    numeral: 'III',
    shortTitle: 'Cristal',
    backdropSrc: '/src/assets/images/biome_crystal_valley_1795733922311.jpg',
    accentGlow: 'rgba(102, 217, 255, 0.25)',
    emberColor: '#7ae8ff',
  },
  'IV · Bastiones de Granito': {
    numeral: 'IV',
    shortTitle: 'Granito',
    backdropSrc: '/src/assets/images/biome_granite_peaks_1795733923204.jpg',
    accentGlow: 'rgba(240, 165, 76, 0.24)',
    emberColor: '#f7b255',
  },
  'V · Alcázares de la Cumbre': {
    numeral: 'V',
    shortTitle: 'Cumbre',
    backdropSrc: '/src/assets/images/biome_granite_peaks_1795733923204.jpg',
    accentGlow: 'rgba(216, 180, 128, 0.24)',
    emberColor: '#ffd18a',
  },
  'VI · Ciudadelas de Acero Imperial': {
    numeral: 'VI',
    shortTitle: 'Acero',
    backdropSrc: '/src/assets/images/biome_steel_citadel_1795733924114.jpg',
    accentGlow: 'rgba(255, 118, 56, 0.28)',
    emberColor: '#ff7b3b',
  },
};

const AMBIENT_EMBERS = [
  { left: '12%', bottom: '12%', size: 3, dur: '6.8s', delay: '0s' },
  { left: '24%', bottom: '8%', size: 4, dur: '8.2s', delay: '1.4s' },
  { left: '37%', bottom: '16%', size: 2.5, dur: '7.1s', delay: '0.6s' },
  { left: '49%', bottom: '10%', size: 3.5, dur: '9.0s', delay: '2.2s' },
  { left: '61%', bottom: '14%', size: 3, dur: '6.4s', delay: '0.9s' },
  { left: '74%', bottom: '9%', size: 4, dur: '7.8s', delay: '1.9s' },
  { left: '86%', bottom: '15%', size: 2.5, dur: '8.6s', delay: '0.3s' },
  { left: '92%', bottom: '11%', size: 3, dur: '7.4s', delay: '2.8s' },
];

export function TitleOverlay({
  selectedLevel,
  highestUnlockedIndex,
  levelRecords,
  isFullscreen,
  onSelectLevel,
  onStart,
  onBackToStart,
  onToggleFullscreen,
}: TitleOverlayProps) {
  const chapters = useMemo<ChapterRealm[]>(() => {
    const groups: ChapterRealm[] = [];
    for (let idx = 0; idx < LEVEL_METADATA.length; idx++) {
      const lvl = LEVEL_METADATA[idx];
      const last = groups[groups.length - 1];
      if (!last || last.fullTitle !== lvl.chapter) {
        const vis = CHAPTER_VISUALS[lvl.chapter] ?? {
          numeral: String(groups.length + 1),
          shortTitle: lvl.chapter,
          backdropSrc: '/src/assets/images/biome_forest_camp_1795733922205.jpg',
          accentGlow: 'rgba(244, 178, 72, 0.22)',
          emberColor: '#ffbe55',
        };
        groups.push({
          index: groups.length,
          numeral: vis.numeral,
          shortTitle: vis.shortTitle,
          fullTitle: lvl.chapter,
          backdropSrc: vis.backdropSrc,
          accentGlow: vis.accentGlow,
          emberColor: vis.emberColor,
          items: [{ lvl, idx }],
        });
      } else {
        last.items.push({ lvl, idx });
      }
    }
    return groups;
  }, []);

  const selectedChapterIndex = Math.max(
    0,
    chapters.findIndex((c) => c.items.some((item) => item.idx === selectedLevel)),
  );
  const [viewedChapterIndex, setViewedChapterIndex] = useState<number>(selectedChapterIndex);

  useEffect(() => {
    setViewedChapterIndex(selectedChapterIndex);
  }, [selectedChapterIndex]);

  const activeChapter = chapters[viewedChapterIndex] ?? chapters[0];
  const [backdropLoaded, setBackdropLoaded] = useState<Record<string, boolean>>({});

  const totalStars = useMemo(() => {
    let sum = 0;
    for (const rec of Object.values(levelRecords)) {
      sum += rec.stars;
    }
    return sum;
  }, [levelRecords]);

  const unlockedCount = Math.min(LEVEL_COUNT, highestUnlockedIndex + 1);
  const selectedDef = LEVEL_METADATA[selectedLevel] ?? LEVEL_METADATA[0];
  const selectedRecord = levelRecords[selectedLevel];

  useEffect(() => {
    document.body.dataset.state = 'campaign';
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code === 'Enter' || e.code === 'Space') {
        e.preventDefault();
        if (selectedLevel <= highestUnlockedIndex) {
          onStart(selectedLevel);
        }
      } else if (e.code === 'ArrowRight') {
        e.preventDefault();
        const next = Math.min(highestUnlockedIndex, selectedLevel + 1);
        onSelectLevel(next);
      } else if (e.code === 'ArrowLeft') {
        e.preventDefault();
        const prev = Math.max(0, selectedLevel - 1);
        onSelectLevel(prev);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [highestUnlockedIndex, onSelectLevel, onStart, selectedLevel]);

  const handleSelectChapter = (chapter: ChapterRealm) => {
    setViewedChapterIndex(chapter.index);
    const unlockedInChapter = chapter.items.filter(({ idx }) => idx <= highestUnlockedIndex);
    if (unlockedInChapter.length > 0) {
      const frontier = unlockedInChapter[unlockedInChapter.length - 1];
      onSelectLevel(frontier.idx);
    }
  };

  return (
    <div
      data-testid="campaign-screen"
      className="fixed inset-0 z-20 flex flex-col justify-between h-dvh w-screen overflow-hidden bg-[#090807] text-[#f4ecdc] select-none"
    >
      {/* LAYER 0: Living Cinematic Biome Backdrop with Ken Burns Drift & Scrim */}
      <div aria-hidden="true" className="pointer-events-none fixed inset-0 overflow-hidden">
        <img
          key={activeChapter.backdropSrc}
          src={activeChapter.backdropSrc}
          alt=""
          referrerPolicy="no-referrer"
          onLoad={() =>
            setBackdropLoaded((prev) => ({ ...prev, [activeChapter.backdropSrc]: true }))
          }
          className={`aaa-biome-drift w-full h-full object-cover object-center transition-opacity duration-700 ${
            backdropLoaded[activeChapter.backdropSrc] ? 'opacity-85' : 'opacity-55'
          }`}
        />

        {/* Ambient colored radial atmosphere tuned per realm */}
        <div
          className="absolute inset-0 transition-all duration-700"
          style={{
            background: `radial-gradient(ellipse at 50% 42%, ${activeChapter.accentGlow} 0%, rgba(9,8,7,0.52) 60%, rgba(6,6,7,0.9) 100%)`,
          }}
        />

        {/* Top & Bottom contrast gradient scrims for crisp readability */}
        <div className="absolute inset-0 bg-gradient-to-b from-[#080706]/82 via-transparent to-[#080706]/90" />

        {/* Subtle GPU-composited floating atmospheric embers */}
        {AMBIENT_EMBERS.map((ember, idx) => (
          <span
            key={idx}
            className="aaa-ember absolute rounded-full"
            style={
              {
                left: ember.left,
                bottom: ember.bottom,
                width: `${ember.size}px`,
                height: `${ember.size}px`,
                backgroundColor: activeChapter.emberColor,
                boxShadow: `0 0 ${ember.size * 3}px ${activeChapter.emberColor}`,
                '--ember-dur': ember.dur,
                '--ember-delay': ember.delay,
              } as CSSProperties
            }
          />
        ))}
      </div>

      {/* ZONE 1: Sleek Top Command Bar + 6-Realm Chapter Switcher */}
      <header className="relative z-10 shrink-0 w-full px-3 sm:px-5 lg:px-10 pt-2.5 sm:pt-4 [@media(max-height:500px)]:pt-2">
        <div className="max-w-6xl mx-auto flex items-center justify-between gap-2 sm:gap-3">
          {/* Left: Back to Start */}
          <div className="flex items-center gap-2 shrink-0">
            {onBackToStart && (
              <button
                type="button"
                onClick={(e) => {
                  e.currentTarget.blur();
                  onBackToStart();
                }}
                aria-label="Volver a la pantalla de inicio"
                className="aaa-chamfer-sm h-9 sm:h-10 [@media(max-height:500px)]:h-8 px-2.5 sm:px-3 flex items-center gap-1.5 bg-[#12100e]/85 border border-[#d6a95c]/30 text-[#efe4cf] text-xs font-bold uppercase tracking-wider hover:border-[#f4cd78] hover:text-[#ffe6a8] transition-colors cursor-pointer whitespace-nowrap shrink-0"
              >
                <ArrowLeft className="w-3.5 h-3.5 text-[#f0c05e]" />
                <span>Inicio</span>
              </button>
            )}
          </div>

          {/* Center (Desktop & Landscape >= 640px): Clean 6-Realm Chapter Selector */}
          <nav
            aria-label="Capítulos de campaña"
            className="hidden sm:flex items-center gap-1 lg:gap-1.5 px-1.5 py-1 bg-[#100e0c]/80 border border-[#d6a95c]/20 rounded-md min-w-0"
          >
            {chapters.map((chapter) => {
              const isCurrent = chapter.index === activeChapter.index;
              const isUnlocked = chapter.items.some(({ idx }) => idx <= highestUnlockedIndex);
              const starsEarned = chapter.items.reduce(
                (acc, { idx }) => acc + (levelRecords[idx]?.stars ?? 0),
                0,
              );
              const isMastered = starsEarned === chapter.items.length * 3;

              return (
                <button
                  key={chapter.fullTitle}
                  type="button"
                  onClick={(e) => {
                    e.currentTarget.blur();
                    handleSelectChapter(chapter);
                  }}
                  className={`relative px-2 lg:px-3.5 py-1.5 [@media(max-height:500px)]:py-1 rounded text-[11px] lg:text-xs font-bold tracking-wider uppercase transition-all duration-200 flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer ${
                    isCurrent
                      ? 'bg-[#2a2013]/95 text-[#ffe6a8] shadow-[inset_0_1px_0_rgba(255,230,170,0.28)]'
                      : isUnlocked
                        ? 'text-[#cbbca2] hover:text-[#fff2d6] hover:bg-white/5'
                        : 'text-[#6e6a63] hover:text-[#a0998e]'
                  }`}
                >
                  <span className="font-display">{chapter.numeral}</span>
                  <span className={isCurrent ? 'inline' : 'hidden lg:inline'}>{chapter.shortTitle}</span>
                  {!isUnlocked && <Lock className="w-3 h-3 opacity-70" />}
                  {isMastered && <Check className="w-3 h-3 text-[#8ae66e]" />}
                  {isCurrent && (
                    <span
                      aria-hidden="true"
                      className="absolute inset-x-2 -bottom-[1px] h-[2px] bg-gradient-to-r from-transparent via-[#f6cb6b] to-transparent"
                    />
                  )}
                </button>
              );
            })}
          </nav>

          {/* Right: Clean Unboxed Campaign Progress + Fullscreen */}
          <div className="flex items-center gap-2 sm:gap-3 shrink-0">
            <div className="flex items-center gap-1.5 sm:gap-2 text-[11px] sm:text-xs font-semibold text-[#b8aa92] whitespace-nowrap">
              <span data-testid="campaign-unlocked-count" className="font-mono-tac text-[#efe2c6] tabular-nums">
                {unlockedCount}/{LEVEL_COUNT}
              </span>
              <span aria-hidden="true" className="text-[#5e5445]">·</span>
              <span className="inline-flex items-center gap-1 font-mono-tac text-[#f6cb6b] tabular-nums">
                <StarSvg filled={totalStars > 0} size={13} />
                {totalStars}/{LEVEL_COUNT * 3}
              </span>
            </div>

            <button
              type="button"
              onClick={(e) => {
                e.currentTarget.blur();
                onToggleFullscreen();
              }}
              aria-label={isFullscreen ? 'Salir de pantalla completa [F]' : 'Pantalla completa [F]'}
              className="aaa-chamfer-sm w-9 h-9 sm:w-10 sm:h-10 [@media(max-height:500px)]:w-8 [@media(max-height:500px)]:h-8 flex items-center justify-center bg-[#12100e]/85 border border-[#d6a95c]/30 text-[#efe4cf] hover:border-[#f4cd78] hover:text-[#ffe6a8] transition-colors cursor-pointer shrink-0"
            >
              {isFullscreen ? (
                <Minimize2 className="w-4 h-4 text-[#f6cb6b]" />
              ) : (
                <Maximize2 className="w-4 h-4" />
              )}
            </button>
          </div>
        </div>

        {/* Portrait Mobile (< 640px): Sleek 6-Chapter Realm Strip */}
        <nav
          aria-label="Capítulos de campaña móvil"
          className="flex sm:hidden items-center justify-between gap-1 mt-2 p-1 bg-[#100e0c]/80 border border-[#d6a95c]/20 rounded-md"
        >
          {chapters.map((chapter) => {
            const isCurrent = chapter.index === activeChapter.index;
            const isUnlocked = chapter.items.some(({ idx }) => idx <= highestUnlockedIndex);
            return (
              <button
                key={chapter.fullTitle}
                type="button"
                onClick={(e) => {
                  e.currentTarget.blur();
                  handleSelectChapter(chapter);
                }}
                className={`flex-1 py-1.5 rounded text-[11px] font-bold uppercase tracking-wider transition-all flex items-center justify-center gap-1 cursor-pointer ${
                  isCurrent
                    ? 'bg-[#2b2013] text-[#ffe5a3] border border-[#f4c668]/60'
                    : isUnlocked
                      ? 'text-[#c2b59f]'
                      : 'text-[#605c56]'
                }`}
              >
                <span className="font-display">{chapter.numeral}</span>
                {!isUnlocked && <Lock className="w-2.5 h-2.5 opacity-70" />}
              </button>
            );
          })}
        </nav>
      </header>

      {/* ZONE 2: Hero 3-Stage Diorama Showcase (Airy, Visual, Animated) */}
      <main
        data-testid="campaign-level-list"
        role="group"
        aria-label={`Niveles de ${activeChapter.fullTitle}`}
        className="relative z-10 flex-1 min-h-0 w-full px-3 sm:px-6 lg:px-10 py-2 sm:py-4 [@media(max-height:500px)]:py-1.5 flex flex-col items-center justify-center"
      >
        {/* Quiet Chapter Title */}
        <div className="shrink-0 text-center mb-2 sm:mb-4 [@media(max-height:500px)]:mb-1.5">
          <h1 className="font-display text-sm sm:text-xl lg:text-2xl [@media(max-height:500px)]:text-sm font-black tracking-[0.14em] uppercase text-[#fff5df] [text-shadow:0_2px_12px_rgba(0,0,0,0.85)]">
            {activeChapter.fullTitle}
          </h1>
        </div>

        {/* ONLY 3 Visual Fortress Diorama Cards */}
        <div
          key={activeChapter.index}
          className="w-full max-w-5xl flex-1 min-h-0 max-h-[430px] [@media(max-height:500px)]:max-h-[215px] grid grid-cols-1 grid-rows-3 sm:grid-cols-3 sm:grid-rows-1 gap-2.5 sm:gap-4 lg:gap-6"
        >
          {activeChapter.items.map(({ lvl, idx }, cardOrder) => {
            const unlocked = idx <= highestUnlockedIndex;
            const active = idx === selectedLevel && unlocked;
            const record = levelRecords[idx];
            const stars = record?.stars ?? 0;
            const isCompleted = stars > 0;
            const isFrontier = idx === highestUnlockedIndex && !isCompleted;
            const stageNum = String(lvl.id).padStart(2, '0');

            return (
              <button
                key={lvl.id}
                type="button"
                disabled={!unlocked}
                aria-disabled={!unlocked}
                aria-pressed={active}
                data-testid={`level-card-${lvl.id}`}
                data-locked={unlocked ? 'false' : 'true'}
                style={{ animationDelay: `${cardOrder * 75}ms` }}
                onClick={(e) => {
                  e.currentTarget.blur();
                  if (!unlocked) return;
                  if (active) {
                    onStart(idx);
                  } else {
                    onSelectLevel(idx);
                  }
                }}
                onDoubleClick={() => {
                  if (unlocked) onStart(idx);
                }}
                className={`aaa-stage-enter aaa-card-sheen aaa-chamfer group relative flex sm:flex-col items-center sm:justify-between p-3 sm:p-4 lg:p-6 [@media(max-height:500px)]:p-2.5 text-left sm:text-center border transition-all duration-200 min-h-0 ${
                  !unlocked
                    ? 'bg-[#100f12]/72 border-[#2a2c34]/75 text-[#666b78] cursor-not-allowed'
                    : active
                      ? 'bg-gradient-to-b from-[#2b2013]/92 via-[#191512]/92 to-[#120f0d]/95 border-[#f4c668] sm:-translate-y-1.5 shadow-[inset_0_1px_0_rgba(255,232,175,0.35),0_18px_40px_rgba(0,0,0,0.65),0_0_28px_rgba(240,185,68,0.24)] cursor-pointer'
                      : 'bg-[#141312]/80 border-[#d6a95c]/25 hover:border-[#f0c56e]/75 hover:bg-[#1c1814]/88 sm:hover:-translate-y-1 shadow-[0_12px_28px_rgba(0,0,0,0.48)] cursor-pointer'
                }`}
              >
                {/* Active pulsing golden rim aura */}
                {active && (
                  <span
                    aria-hidden="true"
                    className="aaa-aura-pulse pointer-events-none absolute inset-0 rounded-none ring-1 ring-inset ring-[#ffd980]/35"
                  />
                )}

                {/* Mobile Portrait: Left Visual Diorama | Desktop/Landscape: Top Stage Header + Center Diorama */}
                <div className="flex sm:w-full items-center justify-between gap-2 shrink-0 sm:mb-1">
                  <span
                    className={`font-mono-tac text-sm sm:text-base [@media(max-height:500px)]:text-xs font-extrabold tabular-nums ${
                      !unlocked ? 'text-[#555a66]' : active ? 'text-[#ffd980]' : 'text-[#bfae91]'
                    }`}
                  >
                    {stageNum}
                  </span>

                  <span className="hidden sm:inline-flex items-center">
                    {!unlocked ? (
                      <Lock className="w-4 h-4 text-[#585e6b]" />
                    ) : isCompleted ? (
                      <Check className="w-4 h-4 text-[#8ae66e]" />
                    ) : isFrontier ? (
                      <span className="text-[10px] font-extrabold uppercase tracking-[0.14em] text-[#f7cb6a]">
                        Disponible
                      </span>
                    ) : null}
                  </span>
                </div>

                {/* Visual Fortress Diorama Illustration */}
                <div className="w-28 sm:w-full flex-1 min-h-0 flex items-center justify-center sm:py-1 shrink-0 sm:shrink">
                  <FortressDioramaSvg
                    levelIndex={idx}
                    active={active}
                    unlocked={unlocked}
                    className={`w-full h-full max-h-[84px] sm:max-h-[160px] [@media(max-height:500px)]:max-h-[78px] transition-transform duration-300 ${
                      unlocked ? 'group-hover:scale-105' : 'opacity-65'
                    } ${active ? 'scale-105' : ''}`}
                  />
                </div>

                {/* Stage Title + 3 Radiant Stars */}
                <div className="flex-1 sm:flex-none min-w-0 sm:w-full pl-3 sm:pl-0 flex flex-col sm:items-center justify-center gap-1.5 sm:gap-2.5 [@media(max-height:500px)]:gap-1 shrink-0">
                  <div className="flex items-center justify-between sm:justify-center gap-2 w-full">
                    <h2
                      className={`font-display text-sm sm:text-base lg:text-lg [@media(max-height:500px)]:text-xs font-black tracking-wide leading-tight line-clamp-2 ${
                        !unlocked
                          ? 'text-[#6c717d]'
                          : active
                            ? 'text-[#fff7e3]'
                            : 'text-[#e5dac6] group-hover:text-[#fff6e3]'
                      }`}
                    >
                      {lvl.name}
                    </h2>
                    {!unlocked && <Lock className="sm:hidden w-4 h-4 text-[#585e6b] shrink-0" />}
                  </div>

                  {/* 3 Stars Row */}
                  <div
                    className="flex items-center gap-1.5"
                    aria-label={`${stars} de 3 estrellas`}
                  >
                    {[1, 2, 3].map((s) => (
                      <div
                        key={s}
                        className={`transition-transform duration-300 ${
                          stars >= s ? 'scale-105 drop-shadow-[0_0_8px_rgba(247,198,37,0.55)]' : 'opacity-60'
                        }`}
                      >
                        <StarSvg filled={stars >= s} size={18} />
                      </div>
                    ))}
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </main>

      {/* ZONE 3: Minimalist Launch Dock */}
      <footer className="relative z-10 shrink-0 w-full px-3 sm:px-6 lg:px-10 pb-3 sm:pb-5 [@media(max-height:500px)]:pb-2 pt-2 border-t border-[#d6a95c]/15 bg-[#090807]/70">
        <div className="max-w-6xl mx-auto flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 sm:gap-6">
          {/* Selected Mission Summary + Squad Roster */}
          <div className="min-w-0 flex-1 flex items-center justify-between sm:justify-start gap-4">
            <div className="min-w-0">
              <div className="flex items-center gap-2 min-w-0">
                <span className="font-mono-tac text-xs sm:text-sm font-extrabold text-[#f6cb6b] tabular-nums shrink-0">
                  #{String(selectedDef.id).padStart(2, '0')}
                </span>
                <span className="font-display text-sm sm:text-base font-black tracking-wide text-[#fff7e6] truncate">
                  {selectedDef.name}
                </span>
                {selectedRecord && selectedRecord.bestScore > 0 && (
                  <span className="hidden md:inline font-mono-tac text-xs text-[#95db76] tabular-nums shrink-0">
                    · {selectedRecord.bestScore.toLocaleString('es-ES')} pts
                  </span>
                )}
              </div>
              <p className="hidden sm:block [@media(max-height:500px)]:hidden text-xs text-[#b5a78f] truncate max-w-xl mt-0.5">
                {selectedDef.subtitle}
              </p>
            </div>

            {/* Animated Squad Portraits */}
            <div className="flex items-center gap-1.5 sm:pl-4 sm:border-l sm:border-[#d6a95c]/20 shrink-0">
              {selectedDef.birds.slice(0, 6).map((b, i) => (
                <div
                  key={`${b}-${i}`}
                  className="transition-transform duration-200 hover:-translate-y-0.5"
                  title={b}
                >
                  <BirdPortraitSvg type={b} size={26} />
                </div>
              ))}
            </div>
          </div>

          {/* Primary Forged Action CTA */}
          <button
            type="button"
            data-start="true"
            onClick={(e) => {
              e.currentTarget.blur();
              onStart(selectedLevel);
            }}
            className="aaa-chamfer-sm relative overflow-hidden group min-h-[44px] sm:min-h-[48px] [@media(max-height:500px)]:min-h-[38px] px-7 sm:px-10 py-2 [@media(max-height:500px)]:py-1.5 bg-gradient-to-b from-[#d9392b] via-[#9e1713] to-[#5a0808] hover:from-[#eb4535] hover:via-[#b81d18] active:translate-y-[1px] border border-[#f5c870]/85 border-b-[3px] border-b-[#2c0303] shadow-[inset_0_1.5px_0_rgba(255,232,185,0.45),0_10px_28px_rgba(180,28,22,0.5)] transition-all cursor-pointer flex items-center justify-center gap-2.5 whitespace-nowrap shrink-0"
          >
            <span
              aria-hidden="true"
              className="aaa-sheen-bar pointer-events-none absolute inset-y-0 left-0 w-20 bg-gradient-to-r from-transparent via-[#fff2c8]/55 to-transparent"
            />
            <Flame className="w-4 h-4 sm:w-5 sm:h-5 [@media(max-height:500px)]:w-4 [@media(max-height:500px)]:h-4 text-[#ffd273] shrink-0" />
            <span className="font-display text-sm sm:text-base [@media(max-height:500px)]:text-xs font-black tracking-[0.16em] uppercase text-[#fff9ed] [text-shadow:0_1px_3px_rgba(0,0,0,0.65)]">
              Jugar Nivel {selectedDef.id}
            </span>
          </button>
        </div>
      </footer>
    </div>
  );
}

export default TitleOverlay;
