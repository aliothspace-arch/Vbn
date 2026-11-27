import { useRef } from 'react';
import {
  Camera,
  Compass,
  Crosshair,
  Eye,
  Flame,
  Ghost,
  Maximize2,
  Minimize2,
  Move,
  Pause,
  Rotate3d,
  RotateCcw,
  Sparkles,
  Waves,
  Zap,
} from 'lucide-react';
import type { BirdType, FreeCamGesture, GameHudSnapshot } from '../game/types';

interface HudOverlayProps {
  hud: GameHudSnapshot;
  isFullscreen: boolean;
  onToggleCamera: () => void;
  onToggleFullscreen: () => void;
  onRestart: () => void;
  onPause: () => void;
  onTriggerAbility: () => void;
  onSetFreeCamGesture: (gesture: FreeCamGesture) => void;
  onResetFreeCamView: () => void;
}

const BIRD_AAA_META: Record<
  BirdType,
  {
    name: string;
    ability: string;
    accentHex: string;
    rimClass: string;
    sigilClass: string;
    barStyle: string;
  }
> = {
  red: {
    name: 'Cocodrilo',
    ability: 'Onda de Choque',
    accentHex: '#6eb86a',
    rimClass: 'border-[#6eb86a]/45 hover:border-[#8fd68b]/80',
    sigilClass: 'border-[#7bc977]/65 text-[#9ee69a] bg-[#131e14]/90',
    barStyle: 'linear-gradient(90deg, rgba(110,184,106,0.9), rgba(110,184,106,0.1))',
  },
  yellow: {
    name: 'Lobo Ártico',
    ability: 'Impulso Supersónico',
    accentHex: '#7cc6e8',
    rimClass: 'border-[#7cc6e8]/45 hover:border-[#a5dcf5]/80',
    sigilClass: 'border-[#8ad0ef]/65 text-[#bce8fc] bg-[#101a21]/90',
    barStyle: 'linear-gradient(90deg, rgba(124,198,232,0.9), rgba(124,198,232,0.1))',
  },
  black: {
    name: 'Hipopótamo',
    ability: 'Explosión Radial',
    accentHex: '#dc6a42',
    rimClass: 'border-[#dc6a42]/45 hover:border-[#f08b65]/80',
    sigilClass: 'border-[#e37852]/65 text-[#ffb294] bg-[#21120e]/90',
    barStyle: 'linear-gradient(90deg, rgba(220,106,66,0.92), rgba(220,106,66,0.1))',
  },
  zeus: {
    name: 'Zeus',
    ability: 'Relámpago Olímpico',
    accentHex: '#e2bd64',
    rimClass: 'border-[#6bc8ec]/50 hover:border-[#e8c670]/85',
    sigilClass: 'border-[#e5c168]/70 text-[#86e4ff] bg-[#111924]/90',
    barStyle: 'linear-gradient(90deg, rgba(107,200,236,0.9), rgba(226,189,100,0.45), transparent)',
  },
  specter: {
    name: 'Espectro',
    ability: 'Grieta Abisal',
    accentHex: '#5fd4c2',
    rimClass: 'border-[#5fd4c2]/45 hover:border-[#8be8d9]/80',
    sigilClass: 'border-[#6ee0cf]/65 text-[#9ef7e9] bg-[#0e1c1c]/90',
    barStyle: 'linear-gradient(90deg, rgba(95,212,194,0.9), rgba(95,212,194,0.1))',
  },
};

const AAA_GHOST_BTN =
  'rounded-[3px] bg-[#0b0a09]/50 border border-white/[0.12] text-[#e6dfd2] hover:bg-[#161310]/75 hover:border-[#d8b36a]/55 hover:text-[#fff6e3] active:scale-[0.96] transition-all duration-150 cursor-pointer';

const AAA_ACTIVE_BTN =
  'rounded-[3px] bg-[#1e170e]/85 border border-[#e3b963]/70 text-[#fbe2a3] hover:border-[#f5d284] active:scale-[0.96] transition-all duration-150 cursor-pointer';

function MinimalStar({ filled }: { filled: boolean }) {
  return (
    <svg width="11" height="11" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <path
        d="M8 1.4L9.95 5.45L14.4 6.1L11.15 9.25L11.95 13.7L8 11.6L4.05 13.7L4.85 9.25L1.6 6.1L6.05 5.45L8 1.4Z"
        fill={filled ? '#e8bd58' : 'transparent'}
        stroke={filled ? '#f6d682' : 'rgba(255,255,255,0.28)'}
        strokeWidth="1.25"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function HudOverlay({
  hud,
  isFullscreen,
  onToggleCamera,
  onToggleFullscreen,
  onRestart,
  onPause,
  onTriggerAbility,
  onSetFreeCamGesture,
  onResetFreeCamView,
}: HudOverlayProps) {
  const starPct = Math.min(100, Math.round((hud.score / hud.starThresholds[2]) * 100));
  const pigsDefeated = hud.pigsTotal - hud.pigsRemaining;
  const lastAbilityTriggerMs = useRef(0);

  const fireAbilityOnce = () => {
    const now = performance.now();
    if (now - lastAbilityTriggerMs.current < 160) return;
    lastAbilityTriggerMs.current = now;
    onTriggerAbility();
  };

  const renderAbilityIcon = (bird: BirdType) => {
    if (bird === 'yellow' || bird === 'zeus') return <Zap className="w-4 h-4 fill-current" />;
    if (bird === 'black') return <Flame className="w-4 h-4 fill-current" />;
    if (bird === 'specter') return <Ghost className="w-4 h-4" />;
    if (bird === 'red') return <Waves className="w-4 h-4" />;
    return <Sparkles className="w-4 h-4" />;
  };

  return (
    <div className="fixed inset-0 pointer-events-none flex flex-col justify-between p-2.5 sm:p-4 z-10">
      {/* Top Perimeter Bar */}
      <div className="flex items-start justify-between gap-2">
        {/* Top-Left: Minimalist AAA Score & Enemy Counter */}
        <div className="pointer-events-auto rounded-[3px] bg-[#090807]/62 border border-white/[0.1] px-3 py-1.5 sm:px-3.5 sm:py-2 min-w-0 shadow-[0_6px_18px_rgba(0,0,0,0.35)]">
          <div className="flex items-center gap-3 sm:gap-4">
            <div className="min-w-0">
              <div className="text-[9px] sm:text-[10px] font-medium tracking-[0.14em] uppercase text-[#d8c398] [text-shadow:0_1px_2px_rgba(0,0,0,0.9)] truncate max-w-[145px] sm:max-w-[230px]">
                {String(hud.levelIndex + 1).padStart(2, '0')} · {hud.levelName}
              </div>
              <div className="flex items-baseline gap-1.5 mt-0.5">
                <span
                  data-testid="hud-score"
                  className="font-mono-tac text-lg sm:text-2xl font-semibold text-[#faf6ed] leading-none tracking-tight [text-shadow:0_1px_4px_rgba(0,0,0,0.75)]"
                >
                  {hud.score.toLocaleString('es-ES')}
                </span>
                <span className="text-[9px] font-medium uppercase tracking-[0.12em] text-[#9b907d]">
                  Pts
                </span>
              </div>
            </div>

            <div className="h-7 w-px shrink-0 bg-white/[0.1]" />

            {/* Minimalist diamond target pips + hairline star progress */}
            <div className="flex flex-col items-end shrink-0 gap-1.5">
              <div
                className="flex items-center gap-1.5"
                aria-label={`Enemigos restantes: ${hud.pigsRemaining} de ${hud.pigsTotal}`}
              >
                {Array.from({ length: hud.pigsTotal }).map((_, i) => {
                  const alive = i >= pigsDefeated;
                  return (
                    <span
                      key={i}
                      className={`inline-block w-2 h-2 rotate-45 transition-all duration-200 ${
                        alive
                          ? 'bg-[#63d471] border border-[#b9f7be]/80 shadow-[0_0_6px_rgba(99,212,113,0.45)]'
                          : 'bg-transparent border border-white/20 opacity-40'
                      }`}
                    />
                  );
                })}
              </div>

              <div className="flex items-center gap-1.5">
                <div className="w-14 sm:w-20 h-[2px] rounded-full bg-white/[0.2] overflow-hidden">
                  <div
                    className="h-full bg-[#e6bd5c] transition-all duration-200"
                    style={{ width: `${starPct}%` }}
                  />
                </div>
                <div className="flex items-center gap-0.5">
                  {[1, 2, 3].map((s) => (
                    <MinimalStar key={s} filled={hud.stars >= s} />
                  ))}
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Top-Right: Minimalist Ghost Utility Controls (no Mute button) */}
        <div className="pointer-events-auto flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            tabIndex={-1}
            onClick={(e) => {
              e.currentTarget.blur();
              onToggleCamera();
            }}
            aria-label={
              hud.cameraMode === 'inspect'
                ? 'Volver a cámara de disparo [C]'
                : 'Activar cámara libre [C]'
            }
            className={`h-8 w-8 md:w-auto md:px-2.5 text-[11px] font-medium tracking-wide flex items-center justify-center gap-1.5 ${
              hud.cameraMode === 'inspect' ? AAA_ACTIVE_BTN : AAA_GHOST_BTN
            }`}
          >
            {hud.cameraMode === 'inspect' ? (
              <Camera className="w-3.5 h-3.5" />
            ) : (
              <Eye className="w-3.5 h-3.5 text-[#d9b773]" />
            )}
            <span className="hidden md:inline">
              {hud.cameraMode === 'inspect' ? 'Resortera' : 'Cámara'}
            </span>
          </button>

          <button
            type="button"
            tabIndex={-1}
            onClick={(e) => {
              e.currentTarget.blur();
              onToggleFullscreen();
            }}
            aria-label={isFullscreen ? 'Salir de pantalla completa [F]' : 'Pantalla completa [F]'}
            className={`w-8 h-8 flex items-center justify-center ${AAA_GHOST_BTN}`}
          >
            {isFullscreen ? (
              <Minimize2 className="w-3.5 h-3.5 text-[#e6bd5c]" />
            ) : (
              <Maximize2 className="w-3.5 h-3.5" />
            )}
          </button>

          <button
            type="button"
            tabIndex={-1}
            onClick={(e) => {
              e.currentTarget.blur();
              onRestart();
            }}
            aria-label="Reiniciar nivel [R]"
            className={`w-8 h-8 flex items-center justify-center ${AAA_GHOST_BTN}`}
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>

          <button
            type="button"
            tabIndex={-1}
            onClick={(e) => {
              e.currentTarget.blur();
              onPause();
            }}
            aria-label="Pausar juego [P]"
            className={`w-8 h-8 flex items-center justify-center ${AAA_GHOST_BTN}`}
          >
            <Pause className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Bottom Perimeter Bar */}
      <div className="flex items-end justify-between gap-3">
        {/* Bottom-Left: Minimalist Active Character Name Only */}
        {hud.activeBird ? (
          <div
            data-testid="active-hero-name"
            className="pointer-events-none rounded-[3px] bg-[#0a0908]/40 border border-white/[0.08] px-3 py-1.5"
          >
            <span className="text-[11px] sm:text-xs font-semibold uppercase tracking-[0.16em] text-[#efe8d8] [text-shadow:0_1px_3px_rgba(0,0,0,0.85)]">
              {BIRD_AAA_META[hud.activeBird].name}
            </span>
          </div>
        ) : (
          <div />
        )}

        {/* Bottom-Right: Aim Readout, AAA Tactical Ability Trigger, or Compact Free-Cam Switcher */}
        <div className="flex flex-col items-end gap-2">
          {hud.abilityReady && hud.activeBird && !hud.isPulling && (
            <button
              type="button"
              tabIndex={-1}
              data-testid="ability-trigger-btn"
              onPointerDown={(e) => {
                e.stopPropagation();
                e.preventDefault();
                fireAbilityOnce();
              }}
              onClick={(e) => {
                e.stopPropagation();
                e.currentTarget.blur();
                fireAbilityOnce();
              }}
              aria-label={`Activar habilidad ${BIRD_AAA_META[hud.activeBird].ability} [Espacio]`}
              className={`pointer-events-auto group relative flex items-center gap-3.5 pl-3 pr-4 py-2 rounded-[2px] bg-[#0b0d10]/88 border ${BIRD_AAA_META[hud.activeBird].rimClass} shadow-[0_12px_28px_rgba(0,0,0,0.65)] active:scale-[0.97] transition-all duration-150 cursor-pointer`}
            >
              {/* Subtle top elemental hairline */}
              <span
                aria-hidden="true"
                className="pointer-events-none absolute top-0 left-0 right-0 h-[1.5px]"
                style={{ background: BIRD_AAA_META[hud.activeBird].barStyle }}
              />

              {/* Rotated Diamond Emblem */}
              <span className="relative flex items-center justify-center w-8 h-8 shrink-0">
                <span
                  className={`w-6 h-6 rotate-45 rounded-[2px] border flex items-center justify-center transition-transform duration-150 group-hover:scale-105 ${BIRD_AAA_META[hud.activeBird].sigilClass}`}
                >
                  <span className="-rotate-45 flex items-center justify-center">
                    {renderAbilityIcon(hud.activeBird)}
                  </span>
                </span>
              </span>

              <span className="text-left leading-tight">
                <span className="font-display block text-xs sm:text-sm font-bold uppercase tracking-[0.12em] text-[#f6f1e6]">
                  {BIRD_AAA_META[hud.activeBird].ability}
                </span>
                <span className="block mt-0.5 text-[10px] font-medium uppercase tracking-[0.18em] text-[#b2aa9b]">
                  Activar<span className="hidden lg:inline"> · Espacio</span>
                </span>
              </span>
            </button>
          )}

          {hud.isPulling ? (
            <div className="rounded-[3px] bg-[#0a0908]/50 border border-white/[0.1] px-3 py-1.5 text-right">
              <div className="text-[9px] font-medium uppercase tracking-[0.18em] text-[#cbb68d]">
                Tensión · Ángulo
              </div>
              <div className="font-mono-tac text-lg font-semibold text-[#faf6ed]">
                {hud.pullPower}% <span className="text-[#e6bd5c] text-sm">{hud.pullAngleDeg}°</span>
              </div>
            </div>
          ) : hud.cameraMode === 'inspect' ? (
            <div
              data-testid="freecam-controls"
              className="pointer-events-auto rounded-[3px] bg-[#0a0908]/50 border border-white/[0.1] p-1 flex items-center gap-1"
            >
              <button
                type="button"
                tabIndex={-1}
                data-testid="freecam-aim-btn"
                aria-pressed={hud.freeCamGesture === 'aim'}
                onClick={(e) => {
                  e.currentTarget.blur();
                  onSetFreeCamGesture('aim');
                }}
                className={`h-8 px-2.5 text-[11px] font-medium tracking-wide flex items-center gap-1.5 ${
                  hud.freeCamGesture === 'aim' ? AAA_ACTIVE_BTN : AAA_GHOST_BTN
                }`}
              >
                <Crosshair className="w-3.5 h-3.5" />
                <span>Lanzar</span>
              </button>

              <button
                type="button"
                tabIndex={-1}
                aria-pressed={hud.freeCamGesture === 'orbit'}
                onClick={(e) => {
                  e.currentTarget.blur();
                  onSetFreeCamGesture('orbit');
                }}
                className={`h-8 px-2.5 text-[11px] font-medium tracking-wide flex items-center gap-1.5 ${
                  hud.freeCamGesture === 'orbit' ? AAA_ACTIVE_BTN : AAA_GHOST_BTN
                }`}
              >
                <Rotate3d className="w-3.5 h-3.5" />
                <span>Rotar</span>
              </button>

              <button
                type="button"
                tabIndex={-1}
                aria-pressed={hud.freeCamGesture === 'pan'}
                onClick={(e) => {
                  e.currentTarget.blur();
                  onSetFreeCamGesture('pan');
                }}
                className={`h-8 px-2.5 text-[11px] font-medium tracking-wide flex items-center gap-1.5 ${
                  hud.freeCamGesture === 'pan' ? AAA_ACTIVE_BTN : AAA_GHOST_BTN
                }`}
              >
                <Move className="w-3.5 h-3.5" />
                <span>Mover</span>
              </button>

              <button
                type="button"
                tabIndex={-1}
                onClick={(e) => {
                  e.currentTarget.blur();
                  onResetFreeCamView();
                }}
                aria-label="Centrar cámara libre"
                className={`h-8 px-2.5 text-[11px] font-medium tracking-wide flex items-center gap-1.5 ${AAA_GHOST_BTN}`}
              >
                <Compass className="w-3.5 h-3.5 text-[#e6bd5c]" />
                <span className="hidden sm:inline">Centrar</span>
              </button>
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
