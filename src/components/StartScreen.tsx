import { useEffect, useState } from 'react';
import { Flame, Maximize2, Minimize2 } from 'lucide-react';

interface StartScreenProps {
  isFullscreen: boolean;
  onStart: () => void;
  onToggleFullscreen: () => void;
}

export function StartScreen({
  isFullscreen,
  onStart,
  onToggleFullscreen,
}: StartScreenProps) {
  const [imgError, setImgError] = useState(false);

  useEffect(() => {
    document.body.dataset.state = 'start';
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code === 'Enter' || e.code === 'Space') {
        e.preventDefault();
        onStart();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onStart]);

  return (
    <main
      data-testid="start-screen"
      className="relative w-screen h-screen overflow-hidden bg-[#0a0605] select-none"
    >
      {/* Optimized hero key art (AVIF / WebP / progressive JPEG fallback, ~350 KB vs 3.5 MB PNG) */}
      {!imgError ? (
        <picture className="absolute inset-0 block w-full h-full">
          <source srcSet="/assets/start-hero.avif" type="image/avif" />
          <source srcSet="/assets/start-hero.webp" type="image/webp" />
          <img
            src="/assets/start-hero.jpg"
            alt="Legends of Destruction — Escuadrón de héroes frente a la fortaleza"
            className="w-full h-full object-cover object-[center_45%]"
            fetchPriority="high"
            decoding="async"
            referrerPolicy="no-referrer"
            onError={() => setImgError(true)}
          />
        </picture>
      ) : (
        <div
          aria-hidden="true"
          className="absolute inset-0 flex flex-col items-center justify-center bg-[radial-gradient(ellipse_at_center,#2d140e_0%,#0c0706_70%)] px-6 text-center"
        >
          <h1 className="font-display text-4xl sm:text-6xl font-black tracking-[0.08em] uppercase bg-gradient-to-b from-[#fff2cc] via-[#e4a63a] to-[#a32216] bg-clip-text text-transparent">
            Legends of Destruction
          </h1>
        </div>
      )}

      {/* Subtle edge vignette only at the very top/bottom margins so hero art shines through */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-0 top-0 h-16 bg-gradient-to-b from-[#080504]/35 to-transparent"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-0 bottom-0 h-24 bg-gradient-to-t from-[#080504]/45 to-transparent"
      />

      {/* Top-right translucent fullscreen toggle */}
      <div className="relative z-10 flex justify-end p-3.5 sm:p-5">
        <button
          type="button"
          onClick={(e) => {
            e.currentTarget.blur();
            onToggleFullscreen();
          }}
          aria-label={isFullscreen ? 'Salir de pantalla completa [F]' : 'Pantalla completa [F]'}
          className="aaa-chamfer-sm w-10 h-10 flex items-center justify-center bg-[#0b0706]/30 backdrop-blur-md border border-[#e6be70]/35 text-[#f3e8d2]/85 hover:bg-[#1a110c]/50 hover:border-[#f4cd78]/75 hover:text-[#fff3cc] shadow-[0_4px_14px_rgba(0,0,0,0.4)] active:translate-y-[1px] transition-all cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#ffd978]"
        >
          {isFullscreen ? (
            <Minimize2 className="w-4 h-4 text-[#f6cb6b]" />
          ) : (
            <Maximize2 className="w-4 h-4" />
          )}
        </button>
      </div>

      {/* Compact translucent Iniciar button tucked neatly along the lower edge */}
      <div className="absolute inset-x-0 bottom-0 z-10 flex flex-col items-center pb-4 sm:pb-6 px-4">
        <button
          type="button"
          data-testid="start-screen-btn"
          data-start="true"
          onClick={(e) => {
            e.currentTarget.blur();
            onStart();
          }}
          className="aaa-chamfer-sm relative overflow-hidden group min-h-[42px] px-7 py-2 bg-[#0c0806]/28 backdrop-blur-md hover:bg-[#1f100c]/48 active:translate-y-[1px] border border-[#f5c870]/45 hover:border-[#ffe29e]/85 shadow-[inset_0_1px_0_rgba(255,235,190,0.18),0_6px_20px_rgba(0,0,0,0.45)] transition-all duration-150 cursor-pointer flex items-center justify-center gap-2.5 whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#ffd978]"
        >
          <span
            aria-hidden="true"
            className="aaa-sheen-bar pointer-events-none absolute inset-y-0 left-0 w-16 bg-gradient-to-r from-transparent via-[#fff2c8]/30 to-transparent"
          />
          <Flame className="w-4 h-4 text-[#ffd475]/90 group-hover:text-[#ffe399] shrink-0 drop-shadow-[0_1px_3px_rgba(0,0,0,0.85)] transition-colors" />
          <span className="font-display text-sm sm:text-base font-extrabold tracking-[0.18em] uppercase text-[#fff7e6]/95 group-hover:text-[#ffffff] [text-shadow:0_1px_8px_rgba(0,0,0,0.95)]">
            Iniciar
          </span>
        </button>
      </div>
    </main>
  );
}
