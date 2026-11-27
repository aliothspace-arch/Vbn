import { useCallback, useEffect, useRef, useState } from 'react';
import { GameEngine } from '../game/GameEngine';
import { LEVEL_COUNT, LEVEL_METADATA } from '../game/levelMetadata';
import type { LevelRecord } from '../game/progression';
import type { FreeCamGesture, GameHudSnapshot } from '../game/types';
import { HudOverlay } from './HudOverlay';
import { ModalOverlay } from './ModalOverlay';
import { ScreenLoader } from './ScreenLoader';

interface PlayModeViewProps {
  initialLevelIndex: number;
  isFullscreen: boolean;
  onToggleFullscreen: () => void;
  onExitToCampaign: (
    nextSelectedLevel: number,
    progressUpdate: { highestUnlockedIndex: number; levelRecords: Record<number, LevelRecord> },
  ) => void;
}

function buildInitialHud(levelIndex: number): GameHudSnapshot {
  const meta = LEVEL_METADATA[levelIndex] ?? LEVEL_METADATA[0];
  return {
    phase: 'playing',
    levelIndex,
    levelCount: LEVEL_COUNT,
    levelName: meta.name,
    levelSubtitle: meta.subtitle,
    score: 0,
    bestScore: 0,
    stars: 0,
    starThresholds: meta.starThresholds,
    pigsRemaining: meta.pigCount,
    pigsTotal: meta.pigCount,
    birdQueue: [...meta.birds],
    activeBird: meta.birds[0],
    abilityReady: false,
    abilityUsed: false,
    cameraMode: 'aim',
    freeCamGesture: 'orbit',
    isPulling: false,
    pullPower: 0,
    pullAngleDeg: 0,
    muted: false,
    levelReady: false,
    unusedBirdBonus: 0,
    highestUnlockedIndex: levelIndex,
    levelRecords: {},
  };
}

export function PlayModeView({
  initialLevelIndex,
  isFullscreen,
  onToggleFullscreen,
  onExitToCampaign,
}: PlayModeViewProps) {
  const canvasMountRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<GameEngine | null>(null);
  const [hud, setHud] = useState<GameHudSnapshot>(() => buildInitialHud(initialLevelIndex));
  const [contextLost, setContextLost] = useState(false);

  useEffect(() => {
    const mount = canvasMountRef.current;
    if (!mount) return;

    const engine = new GameEngine(
      mount,
      (snapshot) => {
        setHud(snapshot);
      },
      true,
      initialLevelIndex,
    );
    engineRef.current = engine;

    const canvas = mount.querySelector('canvas');
    const handleContextLost = (e: Event) => {
      e.preventDefault();
      setContextLost(true);
    };
    const handleContextRestored = () => {
      setContextLost(false);
    };
    canvas?.addEventListener('webglcontextlost', handleContextLost);
    canvas?.addEventListener('webglcontextrestored', handleContextRestored);

    return () => {
      canvas?.removeEventListener('webglcontextlost', handleContextLost);
      canvas?.removeEventListener('webglcontextrestored', handleContextRestored);
      engine.dispose();
      engineRef.current = null;
    };
  }, [initialLevelIndex]);

  const handleToggleCamera = useCallback(() => {
    engineRef.current?.toggleCameraMode();
  }, []);

  const handleRestart = useCallback(() => {
    engineRef.current?.restartLevel();
  }, []);

  const handlePause = useCallback(() => {
    engineRef.current?.togglePause();
  }, []);

  const handleResume = useCallback(() => {
    engineRef.current?.setPhase('playing');
  }, []);

  const handleNextLevel = useCallback(() => {
    engineRef.current?.nextLevel();
  }, []);

  const handleTriggerAbility = useCallback(() => {
    engineRef.current?.activateCurrentBirdAbility();
  }, []);

  const handleSetFreeCamGesture = useCallback((gesture: FreeCamGesture) => {
    engineRef.current?.setFreeCamGesture(gesture);
  }, []);

  const handleResetFreeCamView = useCallback(() => {
    engineRef.current?.resetFreeCamView();
  }, []);

  const handleBackToCampaign = useCallback(() => {
    const targetIdx =
      hud.phase === 'victory'
        ? Math.min(hud.levelIndex + 1, hud.highestUnlockedIndex)
        : Math.min(hud.levelIndex, hud.highestUnlockedIndex);
    onExitToCampaign(targetIdx, {
      highestUnlockedIndex: hud.highestUnlockedIndex,
      levelRecords: hud.levelRecords,
    });
  }, [hud.highestUnlockedIndex, hud.levelIndex, hud.levelRecords, hud.phase, onExitToCampaign]);

  return (
    <div className="relative w-screen h-screen overflow-hidden bg-[#1a221c]">
      <div
        ref={canvasMountRef}
        data-testid="game-canvas-mount"
        className="w-full h-full"
      />

      {contextLost && (
        <div
          role="alert"
          className="fixed inset-0 z-50 flex flex-col items-center justify-center bg-[#0c0806]/90 px-6 text-center"
        >
          <p className="font-display text-xl font-bold text-[#f6cb6b]">
            Contexto gráfico WebGL pausado
          </p>
          <p className="mt-2 text-sm text-[#cfc3ae]">
            Restaurando renderizado 3D o recarga la partida si el navegador liberó la GPU.
          </p>
          <button
            type="button"
            onClick={handleBackToCampaign}
            className="mt-5 aaa-chamfer-sm px-6 py-2.5 bg-[#9e1713] text-white font-bold uppercase tracking-wider border border-[#f5c870]/70 cursor-pointer"
          >
            Volver a Campaña
          </button>
        </div>
      )}

      <HudOverlay
        hud={hud}
        isFullscreen={isFullscreen}
        onToggleCamera={handleToggleCamera}
        onToggleFullscreen={onToggleFullscreen}
        onRestart={handleRestart}
        onPause={handlePause}
        onTriggerAbility={handleTriggerAbility}
        onSetFreeCamGesture={handleSetFreeCamGesture}
        onResetFreeCamView={handleResetFreeCamView}
      />

      <ModalOverlay
        hud={hud}
        onResume={handleResume}
        onRestart={handleRestart}
        onNextLevel={handleNextLevel}
        onTitle={handleBackToCampaign}
      />

      <ScreenLoader label="Preparando escenario..." visible={!hud.levelReady} />
    </div>
  );
}

export default PlayModeView;
