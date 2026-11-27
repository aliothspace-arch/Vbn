import { lazy, Suspense, useCallback, useEffect, useState } from 'react';
import { LEVEL_COUNT } from './game/levelMetadata';
import { loadCampaignProgress, type CampaignProgress, type LevelRecord } from './game/progression';
import { StartScreen } from './components/StartScreen';
import { ScreenLoader } from './components/ScreenLoader';

const CampaignScreen = lazy(() => import('./components/TitleOverlay'));
const PlayModeView = lazy(() => import('./components/PlayModeView'));

type AppScreenMode = 'start' | 'campaign' | 'play';

export default function App() {
  const [screenMode, setScreenMode] = useState<AppScreenMode>(() => {
    if (typeof window !== 'undefined') {
      const params = new URLSearchParams(window.location.search);
      if (params.get('autostart') === '1') return 'play';
    }
    return 'start';
  });

  const [progress, setProgress] = useState<CampaignProgress>(() => loadCampaignProgress(LEVEL_COUNT));
  const [selectedLevel, setSelectedLevel] = useState<number>(() => {
    const initial = loadCampaignProgress(LEVEL_COUNT);
    return initial.highestUnlockedIndex;
  });
  const [activePlayLevel, setActivePlayLevel] = useState<number>(0);
  const [isFullscreen, setIsFullscreen] = useState(false);

  const handleToggleFullscreen = useCallback(() => {
    if (document.fullscreenElement) {
      document.exitFullscreen?.().catch(() => {});
    } else {
      document.documentElement.requestFullscreen?.().catch(() => {});
    }
  }, []);

  useEffect(() => {
    const syncFs = () => setIsFullscreen(Boolean(document.fullscreenElement));
    const onKey = (e: KeyboardEvent) => {
      if (e.code === 'KeyF' && !e.ctrlKey && !e.metaKey && !e.altKey) {
        handleToggleFullscreen();
      }
    };
    document.addEventListener('fullscreenchange', syncFs);
    window.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('fullscreenchange', syncFs);
      window.removeEventListener('keydown', onKey);
    };
  }, [handleToggleFullscreen]);

  const handleEnterCampaign = useCallback(() => {
    const fresh = loadCampaignProgress(LEVEL_COUNT);
    setProgress(fresh);
    setSelectedLevel((prev) => Math.min(prev, fresh.highestUnlockedIndex));
    setScreenMode('campaign');
  }, []);

  const handleBackToStart = useCallback(() => {
    setScreenMode('start');
  }, []);

  const handleSelectCampaignLevel = useCallback(
    (idx: number) => {
      if (idx < 0 || idx > progress.highestUnlockedIndex) return;
      setSelectedLevel(idx);
    },
    [progress.highestUnlockedIndex],
  );

  const handleStartLevel = useCallback(
    (idx: number) => {
      if (idx < 0 || idx > progress.highestUnlockedIndex) return;
      setSelectedLevel(idx);
      setActivePlayLevel(idx);
      setScreenMode('play');
    },
    [progress.highestUnlockedIndex],
  );

  const handleExitToCampaign = useCallback(
    (
      nextSelectedLevel: number,
      progressUpdate: { highestUnlockedIndex: number; levelRecords: Record<number, LevelRecord> },
    ) => {
      const fresh = loadCampaignProgress(LEVEL_COUNT);
      const mergedHighest = Math.max(fresh.highestUnlockedIndex, progressUpdate.highestUnlockedIndex);
      setProgress({
        highestUnlockedIndex: mergedHighest,
        records: Object.keys(progressUpdate.levelRecords).length > 0 ? progressUpdate.levelRecords : fresh.records,
      });
      setSelectedLevel(Math.max(0, Math.min(nextSelectedLevel, mergedHighest)));
      setScreenMode('campaign');
    },
    [],
  );

  if (screenMode === 'start') {
    return (
      <StartScreen
        isFullscreen={isFullscreen}
        onStart={handleEnterCampaign}
        onToggleFullscreen={handleToggleFullscreen}
      />
    );
  }

  if (screenMode === 'campaign') {
    return (
      <Suspense fallback={<ScreenLoader label="Cargando campaña..." />}>
        <CampaignScreen
          selectedLevel={Math.min(selectedLevel, progress.highestUnlockedIndex)}
          highestUnlockedIndex={progress.highestUnlockedIndex}
          levelRecords={progress.records}
          isFullscreen={isFullscreen}
          onSelectLevel={handleSelectCampaignLevel}
          onStart={handleStartLevel}
          onBackToStart={handleBackToStart}
          onToggleFullscreen={handleToggleFullscreen}
        />
      </Suspense>
    );
  }

  return (
    <Suspense fallback={<ScreenLoader label="Cargando motor 3D..." />}>
      <PlayModeView
        initialLevelIndex={activePlayLevel}
        isFullscreen={isFullscreen}
        onToggleFullscreen={handleToggleFullscreen}
        onExitToCampaign={handleExitToCampaign}
      />
    </Suspense>
  );
}
