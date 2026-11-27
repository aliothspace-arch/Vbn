import assert from 'node:assert/strict';
import test from 'node:test';
import { ProceduralAudioEngine } from './audio';
import type { BirdType, BlockMaterialType } from './types';

function createMockAudioWindow() {
  const createdOscillators: Array<{ type: string }> = [];
  const createdBuffers: Array<{ buffer: unknown; loop: boolean; started: boolean; stopped: boolean }> = [];
  const gainTargets: Array<{ value: number }> = [];
  let closed = false;

  const makeParam = (initial = 0) => ({
    value: initial,
    setValueAtTime: () => {},
    linearRampToValueAtTime: () => {},
    exponentialRampToValueAtTime: () => {},
    cancelScheduledValues: () => {},
    setTargetAtTime: (val: number) => {
      gainTargets.push({ value: val });
    },
  });

  const makeNode = () => ({
    connect: () => {},
    disconnect: () => {},
  });

  class FakeAudioContext {
    public sampleRate = 44100;
    public currentTime = 1.0;
    public state = 'running';
    public destination = makeNode();

    public resume() {
      return Promise.resolve();
    }
    public close() {
      closed = true;
      return Promise.resolve();
    }
    public createBuffer(_channels: number, length: number) {
      const data = new Float32Array(length);
      return { getChannelData: () => data, length };
    }
    public createDynamicsCompressor() {
      return {
        ...makeNode(),
        threshold: makeParam(),
        knee: makeParam(),
        ratio: makeParam(),
        attack: makeParam(),
        release: makeParam(),
      };
    }
    public createGain() {
      return {
        ...makeNode(),
        gain: makeParam(1),
      };
    }
    public createBiquadFilter() {
      return {
        ...makeNode(),
        type: 'lowpass',
        frequency: makeParam(400),
        Q: makeParam(1),
      };
    }
    public createWaveShaper() {
      return {
        ...makeNode(),
        curve: null,
      };
    }
    public createOscillator() {
      const osc = {
        ...makeNode(),
        type: 'sine',
        frequency: makeParam(440),
        detune: makeParam(0),
        start: () => {},
        stop: () => {},
      };
      createdOscillators.push(osc);
      return osc;
    }
    public createBufferSource() {
      const src = {
        ...makeNode(),
        buffer: null as unknown,
        loop: false,
        playbackRate: makeParam(1),
        started: false,
        stopped: false,
        start: () => {
          src.started = true;
        },
        stop: () => {
          src.stopped = true;
        },
      };
      createdBuffers.push(src);
      return src;
    }
  }

  return {
    FakeAudioContext,
    createdOscillators,
    createdBuffers,
    gainTargets,
    isClosed: () => closed,
  };
}

test('ProceduralAudioEngine handles all birds, impacts, creak stretch, forest ambience, and dispose cleanly', () => {
  const mock = createMockAudioWindow();
  const prevWindow = (globalThis as Record<string, unknown>).window;
  (globalThis as Record<string, unknown>).window = {
    AudioContext: mock.FakeAudioContext,
    setTimeout: globalThis.setTimeout,
    clearTimeout: globalThis.clearTimeout,
  };

  try {
    const audio = new ProceduralAudioEngine();
    audio.setAmbienceActive(true);
    audio.unlock();

    // Forest ambience must start looping wind & foliage layers
    const loopingSources = mock.createdBuffers.filter((b) => b.loop && b.started);
    assert.ok(loopingSources.length >= 2, 'Expected looping wind and foliage ambience sources');

    // Slingshot stretch must use physical creak/friction buffers with ZERO oscillator beeps
    const oscBeforeStretch = mock.createdOscillators.length;
    audio.playStretch(0.75);
    assert.equal(
      mock.createdOscillators.length,
      oscBeforeStretch,
      'Slingshot stretch must not spawn toy oscillator beeps',
    );

    const birds: BirdType[] = ['red', 'yellow', 'black', 'zeus', 'specter'];
    for (const bird of birds) {
      audio.playLaunch(bird);
      audio.playAbility(bird);
    }

    const materials: Array<BlockMaterialType | 'pig' | 'ground'> = [
      'wood',
      'stone',
      'glass',
      'metal',
      'ground',
    ];
    for (const mat of materials) {
      audio.playImpact(mat, 0.85, false);
      audio.playImpact(mat, 1.0, true);
      audio.playJointSnap(mat, 0.7);
    }

    audio.playExplosion(1.0);
    audio.playPigPop();
    audio.playVictory();
    audio.playDefeat();

    // Mute drops master & ambience gain to 0 and skips new triggers
    audio.setMuted(true);
    assert.ok(mock.gainTargets.some((g) => g.value === 0));
    const countBeforeMuted = mock.createdBuffers.length;
    audio.playExplosion(1.0);
    assert.equal(mock.createdBuffers.length, countBeforeMuted);

    audio.dispose();
    assert.equal(mock.isClosed(), true);
    assert.ok(loopingSources.every((s) => s.stopped));
  } finally {
    if (prevWindow === undefined) {
      delete (globalThis as Record<string, unknown>).window;
    } else {
      (globalThis as Record<string, unknown>).window = prevWindow;
    }
  }
});
