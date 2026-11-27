import type { BirdType, BlockMaterialType } from './types';

function createSoftSaturationCurve(amount = 2.4): Float32Array<ArrayBuffer> {
  const samples = 1024;
  const buf = new ArrayBuffer(samples * 4);
  const curve = new Float32Array(buf);
  for (let i = 0; i < samples; i++) {
    const x = (i * 2) / (samples - 1) - 1;
    curve[i] = Math.tanh(x * amount) / Math.tanh(amount);
  }
  return curve;
}

export class ProceduralAudioEngine {
  private ctx: AudioContext | null = null;
  private masterLimiter: DynamicsCompressorNode | null = null;
  private masterGain: GainNode | null = null;
  private ambienceGain: GainNode | null = null;

  private whiteNoiseBuffer: AudioBuffer | null = null;
  private pinkNoiseBuffer: AudioBuffer | null = null;
  private forestBedBuffer: AudioBuffer | null = null;
  private woodCreakBuffer: AudioBuffer | null = null;
  private satCurve: Float32Array<ArrayBuffer> = createSoftSaturationCurve(2.6);

  private ambienceNodes: AudioNode[] = [];
  private ambienceSources: AudioScheduledSourceNode[] = [];
  private forestEventTimer: number | null = null;
  private ambienceActive = false;
  private ambienceRunning = false;
  private disposed = false;

  public muted = false;
  private lastStretchTime = 0;
  private lastImpactTime = 0;
  private lastImpactByMaterial: Record<string, number> = {};
  private lastJointSnapTime = 0;

  private ensureContext(): AudioContext | null {
    if (this.disposed || this.muted) return null;
    if (typeof window === 'undefined') return null;

    if (!this.ctx) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return null;
      this.ctx = new AudioCtx();

      const limiter = this.ctx.createDynamicsCompressor();
      limiter.threshold.value = -14;
      limiter.knee.value = 18;
      limiter.ratio.value = 6;
      limiter.attack.value = 0.003;
      limiter.release.value = 0.22;

      const master = this.ctx.createGain();
      master.gain.value = this.muted ? 0 : 0.92;
      master.connect(limiter);
      limiter.connect(this.ctx.destination);

      this.masterGain = master;
      this.masterLimiter = limiter;
    }

    if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }

    this.ensureBuffers(this.ctx);

    if (this.ambienceActive && !this.ambienceRunning) {
      this.startAmbienceInternal();
    }

    return this.ctx;
  }

  private get outNode(): AudioNode {
    return this.masterGain ?? (this.ctx as AudioContext).destination;
  }

  private ensureBuffers(ctx: AudioContext): void {
    const sr = ctx.sampleRate;

    if (!this.whiteNoiseBuffer) {
      const len = Math.floor(sr * 2.5);
      const buf = ctx.createBuffer(1, len, sr);
      const data = buf.getChannelData(0);
      for (let i = 0; i < len; i++) {
        data[i] = Math.random() * 2 - 1;
      }
      this.whiteNoiseBuffer = buf;
    }

    if (!this.pinkNoiseBuffer) {
      // Paul Kellet refined pink noise filter for warm organic textures
      const len = Math.floor(sr * 3.0);
      const buf = ctx.createBuffer(1, len, sr);
      const data = buf.getChannelData(0);
      let b0 = 0;
      let b1 = 0;
      let b2 = 0;
      let b3 = 0;
      let b4 = 0;
      let b5 = 0;
      let b6 = 0;
      for (let i = 0; i < len; i++) {
        const w = Math.random() * 2 - 1;
        b0 = 0.99886 * b0 + w * 0.0555179;
        b1 = 0.99332 * b1 + w * 0.0750759;
        b2 = 0.96900 * b2 + w * 0.1538520;
        b3 = 0.86650 * b3 + w * 0.3104856;
        b4 = 0.55000 * b4 + w * 0.5329522;
        b5 = -0.7616 * b5 - w * 0.0168980;
        data[i] = Math.max(-1, Math.min(1, (b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362) * 0.11));
        b6 = w * 0.115926;
      }
      this.pinkNoiseBuffer = buf;
    }

    if (!this.forestBedBuffer) {
      // Seamless 4.0s crossfaded pink/brown wind bed for loopable alpine foliage ambience
      const len = Math.floor(sr * 4.0);
      const raw = new Float32Array(len);
      let b0 = 0;
      let b1 = 0;
      let b2 = 0;
      let brown = 0;
      for (let i = 0; i < len; i++) {
        const w = Math.random() * 2 - 1;
        b0 = 0.997 * b0 + w * 0.065;
        b1 = 0.985 * b1 + w * 0.11;
        b2 = 0.92 * b2 + w * 0.22;
        brown = 0.992 * brown + w * 0.035;
        raw[i] = Math.max(-1, Math.min(1, (b0 + b1 + b2) * 0.22 + brown * 0.75));
      }
      // Seamless loop crossfade over edge 0.35s
      const fadeSamples = Math.floor(sr * 0.35);
      const buf = ctx.createBuffer(1, len, sr);
      const out = buf.getChannelData(0);
      for (let i = 0; i < len; i++) {
        if (i < fadeSamples) {
          const k = i / fadeSamples;
          const tail = raw[len - fadeSamples + i];
          out[i] = raw[i] * k + tail * (1 - k);
        } else {
          out[i] = raw[i];
        }
      }
      this.forestBedBuffer = buf;
    }

    if (!this.woodCreakBuffer) {
      // Irregular stick-slip micro-impulses mimicking stressed hardwood fibers slipping
      const len = Math.floor(sr * 0.38);
      const buf = ctx.createBuffer(1, len, sr);
      const data = buf.getChannelData(0);
      let nextClick = 0;
      let decayVal = 0;
      for (let i = 0; i < len; i++) {
        if (i >= nextClick) {
          decayVal = (Math.random() > 0.35 ? 1 : -1) * (0.45 + Math.random() * 0.55);
          // Stick-slip spacing varies organically from 2.2ms to 13ms
          nextClick = i + Math.floor(sr * (0.0022 + Math.random() * 0.011));
        } else {
          decayVal *= 0.84;
        }
        const env = Math.sin((i / len) * Math.PI);
        data[i] = decayVal * env;
      }
      this.woodCreakBuffer = buf;
    }
  }

  public unlock(): void {
    this.ensureContext();
  }

  public setMuted(muted: boolean): void {
    this.muted = muted;
    if (this.ctx && this.masterGain) {
      const t = this.ctx.currentTime;
      this.masterGain.gain.cancelScheduledValues(t);
      this.masterGain.gain.setTargetAtTime(muted ? 0 : 0.92, t, 0.04);
    }
    if (this.ctx && this.ambienceGain) {
      const t = this.ctx.currentTime;
      this.ambienceGain.gain.cancelScheduledValues(t);
      this.ambienceGain.gain.setTargetAtTime(!muted && this.ambienceActive ? 1.0 : 0.0, t, 0.12);
    }
  }

  public setAmbienceActive(active: boolean): void {
    this.ambienceActive = active;
    if (active) {
      if (this.ctx && !this.ambienceRunning) {
        this.startAmbienceInternal();
      } else if (this.ctx && this.ambienceGain && !this.muted) {
        this.ambienceGain.gain.setTargetAtTime(1.0, this.ctx.currentTime, 0.25);
      }
    } else if (this.ctx && this.ambienceGain) {
      this.ambienceGain.gain.setTargetAtTime(0.0, this.ctx.currentTime, 0.2);
    }
  }

  private startAmbienceInternal(): void {
    if (!this.ctx || !this.forestBedBuffer || this.ambienceRunning || this.disposed) return;
    const ctx = this.ctx;
    const t = ctx.currentTime;

    const ambGain = ctx.createGain();
    ambGain.gain.setValueAtTime(0.0001, t);
    ambGain.gain.linearRampToValueAtTime(this.muted || !this.ambienceActive ? 0.0001 : 1.0, t + 1.2);
    ambGain.connect(this.outNode);
    this.ambienceGain = ambGain;

    // Layer 1: Deep alpine pine wind bed (breathing LFO filter 260Hz <-> 660Hz)
    const windSrc = ctx.createBufferSource();
    windSrc.buffer = this.forestBedBuffer;
    windSrc.loop = true;

    const windFilter = ctx.createBiquadFilter();
    windFilter.type = 'lowpass';
    windFilter.frequency.setValueAtTime(420, t);
    windFilter.Q.value = 0.7;

    const windLfo = ctx.createOscillator();
    windLfo.type = 'sine';
    windLfo.frequency.value = 0.11;
    const windLfoGain = ctx.createGain();
    windLfoGain.gain.value = 185;
    windLfo.connect(windLfoGain);
    windLfoGain.connect(windFilter.frequency);

    const windVol = ctx.createGain();
    windVol.gain.value = 0.085;

    windSrc.connect(windFilter);
    windFilter.connect(windVol);
    windVol.connect(ambGain);

    // Layer 2: Soft pine needle & leaf rustle in breezes
    const leafSrc = ctx.createBufferSource();
    leafSrc.buffer = this.forestBedBuffer;
    leafSrc.loop = true;
    leafSrc.playbackRate.value = 1.18;

    const leafBp = ctx.createBiquadFilter();
    leafBp.type = 'bandpass';
    leafBp.frequency.setValueAtTime(2450, t);
    leafBp.Q.value = 1.15;

    const leafLfo = ctx.createOscillator();
    leafLfo.type = 'sine';
    leafLfo.frequency.value = 0.19;
    const leafLfoAmp = ctx.createGain();
    leafLfoAmp.gain.value = 0.016;

    const leafVol = ctx.createGain();
    leafVol.gain.value = 0.026;
    leafLfo.connect(leafLfoAmp);
    leafLfoAmp.connect(leafVol.gain);

    leafSrc.connect(leafBp);
    leafBp.connect(leafVol);
    leafVol.connect(ambGain);

    windSrc.start(t);
    windLfo.start(t);
    leafSrc.start(t, 1.7);
    leafLfo.start(t);

    this.ambienceSources.push(windSrc, windLfo, leafSrc, leafLfo);
    this.ambienceNodes.push(
      ambGain,
      windFilter,
      windLfoGain,
      windVol,
      leafBp,
      leafLfoAmp,
      leafVol,
    );
    this.ambienceRunning = true;

    this.scheduleForestWildlife();
  }

  private scheduleForestWildlife(): void {
    if (this.disposed || !this.ambienceRunning) return;
    if (this.forestEventTimer !== null) {
      window.clearTimeout(this.forestEventTimer);
    }
    const delayMs = 2800 + Math.random() * 5200;
    this.forestEventTimer = window.setTimeout(() => {
      this.forestEventTimer = null;
      if (this.disposed || !this.ambienceRunning) return;
      if (this.ctx && this.ambienceGain && !this.muted && this.ambienceActive && this.ctx.state === 'running') {
        this.triggerDistantForestDetail();
      }
      this.scheduleForestWildlife();
    }, delayMs);
  }

  private triggerDistantForestDetail(): void {
    if (!this.ctx || !this.ambienceGain) return;
    const ctx = this.ctx;
    const t = ctx.currentTime;
    const roll = Math.random();

    if (roll < 0.24 && this.woodCreakBuffer) {
      // Distant woodpecker tapping on pine trunk (4-6 crisp soft knocks)
      const taps = 4 + Math.floor(Math.random() * 3);
      for (let i = 0; i < taps; i++) {
        const tapT = t + i * (0.052 + Math.random() * 0.012);
        const src = ctx.createBufferSource();
        src.buffer = this.whiteNoiseBuffer ?? this.woodCreakBuffer;
        const bp = ctx.createBiquadFilter();
        bp.type = 'bandpass';
        bp.frequency.value = 920 + Math.random() * 240;
        bp.Q.value = 6.5;
        const g = ctx.createGain();
        g.gain.setValueAtTime(0.028, tapT);
        g.gain.exponentialRampToValueAtTime(0.0005, tapT + 0.026);
        src.connect(bp);
        bp.connect(g);
        g.connect(this.ambienceGain);
        src.start(tapT);
        src.stop(tapT + 0.03);
      }
      return;
    }

    if (roll < 0.45 && this.forestBedBuffer) {
      // Soft passing wind gust through high pines
      const gust = ctx.createBufferSource();
      gust.buffer = this.forestBedBuffer;
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(480, t);
      bp.frequency.linearRampToValueAtTime(1150, t + 1.1);
      bp.frequency.linearRampToValueAtTime(420, t + 2.6);
      bp.Q.value = 1.4;
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0005, t);
      g.gain.linearRampToValueAtTime(0.052, t + 1.0);
      g.gain.exponentialRampToValueAtTime(0.0005, t + 2.7);
      gust.connect(bp);
      bp.connect(g);
      g.connect(this.ambienceGain);
      gust.start(t);
      gust.stop(t + 2.75);
      return;
    }

    // Distant organic forest bird phrase (soft air-absorbed warble far back in the canopy)
    const syllables = 2 + Math.floor(Math.random() * 3);
    const airLp = ctx.createBiquadFilter();
    airLp.type = 'lowpass';
    airLp.frequency.value = 2650;
    airLp.connect(this.ambienceGain);

    const basePitch = 1550 + Math.random() * 850;
    for (let i = 0; i < syllables; i++) {
      const st = t + i * (0.14 + Math.random() * 0.09);
      const dur = 0.08 + Math.random() * 0.06;
      const osc = ctx.createOscillator();
      const vib = ctx.createOscillator();
      const vibG = ctx.createGain();
      const g = ctx.createGain();

      osc.type = 'sine';
      const fStart = basePitch * (0.88 + Math.random() * 0.25);
      const fEnd = fStart * (Math.random() > 0.45 ? 1.18 : 0.84);
      osc.frequency.setValueAtTime(fStart, st);
      osc.frequency.exponentialRampToValueAtTime(fEnd, st + dur);

      vib.type = 'sine';
      vib.frequency.value = 24 + Math.random() * 14;
      vibG.gain.value = 38;
      vib.connect(vibG);
      vibG.connect(osc.frequency);

      g.gain.setValueAtTime(0.0005, st);
      g.gain.linearRampToValueAtTime(0.022 + Math.random() * 0.012, st + dur * 0.25);
      g.gain.exponentialRampToValueAtTime(0.0005, st + dur + 0.04);

      osc.connect(g);
      g.connect(airLp);
      osc.start(st);
      vib.start(st);
      osc.stop(st + dur + 0.05);
      vib.stop(st + dur + 0.05);
    }
  }

  public stopAmbience(): void {
    if (this.forestEventTimer !== null) {
      window.clearTimeout(this.forestEventTimer);
      this.forestEventTimer = null;
    }
    for (const s of this.ambienceSources) {
      try {
        s.stop();
        s.disconnect();
      } catch {
        // Ignore already stopped sources
      }
    }
    for (const n of this.ambienceNodes) {
      try {
        n.disconnect();
      } catch {
        // Ignore
      }
    }
    this.ambienceSources = [];
    this.ambienceNodes = [];
    this.ambienceGain = null;
    this.ambienceRunning = false;
  }

  public playStretch(tension: number): void {
    const nowMs = performance.now();
    if (nowMs - this.lastStretchTime < 115) return;
    this.lastStretchTime = nowMs;

    const ctx = this.ensureContext();
    if (!ctx || !this.woodCreakBuffer || !this.pinkNoiseBuffer) return;

    const t = ctx.currentTime;
    const clampedT = Math.max(0, Math.min(1, tension));
    const jitter = 0.92 + Math.random() * 0.16;

    // 1. Stressed hardwood creak (stick-slip grain impulses into dual wood body resonances)
    const creakSrc = ctx.createBufferSource();
    creakSrc.buffer = this.woodCreakBuffer;
    creakSrc.playbackRate.value = (0.72 + clampedT * 0.52) * jitter;

    const woodLow = ctx.createBiquadFilter();
    woodLow.type = 'bandpass';
    woodLow.frequency.setValueAtTime((265 + clampedT * 115) * jitter, t);
    woodLow.Q.value = 7.2;

    const woodHigh = ctx.createBiquadFilter();
    woodHigh.type = 'bandpass';
    woodHigh.frequency.setValueAtTime((690 + clampedT * 260) * jitter, t);
    woodHigh.Q.value = 8.8;

    const shaper = ctx.createWaveShaper();
    shaper.curve = this.satCurve;

    const creakGain = ctx.createGain();
    const vol = 0.08 + clampedT * 0.11;
    creakGain.gain.setValueAtTime(0.001, t);
    creakGain.gain.linearRampToValueAtTime(vol, t + 0.014);
    creakGain.gain.exponentialRampToValueAtTime(0.001, t + 0.105);

    creakSrc.connect(woodLow);
    creakSrc.connect(woodHigh);
    woodLow.connect(shaper);
    woodHigh.connect(shaper);
    shaper.connect(creakGain);
    creakGain.connect(this.outNode);

    const offset = Math.random() * 0.14;
    creakSrc.start(t, offset, 0.11);

    // 2. Taut leather & elastic rubber fiber friction strain
    const strainSrc = ctx.createBufferSource();
    strainSrc.buffer = this.pinkNoiseBuffer;
    const strainBp = ctx.createBiquadFilter();
    strainBp.type = 'bandpass';
    strainBp.frequency.setValueAtTime(1050 + clampedT * 920, t);
    strainBp.Q.value = 3.8;
    const strainGain = ctx.createGain();
    strainGain.gain.setValueAtTime(0.02 + clampedT * 0.032, t);
    strainGain.gain.exponentialRampToValueAtTime(0.001, t + 0.085);

    strainSrc.connect(strainBp);
    strainBp.connect(strainGain);
    strainGain.connect(this.outNode);
    strainSrc.start(t, Math.random() * 1.4, 0.09);
  }

  public playLaunch(birdType: BirdType): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.pinkNoiseBuffer || !this.whiteNoiseBuffer) return;
    const t = ctx.currentTime;

    // 1. Leather pouch snap + wood fork recoil thud
    const snap = ctx.createBufferSource();
    snap.buffer = this.whiteNoiseBuffer;
    const snapBp = ctx.createBiquadFilter();
    snapBp.type = 'bandpass';
    snapBp.frequency.setValueAtTime(1350, t);
    snapBp.frequency.exponentialRampToValueAtTime(380, t + 0.065);
    snapBp.Q.value = 1.6;
    const snapGain = ctx.createGain();
    snapGain.gain.setValueAtTime(0.24, t);
    snapGain.gain.exponentialRampToValueAtTime(0.001, t + 0.07);
    snap.connect(snapBp);
    snapBp.connect(snapGain);
    snapGain.connect(this.outNode);
    snap.start(t, Math.random() * 0.8, 0.075);

    // 2. Damped heavy elastic tension release thump (low-end band recoil, no toy twang)
    const band = ctx.createOscillator();
    const bandLp = ctx.createBiquadFilter();
    const bandGain = ctx.createGain();
    band.type = 'triangle';
    band.frequency.setValueAtTime(108, t);
    band.frequency.exponentialRampToValueAtTime(42, t + 0.14);
    bandLp.type = 'lowpass';
    bandLp.frequency.value = 260;
    bandGain.gain.setValueAtTime(0.26, t);
    bandGain.gain.exponentialRampToValueAtTime(0.001, t + 0.16);
    band.connect(bandLp);
    bandLp.connect(bandGain);
    bandGain.connect(this.outNode);
    band.start(t);
    band.stop(t + 0.17);

    // 3. Unique Hero Aerodynamic Whoosh & Vocal/Physical Signature
    const air = ctx.createBufferSource();
    air.buffer = this.pinkNoiseBuffer;
    const airBp = ctx.createBiquadFilter();
    airBp.type = 'bandpass';
    const airGain = ctx.createGain();

    if (birdType === 'red') {
      // Armored Crocodile: heavy scaled mass air rush + guttural low throat exhale
      airBp.frequency.setValueAtTime(260, t);
      airBp.frequency.exponentialRampToValueAtTime(640, t + 0.24);
      airBp.Q.value = 1.2;
      airGain.gain.setValueAtTime(0.22, t);
      airGain.gain.exponentialRampToValueAtTime(0.001, t + 0.28);

      const growl = ctx.createBufferSource();
      growl.buffer = this.pinkNoiseBuffer;
      const gBp = ctx.createBiquadFilter();
      gBp.type = 'bandpass';
      gBp.frequency.setValueAtTime(155, t + 0.02);
      gBp.frequency.exponentialRampToValueAtTime(98, t + 0.22);
      gBp.Q.value = 4.2;
      const gGain = ctx.createGain();
      gGain.gain.setValueAtTime(0.16, t + 0.02);
      gGain.gain.exponentialRampToValueAtTime(0.001, t + 0.24);
      growl.connect(gBp);
      gBp.connect(gGain);
      gGain.connect(this.outNode);
      growl.start(t + 0.02, Math.random(), 0.25);
    } else if (birdType === 'yellow') {
      // Arctic Wolf: fast razor-sharp air slice
      airBp.frequency.setValueAtTime(620, t);
      airBp.frequency.exponentialRampToValueAtTime(2200, t + 0.2);
      airBp.Q.value = 2.1;
      airGain.gain.setValueAtTime(0.22, t);
      airGain.gain.exponentialRampToValueAtTime(0.001, t + 0.24);
    } else if (birdType === 'black') {
      // Obsidian Bomb: dense heavy iron-like displacement whoosh + brief ember hiss
      airBp.frequency.setValueAtTime(170, t);
      airBp.frequency.exponentialRampToValueAtTime(410, t + 0.26);
      airBp.Q.value = 0.9;
      airGain.gain.setValueAtTime(0.28, t);
      airGain.gain.exponentialRampToValueAtTime(0.001, t + 0.3);

      const fuse = ctx.createBufferSource();
      fuse.buffer = this.whiteNoiseBuffer;
      const fuseHp = ctx.createBiquadFilter();
      fuseHp.type = 'highpass';
      fuseHp.frequency.value = 4200;
      const fuseG = ctx.createGain();
      fuseG.gain.setValueAtTime(0.032, t + 0.04);
      fuseG.gain.exponentialRampToValueAtTime(0.001, t + 0.28);
      fuse.connect(fuseHp);
      fuseHp.connect(fuseG);
      fuseG.connect(this.outNode);
      fuse.start(t + 0.04, Math.random(), 0.25);
    } else if (birdType === 'zeus') {
      // Thunder God: heavy cape snap + electrostatic static burst
      airBp.frequency.setValueAtTime(390, t);
      airBp.frequency.exponentialRampToValueAtTime(1250, t + 0.24);
      airBp.Q.value = 1.4;
      airGain.gain.setValueAtTime(0.24, t);
      airGain.gain.exponentialRampToValueAtTime(0.001, t + 0.28);

      const staticSrc = ctx.createBufferSource();
      staticSrc.buffer = this.woodCreakBuffer ?? this.whiteNoiseBuffer;
      const staticHp = ctx.createBiquadFilter();
      staticHp.type = 'highpass';
      staticHp.frequency.value = 2600;
      const staticG = ctx.createGain();
      staticG.gain.setValueAtTime(0.085, t + 0.02);
      staticG.gain.exponentialRampToValueAtTime(0.001, t + 0.16);
      staticSrc.connect(staticHp);
      staticHp.connect(staticG);
      staticG.connect(this.outNode);
      staticSrc.start(t + 0.02, 0, 0.16);
    } else {
      // Abyssal Specter: hollow cold draft + subtle obsidian whistle
      airBp.frequency.setValueAtTime(640, t);
      airBp.frequency.exponentialRampToValueAtTime(220, t + 0.3);
      airBp.Q.value = 2.6;
      airGain.gain.setValueAtTime(0.2, t);
      airGain.gain.exponentialRampToValueAtTime(0.001, t + 0.32);
    }

    air.connect(airBp);
    airBp.connect(airGain);
    airGain.connect(this.outNode);
    air.start(t, Math.random() * 1.1, 0.34);
  }

  public playAbility(birdType: BirdType): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.pinkNoiseBuffer || !this.whiteNoiseBuffer) return;
    const t = ctx.currentTime;

    if (birdType === 'red') {
      // Crocodile "Onda de Choque": Primal guttural roar + jaw-slam + ground pressure thud
      const slam = ctx.createOscillator();
      const slamGain = ctx.createGain();
      slam.type = 'sine';
      slam.frequency.setValueAtTime(118, t);
      slam.frequency.exponentialRampToValueAtTime(26, t + 0.32);
      slamGain.gain.setValueAtTime(0.46, t);
      slamGain.gain.exponentialRampToValueAtTime(0.001, t + 0.36);
      slam.connect(slamGain);
      slamGain.connect(this.outNode);
      slam.start(t);
      slam.stop(t + 0.38);

      // Dry jaw-snap crack at onset
      const jaw = ctx.createBufferSource();
      jaw.buffer = this.whiteNoiseBuffer;
      const jawBp = ctx.createBiquadFilter();
      jawBp.type = 'bandpass';
      jawBp.frequency.setValueAtTime(1150, t);
      jawBp.frequency.exponentialRampToValueAtTime(280, t + 0.08);
      jawBp.Q.value = 2.2;
      const jawGain = ctx.createGain();
      jawGain.gain.setValueAtTime(0.32, t);
      jawGain.gain.exponentialRampToValueAtTime(0.001, t + 0.09);
      jaw.connect(jawBp);
      jawBp.connect(jawGain);
      jawGain.connect(this.outNode);
      jaw.start(t, Math.random() * 0.5, 0.1);

      // Guttural crocodilian throat bellow (amplitude-modulated pink noise through dual formants)
      const bellow = ctx.createBufferSource();
      bellow.buffer = this.pinkNoiseBuffer;
      const f1 = ctx.createBiquadFilter();
      f1.type = 'bandpass';
      f1.frequency.setValueAtTime(165, t);
      f1.frequency.exponentialRampToValueAtTime(92, t + 0.44);
      f1.Q.value = 3.8;

      const f2 = ctx.createBiquadFilter();
      f2.type = 'bandpass';
      f2.frequency.setValueAtTime(390, t);
      f2.frequency.exponentialRampToValueAtTime(195, t + 0.44);
      f2.Q.value = 4.2;

      const mod = ctx.createOscillator();
      mod.type = 'sine';
      mod.frequency.value = 36;
      const modGain = ctx.createGain();
      modGain.gain.value = 0.12;

      const shaper = ctx.createWaveShaper();
      shaper.curve = this.satCurve;

      const bellowGain = ctx.createGain();
      bellowGain.gain.setValueAtTime(0.02, t);
      bellowGain.gain.linearRampToValueAtTime(0.34, t + 0.04);
      bellowGain.gain.exponentialRampToValueAtTime(0.001, t + 0.46);
      mod.connect(modGain);
      modGain.connect(bellowGain.gain);

      bellow.connect(f1);
      bellow.connect(f2);
      f1.connect(shaper);
      f2.connect(shaper);
      shaper.connect(bellowGain);
      bellowGain.connect(this.outNode);
      bellow.start(t, Math.random() * 0.9, 0.48);
      mod.start(t);
      mod.stop(t + 0.48);
      return;
    }

    if (birdType === 'yellow') {
      // Arctic Wolf "Impulso Supersónico": Mach-1 N-wave double sonic boom + tearing wind + snarl
      for (const offset of [0, 0.024]) {
        const st = t + offset;
        const boom = ctx.createOscillator();
        const boomGain = ctx.createGain();
        boom.type = 'sine';
        boom.frequency.setValueAtTime(135, st);
        boom.frequency.exponentialRampToValueAtTime(30, st + 0.12);
        boomGain.gain.setValueAtTime(0.34, st);
        boomGain.gain.exponentialRampToValueAtTime(0.001, st + 0.14);
        boom.connect(boomGain);
        boomGain.connect(this.outNode);
        boom.start(st);
        boom.stop(st + 0.15);

        const crack = ctx.createBufferSource();
        crack.buffer = this.whiteNoiseBuffer;
        const cBp = ctx.createBiquadFilter();
        cBp.type = 'bandpass';
        cBp.frequency.setValueAtTime(2150, st);
        cBp.frequency.exponentialRampToValueAtTime(340, st + 0.07);
        cBp.Q.value = 1.1;
        const cGain = ctx.createGain();
        cGain.gain.setValueAtTime(0.38, st);
        cGain.gain.exponentialRampToValueAtTime(0.001, st + 0.08);
        crack.connect(cBp);
        cBp.connect(cGain);
        cGain.connect(this.outNode);
        crack.start(st, Math.random() * 0.7, 0.09);
      }

      // Supersonic jet-stream tear + fierce lupine snarl
      const tear = ctx.createBufferSource();
      tear.buffer = this.pinkNoiseBuffer;
      const tBp = ctx.createBiquadFilter();
      tBp.type = 'bandpass';
      tBp.frequency.setValueAtTime(3400, t);
      tBp.frequency.exponentialRampToValueAtTime(360, t + 0.36);
      tBp.Q.value = 1.3;
      const tGain = ctx.createGain();
      tGain.gain.setValueAtTime(0.34, t);
      tGain.gain.exponentialRampToValueAtTime(0.001, t + 0.38);
      tear.connect(tBp);
      tBp.connect(tGain);
      tGain.connect(this.outNode);
      tear.start(t, Math.random() * 0.8, 0.4);

      const snarl = ctx.createBufferSource();
      snarl.buffer = this.pinkNoiseBuffer;
      const sBp = ctx.createBiquadFilter();
      sBp.type = 'bandpass';
      sBp.frequency.setValueAtTime(480, t + 0.02);
      sBp.frequency.exponentialRampToValueAtTime(220, t + 0.25);
      sBp.Q.value = 4.6;
      const sGain = ctx.createGain();
      sGain.gain.setValueAtTime(0.18, t + 0.02);
      sGain.gain.exponentialRampToValueAtTime(0.001, t + 0.26);
      snarl.connect(sBp);
      sBp.connect(sGain);
      sGain.connect(this.outNode);
      snarl.start(t + 0.02, Math.random() * 0.8, 0.26);
      return;
    }

    if (birdType === 'zeus') {
      // Stage 0 (0.00s): High-voltage stepped-leader arc crackle (waveshaped stick-slip bursts, zero synth beeps)
      const leader = ctx.createBufferSource();
      leader.buffer = this.woodCreakBuffer ?? this.whiteNoiseBuffer;
      leader.playbackRate.value = 1.85;
      const lBp = ctx.createBiquadFilter();
      lBp.type = 'bandpass';
      lBp.frequency.setValueAtTime(2900, t);
      lBp.frequency.exponentialRampToValueAtTime(780, t + 0.08);
      lBp.Q.value = 1.4;
      const lShaper = ctx.createWaveShaper();
      lShaper.curve = this.satCurve;
      const lGain = ctx.createGain();
      lGain.gain.setValueAtTime(0.28, t);
      lGain.gain.exponentialRampToValueAtTime(0.001, t + 0.085);
      leader.connect(lBp);
      lBp.connect(lShaper);
      lShaper.connect(lGain);
      lGain.connect(this.outNode);
      leader.start(t, 0, 0.09);

      // Stage 1 (0.065s): Cataclysmic Megabolt impact & atmospheric sky-to-earth thunderclap
      const tBolt = t + 0.065;
      const sub = ctx.createOscillator();
      const subGain = ctx.createGain();
      sub.type = 'sine';
      sub.frequency.setValueAtTime(155, tBolt);
      sub.frequency.exponentialRampToValueAtTime(22, tBolt + 0.88);
      subGain.gain.setValueAtTime(0.001, t);
      subGain.gain.setValueAtTime(0.56, tBolt);
      subGain.gain.exponentialRampToValueAtTime(0.001, tBolt + 0.94);
      sub.connect(subGain);
      subGain.connect(this.outNode);
      sub.start(tBolt);
      sub.stop(tBolt + 0.96);

      // Supersonic air-rupture crack
      const crackNoise = ctx.createBufferSource();
      crackNoise.buffer = this.whiteNoiseBuffer;
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(3600, tBolt);
      bp.frequency.exponentialRampToValueAtTime(240, tBolt + 0.45);
      bp.Q.value = 0.65;
      const cShaper = ctx.createWaveShaper();
      cShaper.curve = this.satCurve;
      const cGain = ctx.createGain();
      cGain.gain.setValueAtTime(0.52, tBolt);
      cGain.gain.exponentialRampToValueAtTime(0.001, tBolt + 0.5);
      crackNoise.connect(bp);
      bp.connect(cShaper);
      cShaper.connect(cGain);
      cGain.connect(this.outNode);
      crackNoise.start(tBolt, Math.random() * 0.4, 0.52);

      // Stages 2 & 3 (0.155s & 0.260s): Electrostatic chain-arc crack snaps
      for (const [offset, freq] of [
        [0.155, 2350],
        [0.26, 1850],
      ] as const) {
        const tChain = t + offset;
        const whip = ctx.createBufferSource();
        whip.buffer = this.woodCreakBuffer ?? this.whiteNoiseBuffer;
        whip.playbackRate.value = 1.65;
        const wBp = ctx.createBiquadFilter();
        wBp.type = 'bandpass';
        wBp.frequency.setValueAtTime(freq, tChain);
        wBp.frequency.exponentialRampToValueAtTime(320, tChain + 0.11);
        wBp.Q.value = 1.3;
        const wGain = ctx.createGain();
        wGain.gain.setValueAtTime(0.28, tChain);
        wGain.gain.exponentialRampToValueAtTime(0.001, tChain + 0.13);
        whip.connect(wBp);
        wBp.connect(wGain);
        wGain.connect(this.outNode);
        whip.start(tChain, 0.02, 0.14);
      }

      // Rolling 1.9s mountain valley thunder rumble with secondary pressure swells
      const rumble = ctx.createBufferSource();
      rumble.buffer = this.pinkNoiseBuffer;
      rumble.loop = true;
      const lp = ctx.createBiquadFilter();
      lp.type = 'lowpass';
      lp.frequency.setValueAtTime(280, tBolt);
      lp.frequency.exponentialRampToValueAtTime(64, tBolt + 1.9);
      lp.Q.value = 1.2;
      const rGain = ctx.createGain();
      rGain.gain.setValueAtTime(0.01, tBolt);
      rGain.gain.linearRampToValueAtTime(0.46, tBolt + 0.08);
      rGain.gain.linearRampToValueAtTime(0.21, tBolt + 0.34);
      rGain.gain.linearRampToValueAtTime(0.36, tBolt + 0.48);
      rGain.gain.linearRampToValueAtTime(0.15, tBolt + 0.76);
      rGain.gain.linearRampToValueAtTime(0.24, tBolt + 0.92);
      rGain.gain.exponentialRampToValueAtTime(0.001, tBolt + 1.92);
      rumble.connect(lp);
      lp.connect(rGain);
      rGain.connect(this.outNode);
      rumble.start(tBolt);
      rumble.stop(tBolt + 1.95);
      return;
    }

    if (birdType === 'specter') {
      // Grieta Abisal: Vacuum wind implosion + tectonic obsidian strain -> rupture & glass shards
      // Stage 1 (0..0.34s): Rising vacuum air suction
      const suction = ctx.createBufferSource();
      suction.buffer = this.pinkNoiseBuffer;
      const sBp = ctx.createBiquadFilter();
      sBp.type = 'bandpass';
      sBp.frequency.setValueAtTime(140, t);
      sBp.frequency.exponentialRampToValueAtTime(860, t + 0.33);
      sBp.Q.value = 2.4;
      const sGain = ctx.createGain();
      sGain.gain.setValueAtTime(0.03, t);
      sGain.gain.exponentialRampToValueAtTime(0.34, t + 0.33);
      sGain.gain.exponentialRampToValueAtTime(0.001, t + 0.44);
      suction.connect(sBp);
      sBp.connect(sGain);
      sGain.connect(this.outNode);
      suction.start(t, Math.random() * 0.5, 0.46);

      // Subterranean obsidian strain swell
      const strain = ctx.createOscillator();
      const strainG = ctx.createGain();
      strain.type = 'sine';
      strain.frequency.setValueAtTime(42, t);
      strain.frequency.exponentialRampToValueAtTime(118, t + 0.33);
      strainG.gain.setValueAtTime(0.05, t);
      strainG.gain.exponentialRampToValueAtTime(0.34, t + 0.33);
      strainG.gain.exponentialRampToValueAtTime(0.001, t + 0.42);
      strain.connect(strainG);
      strainG.connect(this.outNode);
      strain.start(t);
      strain.stop(t + 0.44);

      // Stage 2 (0.34s): Hollow dimensional collapse + obsidian shard burst + cold wind gale
      const tRupture = t + 0.34;
      const collapse = ctx.createOscillator();
      const colG = ctx.createGain();
      collapse.type = 'sine';
      collapse.frequency.setValueAtTime(105, tRupture);
      collapse.frequency.exponentialRampToValueAtTime(24, tRupture + 0.42);
      colG.gain.setValueAtTime(0.42, tRupture);
      colG.gain.exponentialRampToValueAtTime(0.001, tRupture + 0.46);
      collapse.connect(colG);
      colG.connect(this.outNode);
      collapse.start(tRupture);
      collapse.stop(tRupture + 0.48);

      // Obsidian crystalline fracture burst (high-Q damped filtered noise pings, no toy sine notes)
      for (let i = 0; i < 6; i++) {
        const st = tRupture + i * 0.022;
        const shard = ctx.createBufferSource();
        shard.buffer = this.whiteNoiseBuffer;
        const shBp = ctx.createBiquadFilter();
        shBp.type = 'bandpass';
        shBp.frequency.value = 1750 + i * 480 + Math.random() * 260;
        shBp.Q.value = 18;
        const shG = ctx.createGain();
        shG.gain.setValueAtTime(0.16, st);
        shG.gain.exponentialRampToValueAtTime(0.001, st + 0.24);
        shard.connect(shBp);
        shBp.connect(shG);
        shG.connect(this.outNode);
        shard.start(st, Math.random() * 0.8, 0.25);
      }

      // Cold ghostly abyssal gale tail
      const gale = ctx.createBufferSource();
      gale.buffer = this.pinkNoiseBuffer;
      const gBp = ctx.createBiquadFilter();
      gBp.type = 'bandpass';
      gBp.frequency.setValueAtTime(560, tRupture);
      gBp.frequency.exponentialRampToValueAtTime(175, tRupture + 0.88);
      gBp.Q.value = 3.2;
      const gGain = ctx.createGain();
      gGain.gain.setValueAtTime(0.28, tRupture);
      gGain.gain.exponentialRampToValueAtTime(0.001, tRupture + 0.92);
      gale.connect(gBp);
      gBp.connect(gGain);
      gGain.connect(this.outNode);
      gale.start(tRupture, Math.random() * 0.6, 0.95);
      return;
    }

    // Black Bird ("Explosión Radial")
    this.playExplosion(1.15);
  }

  public playExplosion(scale = 1): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.pinkNoiseBuffer || !this.whiteNoiseBuffer) return;
    const t = ctx.currentTime;
    const s = Math.max(0.6, Math.min(1.4, scale));

    // 1. Crisp supersonic shockfront transient
    const crack = ctx.createBufferSource();
    crack.buffer = this.whiteNoiseBuffer;
    const cBp = ctx.createBiquadFilter();
    cBp.type = 'bandpass';
    cBp.frequency.setValueAtTime(1950, t);
    cBp.frequency.exponentialRampToValueAtTime(220, t + 0.14);
    cBp.Q.value = 0.85;
    const cShaper = ctx.createWaveShaper();
    cShaper.curve = this.satCurve;
    const cGain = ctx.createGain();
    cGain.gain.setValueAtTime(0.46 * s, t);
    cGain.gain.exponentialRampToValueAtTime(0.001, t + 0.16);
    crack.connect(cBp);
    cBp.connect(cShaper);
    cShaper.connect(cGain);
    cGain.connect(this.outNode);
    crack.start(t, Math.random() * 0.6, 0.18);

    // 2. Chest-punching sub-bass detonation pressure wave
    const sub = ctx.createOscillator();
    const subGain = ctx.createGain();
    sub.type = 'sine';
    sub.frequency.setValueAtTime(118, t);
    sub.frequency.exponentialRampToValueAtTime(22, t + 0.64 * s);
    subGain.gain.setValueAtTime(0.54 * s, t);
    subGain.gain.exponentialRampToValueAtTime(0.001, t + 0.72 * s);
    sub.connect(subGain);
    subGain.connect(this.outNode);
    sub.start(t);
    sub.stop(t + 0.74 * s);

    // 3. Turbulent fireball combustion roar (modulated lowpass pink noise)
    const roar = ctx.createBufferSource();
    roar.buffer = this.pinkNoiseBuffer;
    const rLp = ctx.createBiquadFilter();
    rLp.type = 'lowpass';
    rLp.frequency.setValueAtTime(2400, t);
    rLp.frequency.exponentialRampToValueAtTime(135, t + 0.92 * s);
    rLp.Q.value = 0.95;

    const turb = ctx.createOscillator();
    turb.type = 'sine';
    turb.frequency.value = 19;
    const turbG = ctx.createGain();
    turbG.gain.value = 0.08 * s;

    const rGain = ctx.createGain();
    rGain.gain.setValueAtTime(0.44 * s, t + 0.01);
    rGain.gain.exponentialRampToValueAtTime(0.001, t + 0.98 * s);
    turb.connect(turbG);
    turbG.connect(rGain.gain);

    roar.connect(rLp);
    rLp.connect(rGain);
    rGain.connect(this.outNode);
    roar.start(t, Math.random() * 0.5, 1.0 * s);
    turb.start(t);
    turb.stop(t + 1.0 * s);

    // 4. Flying shrapnel & falling dirt/stone debris rain
    const gritCount = 4;
    for (let i = 0; i < gritCount; i++) {
      const dt = t + 0.14 + i * (0.08 + Math.random() * 0.09);
      const grit = ctx.createBufferSource();
      grit.buffer = this.whiteNoiseBuffer;
      const gBp = ctx.createBiquadFilter();
      gBp.type = 'bandpass';
      gBp.frequency.value = 480 + Math.random() * 750;
      gBp.Q.value = 1.8;
      const gGain = ctx.createGain();
      gGain.gain.setValueAtTime(0.11 * s, dt);
      gGain.gain.exponentialRampToValueAtTime(0.001, dt + 0.11);
      grit.connect(gBp);
      gBp.connect(gGain);
      gGain.connect(this.outNode);
      grit.start(dt, Math.random() * 0.9, 0.12);
    }
  }

  public playImpact(
    material: BlockMaterialType | 'pig' | 'ground' | undefined,
    intensity: number,
    destroyed: boolean,
  ): void {
    const nowMs = performance.now();
    const matKey = `${material ?? 'stone'}:${destroyed ? 1 : 0}`;
    if (!destroyed && nowMs - this.lastImpactTime < 22) return;
    if (nowMs - (this.lastImpactByMaterial[matKey] ?? 0) < (destroyed ? 28 : 48)) return;
    this.lastImpactTime = nowMs;
    this.lastImpactByMaterial[matKey] = nowMs;

    const ctx = this.ensureContext();
    if (!ctx || !this.pinkNoiseBuffer || !this.whiteNoiseBuffer) return;
    const t = ctx.currentTime;
    const vol = Math.min(0.36, Math.max(0.045, intensity * 0.28));
    const jitter = 0.9 + Math.random() * 0.2;

    if (material === 'glass') {
      // Realistic pane crack & multi-shard crystalline shatter (high-Q damped noise modes, zero pure sine beeps)
      const snap = ctx.createBufferSource();
      snap.buffer = this.whiteNoiseBuffer;
      const snapHp = ctx.createBiquadFilter();
      snapHp.type = 'highpass';
      snapHp.frequency.value = 3400;
      const snapG = ctx.createGain();
      snapG.gain.setValueAtTime(vol * (destroyed ? 0.95 : 0.45), t);
      snapG.gain.exponentialRampToValueAtTime(0.001, t + (destroyed ? 0.09 : 0.035));
      snap.connect(snapHp);
      snapHp.connect(snapG);
      snapG.connect(this.outNode);
      snap.start(t, Math.random() * 0.8, 0.1);

      const shards = destroyed ? 8 : 3;
      for (let i = 0; i < shards; i++) {
        const st = t + i * (destroyed ? 0.014 + Math.random() * 0.016 : 0.008);
        const src = ctx.createBufferSource();
        src.buffer = this.whiteNoiseBuffer;
        const bp = ctx.createBiquadFilter();
        bp.type = 'bandpass';
        bp.frequency.value = (2150 + i * 540 + Math.random() * 480) * jitter;
        bp.Q.value = 20 + Math.random() * 10;
        const g = ctx.createGain();
        g.gain.setValueAtTime(vol * (destroyed ? 0.42 : 0.24), st);
        g.gain.exponentialRampToValueAtTime(0.001, st + (destroyed ? 0.16 + Math.random() * 0.08 : 0.065));
        src.connect(bp);
        bp.connect(g);
        g.connect(this.outNode);
        src.start(st, Math.random() * 0.8, 0.26);
      }
      return;
    }

    if (material === 'wood') {
      // Dry hardwood knock + splintering breakage cracks
      for (const [freq, q, gMult] of [
        [215 * jitter, 5.2, 0.85],
        [540 * jitter, 6.4, 0.55],
      ] as const) {
        const knock = ctx.createBufferSource();
        knock.buffer = this.pinkNoiseBuffer;
        const bp = ctx.createBiquadFilter();
        bp.type = 'bandpass';
        bp.frequency.value = freq;
        bp.Q.value = q;
        const g = ctx.createGain();
        g.gain.setValueAtTime(vol * gMult, t);
        g.gain.exponentialRampToValueAtTime(0.001, t + 0.068);
        knock.connect(bp);
        bp.connect(g);
        g.connect(this.outNode);
        knock.start(t, Math.random() * 0.9, 0.08);
      }

      if (destroyed && this.woodCreakBuffer) {
        // 3 staggered dry timber splinter cracks
        const splinters = 3;
        for (let i = 0; i < splinters; i++) {
          const st = t + i * (0.018 + Math.random() * 0.018);
          const spl = ctx.createBufferSource();
          spl.buffer = this.woodCreakBuffer;
          spl.playbackRate.value = (1.15 + Math.random() * 0.55) * jitter;
          const bp = ctx.createBiquadFilter();
          bp.type = 'bandpass';
          bp.frequency.value = (920 + i * 280) * jitter;
          bp.Q.value = 3.2;
          const g = ctx.createGain();
          g.gain.setValueAtTime(vol * 0.72, st);
          g.gain.exponentialRampToValueAtTime(0.001, st + 0.09);
          spl.connect(bp);
          bp.connect(g);
          g.connect(this.outNode);
          spl.start(st, Math.random() * 0.12, 0.1);
        }
      }
      return;
    }

    if (material === 'metal') {
      // Forged steel & iron clang: crisp metallic contact click + asymmetric inharmonic bell partials + iron thump
      const clack = ctx.createBufferSource();
      clack.buffer = this.whiteNoiseBuffer;
      const cBp = ctx.createBiquadFilter();
      cBp.type = 'bandpass';
      cBp.frequency.value = 2400 * jitter;
      cBp.Q.value = 1.8;
      const cG = ctx.createGain();
      cG.gain.setValueAtTime(vol * 0.7, t);
      cG.gain.exponentialRampToValueAtTime(0.001, t + 0.04);
      clack.connect(cBp);
      cBp.connect(cG);
      cG.connect(this.outNode);
      clack.start(t, Math.random() * 0.8, 0.045);

      const thump = ctx.createOscillator();
      const thumpG = ctx.createGain();
      thump.type = 'sine';
      thump.frequency.setValueAtTime(92 * jitter, t);
      thump.frequency.exponentialRampToValueAtTime(38, t + 0.12);
      thumpG.gain.setValueAtTime(vol * 0.65, t);
      thumpG.gain.exponentialRampToValueAtTime(0.001, t + 0.14);
      thump.connect(thumpG);
      thumpG.connect(this.outNode);
      thump.start(t);
      thump.stop(t + 0.15);

      const partials = destroyed ? [262, 678, 1190, 1940] : [335, 812, 1410, 2240];
      const dur = destroyed ? 0.52 : 0.28;
      partials.forEach((f, idx) => {
        const osc = ctx.createOscillator();
        const g = ctx.createGain();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(f * jitter, t);
        const pDecay = dur / (1 + idx * 0.45);
        g.gain.setValueAtTime(vol * (0.34 / (1 + idx * 0.65)), t);
        g.gain.exponentialRampToValueAtTime(0.001, t + pDecay);
        osc.connect(g);
        g.connect(this.outNode);
        osc.start(t);
        osc.stop(t + pDecay + 0.02);
      });
      return;
    }

    // Heavy granite stone or solid ground impact + crumbling gravel cascade
    const thud = ctx.createOscillator();
    const thudG = ctx.createGain();
    thud.type = 'sine';
    thud.frequency.setValueAtTime((material === 'ground' ? 78 : 96) * jitter, t);
    thud.frequency.exponentialRampToValueAtTime(28, t + 0.16);
    thudG.gain.setValueAtTime(vol * 1.15, t);
    thudG.gain.exponentialRampToValueAtTime(0.001, t + 0.18);
    thud.connect(thudG);
    thudG.connect(this.outNode);
    thud.start(t);
    thud.stop(t + 0.2);

    const crunch = ctx.createBufferSource();
    crunch.buffer = this.pinkNoiseBuffer;
    const cBp = ctx.createBiquadFilter();
    cBp.type = 'bandpass';
    cBp.frequency.setValueAtTime(480 * jitter, t);
    cBp.frequency.exponentialRampToValueAtTime(190, t + 0.12);
    cBp.Q.value = 1.2;
    const cG = ctx.createGain();
    cG.gain.setValueAtTime(vol * 0.72, t);
    cG.gain.exponentialRampToValueAtTime(0.001, t + 0.14);
    crunch.connect(cBp);
    cBp.connect(cG);
    cG.connect(this.outNode);
    crunch.start(t, Math.random() * 0.7, 0.15);

    if (destroyed) {
      for (let i = 0; i < 4; i++) {
        const st = t + 0.035 + i * (0.042 + Math.random() * 0.035);
        const rubble = ctx.createBufferSource();
        rubble.buffer = this.whiteNoiseBuffer;
        const rBp = ctx.createBiquadFilter();
        rBp.type = 'bandpass';
        rBp.frequency.value = (820 - i * 130) * jitter;
        rBp.Q.value = 1.7;
        const rG = ctx.createGain();
        rG.gain.setValueAtTime(vol * (0.45 - i * 0.07), st);
        rG.gain.exponentialRampToValueAtTime(0.001, st + 0.09);
        rubble.connect(rBp);
        rBp.connect(rG);
        rG.connect(this.outNode);
        rubble.start(st, Math.random() * 0.8, 0.1);
      }
    }
  }

  public playJointSnap(
    material: BlockMaterialType | 'pig' | 'ground' | undefined,
    intensity: number,
  ): void {
    const nowMs = performance.now();
    if (nowMs - this.lastJointSnapTime < 55) return;
    this.lastJointSnapTime = nowMs;

    const ctx = this.ensureContext();
    if (!ctx || !this.pinkNoiseBuffer) return;
    const t = ctx.currentTime;
    const vol = Math.min(0.24, Math.max(0.05, intensity * 0.18));

    if (material === 'wood' && this.woodCreakBuffer) {
      const snap = ctx.createBufferSource();
      snap.buffer = this.woodCreakBuffer;
      snap.playbackRate.value = 1.25 + Math.random() * 0.35;
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.value = 880 + Math.random() * 260;
      bp.Q.value = 3.5;
      const g = ctx.createGain();
      g.gain.setValueAtTime(vol, t);
      g.gain.exponentialRampToValueAtTime(0.001, t + 0.095);
      snap.connect(bp);
      bp.connect(g);
      g.connect(this.outNode);
      snap.start(t, Math.random() * 0.1, 0.1);
      return;
    }

    // Dry stone mortar fracture / steel bolt shear
    const src = ctx.createBufferSource();
    src.buffer = this.whiteNoiseBuffer ?? this.pinkNoiseBuffer;
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(material === 'metal' ? 1950 : 620, t);
    bp.frequency.exponentialRampToValueAtTime(material === 'metal' ? 680 : 210, t + 0.09);
    bp.Q.value = material === 'metal' ? 4.5 : 1.8;
    const g = ctx.createGain();
    g.gain.setValueAtTime(vol, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.1);
    src.connect(bp);
    bp.connect(g);
    g.connect(this.outNode);
    src.start(t, Math.random() * 0.7, 0.11);
  }

  public playPigPop(): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.pinkNoiseBuffer) return;
    const t = ctx.currentTime;

    // Dense organic body thump + earthy air puff + brief natural low boar grunt (zero cartoon sine bloop)
    const thump = ctx.createOscillator();
    const thumpG = ctx.createGain();
    thump.type = 'sine';
    thump.frequency.setValueAtTime(98, t);
    thump.frequency.exponentialRampToValueAtTime(36, t + 0.1);
    thumpG.gain.setValueAtTime(0.28, t);
    thumpG.gain.exponentialRampToValueAtTime(0.001, t + 0.11);
    thump.connect(thumpG);
    thumpG.connect(this.outNode);
    thump.start(t);
    thump.stop(t + 0.12);

    const puff = ctx.createBufferSource();
    puff.buffer = this.pinkNoiseBuffer;
    const pBp = ctx.createBiquadFilter();
    pBp.type = 'bandpass';
    pBp.frequency.setValueAtTime(520, t);
    pBp.frequency.exponentialRampToValueAtTime(190, t + 0.11);
    pBp.Q.value = 1.4;
    const pGain = ctx.createGain();
    pGain.gain.setValueAtTime(0.24, t);
    pGain.gain.exponentialRampToValueAtTime(0.001, t + 0.12);
    puff.connect(pBp);
    pBp.connect(pGain);
    pGain.connect(this.outNode);
    puff.start(t, Math.random() * 0.7, 0.13);

    // Subtle muffled grunt formant
    const grunt = ctx.createBufferSource();
    grunt.buffer = this.pinkNoiseBuffer;
    const gBp = ctx.createBiquadFilter();
    gBp.type = 'bandpass';
    gBp.frequency.setValueAtTime(165, t + 0.015);
    gBp.frequency.exponentialRampToValueAtTime(105, t + 0.12);
    gBp.Q.value = 5.0;
    const gGain = ctx.createGain();
    gGain.gain.setValueAtTime(0.14, t + 0.015);
    gGain.gain.exponentialRampToValueAtTime(0.001, t + 0.13);
    grunt.connect(gBp);
    gBp.connect(gGain);
    gGain.connect(this.outNode);
    grunt.start(t + 0.015, Math.random() * 0.8, 0.12);
  }

  public playVictory(): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.pinkNoiseBuffer) return;
    const t = ctx.currentTime;

    // Resonant war-drum strike + warm alpine brass horn fifth chord (zero arcade square/triangle beeps)
    const drum = ctx.createOscillator();
    const drumG = ctx.createGain();
    drum.type = 'sine';
    drum.frequency.setValueAtTime(92, t);
    drum.frequency.exponentialRampToValueAtTime(38, t + 0.35);
    drumG.gain.setValueAtTime(0.38, t);
    drumG.gain.exponentialRampToValueAtTime(0.001, t + 0.42);
    drum.connect(drumG);
    drumG.connect(this.outNode);
    drum.start(t);
    drum.stop(t + 0.44);

    // Warm horn ensemble (D3 + A3 + D4, softly low-passed & detuned)
    const freqs = [146.83, 220.0, 293.66];
    freqs.forEach((f, idx) => {
      const start = t + 0.06 + idx * 0.09;
      for (const detune of [-4, 4]) {
        const horn = ctx.createOscillator();
        const lp = ctx.createBiquadFilter();
        const g = ctx.createGain();
        horn.type = 'sawtooth';
        horn.frequency.setValueAtTime(f, start);
        horn.detune.value = detune;
        lp.type = 'lowpass';
        lp.frequency.setValueAtTime(420, start);
        lp.frequency.linearRampToValueAtTime(780, start + 0.18);
        lp.frequency.exponentialRampToValueAtTime(360, start + 1.25);
        g.gain.setValueAtTime(0.001, start);
        g.gain.linearRampToValueAtTime(0.065, start + 0.14);
        g.gain.exponentialRampToValueAtTime(0.001, start + 1.35);
        horn.connect(lp);
        lp.connect(g);
        g.connect(this.outNode);
        horn.start(start);
        horn.stop(start + 1.38);
      }
    });
  }

  public playDefeat(): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.pinkNoiseBuffer) return;
    const t = ctx.currentTime;

    // Deep somber kettle thud + cold mountain valley wind gust + distant low horn sigh
    const drum = ctx.createOscillator();
    const drumG = ctx.createGain();
    drum.type = 'sine';
    drum.frequency.setValueAtTime(74, t);
    drum.frequency.exponentialRampToValueAtTime(30, t + 0.48);
    drumG.gain.setValueAtTime(0.32, t);
    drumG.gain.exponentialRampToValueAtTime(0.001, t + 0.54);
    drum.connect(drumG);
    drumG.connect(this.outNode);
    drum.start(t);
    drum.stop(t + 0.56);

    const wind = ctx.createBufferSource();
    wind.buffer = this.pinkNoiseBuffer;
    const wBp = ctx.createBiquadFilter();
    wBp.type = 'bandpass';
    wBp.frequency.setValueAtTime(360, t);
    wBp.frequency.exponentialRampToValueAtTime(125, t + 1.1);
    wBp.Q.value = 1.5;
    const wG = ctx.createGain();
    wG.gain.setValueAtTime(0.18, t);
    wG.gain.exponentialRampToValueAtTime(0.001, t + 1.15);
    wind.connect(wBp);
    wBp.connect(wG);
    wG.connect(this.outNode);
    wind.start(t, Math.random() * 0.5, 1.2);

    const horn = ctx.createOscillator();
    const lp = ctx.createBiquadFilter();
    const hG = ctx.createGain();
    horn.type = 'sawtooth';
    horn.frequency.setValueAtTime(164.81, t + 0.08);
    horn.frequency.linearRampToValueAtTime(146.83, t + 0.85);
    lp.type = 'lowpass';
    lp.frequency.value = 380;
    hG.gain.setValueAtTime(0.001, t + 0.08);
    hG.gain.linearRampToValueAtTime(0.06, t + 0.22);
    hG.gain.exponentialRampToValueAtTime(0.001, t + 1.05);
    horn.connect(lp);
    lp.connect(hG);
    hG.connect(this.outNode);
    horn.start(t + 0.08);
    horn.stop(t + 1.08);
  }

  public dispose(): void {
    this.disposed = true;
    this.ambienceActive = false;
    this.stopAmbience();
    if (this.masterGain) {
      try {
        this.masterGain.disconnect();
      } catch {
        // Ignore
      }
      this.masterGain = null;
    }
    if (this.masterLimiter) {
      try {
        this.masterLimiter.disconnect();
      } catch {
        // Ignore
      }
      this.masterLimiter = null;
    }
    if (this.ctx) {
      void this.ctx.close().catch(() => {});
      this.ctx = null;
    }
  }
}
