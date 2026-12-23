/*
 * This file is part of Betaflight.
 *
 * Betaflight is free software. You can redistribute this software
 * and/or modify this software under the terms of the GNU General
 * Public License as published by the Free Software Foundation,
 * either version 3 of the License, or (at your option) any later
 * version.
 *
 * Betaflight is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 *
 * See the GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public
 * License along with this software.
 *
 * If not, see <http://www.gnu.org/licenses/>.
 */

import { describe, expect, it } from "vitest";
import {
    computeSensitivity,
    openLoopResponse,
    PHASE_MARGIN_PRESETS,
    recommendGains,
    type DLoopResponse,
    type TransferFunction,
} from "../../src/js/blackbox/spectral_analysis";
import { computeAxisResult } from "../../src/composables/useAutotune";

/*
 * Betaflight runs P and I on the error and D on the gyro:
 *   u = C_PI*(sp - y) - C_D*y,  y = G*u
 * The measured T = sp -> y gives Le = T/(1-T) = G*C_PI/(1+G*C_D). The loop that
 * decides stability is L = G*(C_PI + C_D) = Le*(1+A) + A, with A = G*C_D.
 * Every expected value here comes from the analytic G, C_PI and C_D.
 */

type Cx = { re: number; im: number };
const cx = (re: number, im = 0): Cx => ({ re, im });
const add = (a: Cx, b: Cx) => cx(a.re + b.re, a.im + b.im);
const sub = (a: Cx, b: Cx) => cx(a.re - b.re, a.im - b.im);
const mul = (a: Cx, b: Cx) => cx(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
const div = (a: Cx, b: Cx) => {
    const d = b.re * b.re + b.im * b.im;
    return cx((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d);
};
const abs = (a: Cx) => Math.hypot(a.re, a.im);
const deg = (a: Cx) => (Math.atan2(a.im, a.re) * 180) / Math.PI;
const expj = (phi: number) => cx(Math.cos(phi), Math.sin(phi));
const wrap = (d: number) => ((((d + 180) % 360) + 360) % 360) - 180;

const SLIDERS = {
    piGain: 1,
    iGain: 1,
    dGain: 1,
    masterMultiplier: 1,
    feedforwardGain: 1,
    dtermFilterMultiplier: 1,
};

interface Loop {
    k: number; // integrator gain of the plant
    motorTau: number; // s
    delay: number; // s
    iHz: number; // PI zero
    kd: number; // s, relative to Kp = 1
    dCutHz: number; // D-term PT1
}

function response(p: Loop, f: number) {
    const s = cx(0, 2 * Math.PI * f);
    const g = mul(div(cx(p.k), mul(s, add(cx(1), mul(s, cx(p.motorTau))))), expj(-2 * Math.PI * f * p.delay));
    const cPi = add(cx(1), div(cx(2 * Math.PI * p.iHz), s));
    const cD = div(mul(s, cx(p.kd)), add(cx(1), mul(s, cx(1 / (2 * Math.PI * p.dCutHz)))));
    const a = mul(g, cD);
    const l = add(mul(g, cPi), a);
    const le = div(mul(g, cPi), add(cx(1), a));
    const t = div(mul(g, cPi), add(cx(1), l));
    return { a, l, le, t };
}

/** First 0 dB crossing and margin, and the peak sensitivity, from 2 Hz up. */
function truth(open: (f: number) => Cx, maxHz = 500, step = 0.02) {
    let offset = 0;
    let lastPhase: number | undefined;
    let lastMag = 0;
    let crossover = NaN;
    let margin = NaN;
    let peak = 0;
    for (let f = 2; f <= maxHz; f += step) {
        const h = open(f);
        const mag = abs(h);
        let phase = deg(h) + offset;
        if (lastPhase !== undefined) {
            const fixed = lastPhase + wrap(phase - lastPhase);
            offset += fixed - phase;
            phase = fixed;
        }
        if (Number.isNaN(crossover) && lastMag > 1 && mag <= 1) {
            crossover = f;
            margin = 180 + phase;
        }
        peak = Math.max(peak, 1 / abs(add(cx(1), h)));
        lastPhase = phase;
        lastMag = mag;
    }
    return { crossover, margin, peak };
}

const BIN_HZ = 0.25;
const NUM_BINS = 2001; // 0..500 Hz

function analytic(p: Loop) {
    const frequencies = new Float64Array(NUM_BINS);
    const magnitude = new Float64Array(NUM_BINS);
    const phase = new Float64Array(NUM_BINS);
    const coherence = new Float64Array(NUM_BINS).fill(1);
    const hReal = new Float64Array(NUM_BINS);
    const hImag = new Float64Array(NUM_BINS);
    const dLoop: DLoopResponse = {
        hReal: new Float64Array(NUM_BINS),
        hImag: new Float64Array(NUM_BINS),
        coherence: new Float64Array(NUM_BINS).fill(1),
    };
    hReal[0] = 1;
    for (let k = 1; k < NUM_BINS; k++) {
        const f = k * BIN_HZ;
        const r = response(p, f);
        frequencies[k] = f;
        hReal[k] = r.t.re;
        hImag[k] = r.t.im;
        magnitude[k] = 20 * Math.log10(abs(r.t));
        phase[k] = deg(r.t);
        dLoop.hReal[k] = r.a.re;
        dLoop.hImag[k] = r.a.im;
    }
    const tf: TransferFunction = { frequencies, magnitude, phase, coherence, hReal, hImag, numSegments: 16 };
    return { tf, dLoop };
}

const LOOPS: Record<string, Loop> = {
    // full-loop margin about 36 deg while Le shows about 65 deg
    hidden: { k: 200, motorTau: 0.03, delay: 0.004, iHz: 1.5, kd: 0.02, dCutHz: 80 },
    moderate: { k: 150, motorTau: 0.008, delay: 0.003, iHz: 2, kd: 0.012, dCutHz: 100 },
    stiff: { k: 130, motorTau: 0.006, delay: 0.002, iHz: 2, kd: 0.008, dCutHz: 150 },
};

describe("the full loop from T and the D loop", () => {
    it("has a fixture where Le hides a much smaller margin", () => {
        const l = truth((f) => response(LOOPS.hidden, f).l);
        const le = truth((f) => response(LOOPS.hidden, f).le);
        expect(l.margin).toBeGreaterThan(30);
        expect(l.margin).toBeLessThan(40);
        expect(le.margin).toBeGreaterThan(60);
        expect(l.crossover).toBeGreaterThan(15);
    });

    for (const [name, p] of Object.entries(LOOPS)) {
        it(`openLoopResponse returns L bin by bin (${name})`, () => {
            const { tf, dLoop } = analytic(p);
            const open = openLoopResponse(tf, dLoop);
            expect(tf.frequencies[open.startIndex]).toBeGreaterThanOrEqual(2);
            for (let k = 8; k < NUM_BINS; k++) {
                const want = response(p, k * BIN_HZ).l;
                expect(Math.abs(open.magnitude[k] / abs(want) - 1)).toBeLessThan(1e-6);
                expect(Math.abs(wrap(open.phase[k] - deg(want)))).toBeLessThan(1e-4);
            }
        });

        it(`reports the margins of both loops (${name})`, () => {
            const { tf, dLoop } = analytic(p);
            const l = truth((f) => response(p, f).l);
            const le = truth((f) => response(p, f).le);
            const { analysis } = recommendGains(tf, SLIDERS, 60, dLoop);
            const old = recommendGains(tf, SLIDERS, 60).analysis;

            expect(Math.abs(analysis.phaseMarginDeg - l.margin)).toBeLessThan(0.5);
            expect(Math.abs(analysis.openLoopCrossoverHz - l.crossover)).toBeLessThan(0.3);
            expect(Math.abs(analysis.piPhaseMarginDeg - le.margin)).toBeLessThan(0.5);
            for (const key of ["targetCrossoverHz", "loopDelayMs", "maxAchievablePhaseMarginDeg"] as const) {
                expect(analysis[key]).toEqual(old[key]);
            }
        });

        it(`computeSensitivity is 1/(1+L) (${name})`, () => {
            const { tf, dLoop } = analytic(p);
            const l = truth((f) => response(p, f).l);
            const s = computeSensitivity(tf, dLoop);
            expect(Math.abs(s.peakDb - 20 * Math.log10(l.peak))).toBeLessThan(0.1);
            let checked = 0;
            for (let i = 0; i < s.frequencies.length; i++) {
                const f = s.frequencies[i];
                if (f < 3 || f > 400) {
                    continue;
                }
                const want = -20 * Math.log10(abs(add(cx(1), response(p, f).l)));
                expect(s.magnitude[i]).toBeCloseTo(want, 5);
                checked++;
            }
            expect(checked).toBeGreaterThan(1000);
        });
    }
});

describe("an axis without a D loop", () => {
    it("treats null, undefined and an all-zero A like no dLoop", () => {
        const zero: DLoopResponse = {
            hReal: new Float64Array(NUM_BINS),
            hImag: new Float64Array(NUM_BINS),
            coherence: new Float64Array(NUM_BINS).fill(1),
        };
        for (const p of Object.values(LOOPS)) {
            const { tf } = analytic(p);
            const baseOpen = openLoopResponse(tf);
            const baseGains = recommendGains(tf, SLIDERS, 60);
            const baseSens = computeSensitivity(tf);
            for (const dLoop of [null, undefined, zero]) {
                const open = openLoopResponse(tf, dLoop);
                expect(open.startIndex).toBe(baseOpen.startIndex);
                expect(Array.from(open.magnitude)).toEqual(Array.from(baseOpen.magnitude));
                expect(Array.from(open.phase)).toEqual(Array.from(baseOpen.phase));
                expect(recommendGains(tf, SLIDERS, 60, dLoop)).toEqual(baseGains);
                expect(computeSensitivity(tf, dLoop).peakDb).toBeCloseTo(baseSens.peakDb, 9);
            }
        }
    });
});

function mulberry32(seed: number) {
    let a = seed >>> 0;
    return () => {
        a = (a + 0x6d2b79f5) >>> 0;
        let t = a;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

/** Peak sensitivity over the analysed bins. */
function peakOf(tfSize: number, open: (k: number) => Cx) {
    let peak = 0;
    for (let k = 8; k < tfSize; k++) {
        peak = Math.max(peak, 1 / abs(add(cx(1), open(k))));
    }
    return peak;
}

describe("recommendation safety with the D loop", () => {
    it("never asks for more than without it, and limits both Le and L", () => {
        const rnd = mulberry32(1234);
        const span = (lo: number, hi: number) => lo + (hi - lo) * rnd();
        let limitedByLAlone = 0;
        let cases = 0;
        const failures: string[] = [];

        for (let n = 0; n < 40; n++) {
            const p: Loop = {
                k: span(80, 300),
                motorTau: span(0.004, 0.03),
                delay: span(0.001, 0.007),
                iHz: span(0.5, 3),
                kd: span(0.003, 0.03),
                dCutHz: span(70, 200),
            };
            const { tf, dLoop } = analytic(p);
            const responses = Array.from({ length: NUM_BINS }, (_, k) => (k ? response(p, k * BIN_HZ) : null));
            const msLe = (g: number) => peakOf(NUM_BINS, (k) => mul(cx(g), responses[k]!.le));
            const msL = (g: number) =>
                peakOf(NUM_BINS, (k) => {
                    const { le, a } = responses[k]!;
                    return add(mul(cx(g), mul(le, add(cx(1), a))), a);
                });

            for (const target of Object.values(PHASE_MARGIN_PRESETS)) {
                cases++;
                const without = recommendGains(tf, SLIDERS, target);
                const full = recommendGains(tf, SLIDERS, target, dLoop);
                const k = full.analysis.piScale;
                const tag = `loop ${n} target ${target} k=${k}`;

                if (k > without.analysis.piScale + 1e-9) {
                    failures.push(`${tag}: above ${without.analysis.piScale} without dLoop`);
                }
                if (k < 0.5 || k > 2) {
                    failures.push(`${tag}: outside 0.5..2`);
                }
                if (full.proposed.slider_d_gain !== 100) {
                    failures.push(`${tag}: D slider ${full.proposed.slider_d_gain}`);
                }
                if (!full.analysis.sensitivityUnreachable) {
                    const onLe = msLe(k);
                    const onL = msL(k);
                    if (onLe > 2.04 || onL > 2.04) {
                        failures.push(`${tag}: Ms Le=${onLe.toFixed(3)} L=${onL.toFixed(3)}`);
                    }
                    const reported = full.analysis.predictedSensitivityPeakDb;
                    if (Math.abs(reported - 20 * Math.log10(onL)) > 0.2) {
                        failures.push(`${tag}: predicted ${reported} dB, true ${20 * Math.log10(onL)} dB`);
                    }
                    const free = without.analysis.piScale;
                    if (!without.analysis.sensitivityUnreachable && msLe(free) <= 2.04 && msL(free) > 2.1) {
                        limitedByLAlone++;
                    }
                }
            }
        }

        expect(failures.slice(0, 10)).toEqual([]);
        expect(cases).toBe(120);
        expect(limitedByLAlone).toBeGreaterThan(5);
    }, 30_000);
});

describe("a loop where less gain is not safer", () => {
    it("does not leave the P/I limit to satisfy the full loop", () => {
        // Two isolated bins, so no crossover is found and the gain is only limited
        // by peak sensitivity. At 40 Hz the P/I loop passes close to -1 when its
        // gain is lowered. At 60 Hz the full loop only accepts a gain below 0.6.
        const size = 256;
        const at = [
            { k: 80, le: cx(-2, 0.3), a: cx(5) },
            { k: 120, le: cx(-0.5), a: cx(-0.286) },
        ];
        const empty = () => new Float64Array(size);
        const tf: TransferFunction = {
            frequencies: empty().map((_, k) => k * 0.5),
            magnitude: empty(),
            phase: empty(),
            coherence: empty(),
            hReal: empty(),
            hImag: empty(),
            numSegments: 16,
        };
        const dLoop: DLoopResponse = { hReal: empty(), hImag: empty(), coherence: empty().fill(1) };
        for (const { k, le, a } of at) {
            const t = div(le, add(cx(1), le));
            tf.coherence[k] = 1;
            tf.hReal[k] = t.re;
            tf.hImag[k] = t.im;
            tf.magnitude[k] = 20 * Math.log10(abs(t));
            dLoop.hReal[k] = a.re;
            dLoop.hImag[k] = a.im;
        }
        const peakLe = (g: number) => Math.max(...at.map(({ le }) => 1 / abs(add(cx(1), mul(cx(g), le)))));
        const peakL = (g: number) =>
            Math.max(...at.map(({ le, a }) => 1 / (abs(add(cx(1), a)) * abs(add(cx(1), mul(cx(g), le))))));
        // The premise: the full loop alone would settle for 0.55, where the P/I loop is far outside.
        expect(peakL(0.55)).toBeLessThan(2);
        expect(peakLe(0.55)).toBeGreaterThan(3);

        const without = recommendGains(tf, SLIDERS, 60).analysis;
        const { piScale, sensitivityUnreachable } = recommendGains(tf, SLIDERS, 60, dLoop).analysis;

        expect(without.sensitivityUnreachable).toBe(false);
        expect(sensitivityUnreachable).toBe(true);
        expect(piScale).toBeLessThanOrEqual(without.piScale);
        const best = Math.min(
            ...Array.from({ length: 41 }, (_, n) => 0.5 + n * 0.01).map((g) => Math.max(peakLe(g), peakL(g))),
        );
        expect(Math.max(peakLe(piScale), peakL(piScale))).toBeCloseTo(best, 2);
    });
});

describe("bins where the D loop was not measured", () => {
    it("do not reach the margin or the recommendation", () => {
        for (const p of Object.values(LOOPS)) {
            const clean = analytic(p);
            const want = recommendGains(clean.tf, SLIDERS, 60, clean.dLoop);
            const spoil = (re: number, im: number) => {
                const { tf, dLoop } = analytic(p);
                const bad: number[] = [];
                for (const f of [5, 12, 18, 90, 150]) {
                    for (let k = f / BIN_HZ; k < f / BIN_HZ + 3; k++) {
                        dLoop.coherence[k] = 0.2;
                        dLoop.hReal[k] = re;
                        dLoop.hImag[k] = im;
                        bad.push(k);
                    }
                }
                return { tf, dLoop, bad };
            };
            const one = spoil(-1, 0.01);
            const two = spoil(40, -25);
            const a = recommendGains(one.tf, SLIDERS, 60, one.dLoop);
            const b = recommendGains(two.tf, SLIDERS, 60, two.dLoop);

            expect(a).toEqual(b);
            expect(Math.abs(a.analysis.phaseMarginDeg - want.analysis.phaseMarginDeg)).toBeLessThan(0.5);
            expect(Math.abs(a.analysis.piScale - want.analysis.piScale)).toBeLessThan(0.03);
            const open = openLoopResponse(one.tf, one.dLoop);
            for (const k of one.bad) {
                expect(open.magnitude[k]).toBeNaN();
                expect(open.phase[k]).toBeNaN();
            }
            expect(computeSensitivity(one.tf, one.dLoop).peakDb).toBeCloseTo(
                computeSensitivity(two.tf, two.dLoop).peakDb,
                9,
            );
        }
    });
});

// ---- the whole path from sampled signals -----------------------------------

const RATE = 2000;
const DT = 1 / RATE;
const SEGMENT = 1024;
const SIM = { k: 150, motorTau: 0.008, delaySamples: 6, kp: 1, ki: 2 * Math.PI * 2, kd: 0.012, dCutHz: 100 };
const MOTOR_ALPHA = DT / (SIM.motorTau + DT);
const D_ALPHA = DT / (1 / (2 * Math.PI * SIM.dCutHz) + DT);

/** Exact frequency response of the sampled loop that simulate() runs. */
function sampled(f: number, kd: number) {
    const zi = expj(-2 * Math.PI * f * DT); // z^-1
    const delay = expj(-2 * Math.PI * f * DT * SIM.delaySamples);
    const motor = div(cx(MOTOR_ALPHA), sub(cx(1), mul(cx(1 - MOTOR_ALPHA), zi)));
    const integrator = div(cx(SIM.k * DT), sub(div(cx(1), zi), cx(1)));
    const g = mul(delay, mul(motor, integrator));
    const cPi = add(cx(SIM.kp), div(cx(SIM.ki * DT), sub(cx(1), zi)));
    const pt1 = div(cx(D_ALPHA), sub(cx(1), mul(cx(1 - D_ALPHA), zi)));
    const cD = mul(cx(kd / DT), mul(sub(cx(1), zi), pt1));
    const a = mul(g, cD);
    return { l: add(mul(g, cPi), a), le: div(mul(g, cPi), add(cx(1), a)) };
}

function simulate(kd: number) {
    const n = 20 * RATE;
    const rnd = mulberry32(99);
    const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());

    const axes = () => [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
    const setpoint = axes();
    const gyro = axes();
    const debug = [...axes(), new Float32Array(n)];
    const pidSum = new Float32Array(n);
    const pidD = new Float32Array(n);

    // lag 3 Hz / lead 30 Hz, bilinear
    const lead = 2 / (DT * 2 * Math.PI * 30);
    const lag = 2 / (DT * 2 * Math.PI * 3);
    const [f0, f1, duration] = [0.2, 600, 20];
    const rate = Math.log(f1 / f0) / duration;

    const queue = new Float64Array(SIM.delaySamples);
    let [x, motor, iTerm, dState, lastY, lastRaw, filtered, stick] = [0, 0, 0, 0, 0, 0, 0, 0];

    for (let i = 0; i < n; i++) {
        const t = i * DT;
        const freq = f0 * Math.exp(rate * t);
        let raw = Math.cos((2 * Math.PI * f0 * (Math.exp(rate * t) - 1)) / rate);
        if (freq < 1) {
            raw *= freq;
        }
        filtered = (raw * (1 + lead) + lastRaw * (1 - lead) - filtered * (1 - lag)) / (1 + lag);
        lastRaw = raw;
        stick += 0.005 * (gauss() * 20 - stick);
        const sp = 230 * filtered + stick;

        const y = x + 0.5 * gauss();
        const error = sp - y;
        const p = SIM.kp * error;
        iTerm += SIM.ki * DT * error;
        dState += D_ALPHA * ((kd * (y - lastY)) / DT - dState);
        lastY = y;
        const d = -dState;
        const u = p + iTerm + d;

        setpoint[0][i] = Math.round(sp);
        gyro[0][i] = Math.round(y);
        debug[3][i] = Math.round(1000 * raw);
        pidD[i] = Math.round(d);
        pidSum[i] = Math.round(p) + Math.round(iTerm) + Math.round(d);

        const slot = i % SIM.delaySamples;
        const delayed = queue[slot];
        queue[slot] = u;
        motor += MOTOR_ALPHA * (delayed - motor);
        x += SIM.k * DT * motor;
    }

    return {
        setpoint,
        gyro,
        debug,
        pidSum: [pidSum, null, null] as (Float32Array | null)[],
        pidD: [kd ? pidD : null, null, null] as (Float32Array | null)[],
        segments: [{ axis: 0, startIdx: 0, endIdx: n - 1 }],
        sampleCount: n,
        totalFrames: n,
        corruptFrames: 0,
    };
}

type ChirpData = ReturnType<typeof simulate>;

function analyse(data: ChirpData, dGain?: number) {
    const result = computeAxisResult(data.segments[0], data, RATE, SEGMENT, SLIDERS, 60, dGain);
    expect(result).not.toBeNull();
    return result!;
}

describe("computeAxisResult on a simulated chirp", () => {
    const withD = simulate(SIM.kd);
    const l = truth((f) => sampled(f, SIM.kd).l, 500, 0.05);
    const le = truth((f) => sampled(f, SIM.kd).le, 500, 0.05);

    it("measures the margin and peak sensitivity of the real loop", () => {
        expect(l.crossover).toBeGreaterThan(15);
        expect(le.margin - l.margin).toBeGreaterThan(10);

        const result = analyse(withD, 1);
        expect(result.dLoop).not.toBeNull();
        expect(result.gains.dTermUnmeasured).toBe(false);
        expect(Math.abs(result.gains.phaseMargin - l.margin)).toBeLessThan(1.5);
        expect(Math.abs(result.gains.piPhaseMargin - le.margin)).toBeLessThan(3);
        const peak = Math.pow(10, result.gains.sensitivityPeak / 20);
        expect(Math.abs(peak / l.peak - 1)).toBeLessThan(0.05);
        expect(Math.abs(Math.pow(10, result.sensitivity.peakDb / 20) / l.peak - 1)).toBeLessThan(0.05);
    });

    it("falls back to the setpoint when debug[3] is silent", () => {
        const silent = { ...withD, debug: [...withD.debug.slice(0, 3), new Float32Array(withD.sampleCount)] };
        const result = analyse(silent, 1);
        expect(result.dLoop).not.toBeNull();
        expect(Math.abs(result.gains.phaseMargin - l.margin)).toBeLessThan(3);
    });

    it("has a clearly wrong margin if the D term had the other sign", () => {
        const flipped = { ...withD, pidD: [withD.pidD[0]!.map((v) => -v), null, null] };
        const right = Math.abs(analyse(withD, 1).gains.phaseMargin - l.margin);
        const wrong = Math.abs(analyse(flipped, 1).gains.phaseMargin - l.margin);
        expect(wrong).toBeGreaterThan(5);
        expect(wrong).toBeGreaterThan(3 * right);
    });

    it("keeps the old numbers and says so when the PID sum is missing", () => {
        const missing = { ...withD, pidSum: [null, null, null] };
        const result = analyse(missing, 1);
        expect(result.dLoop).toBeNull();
        expect(result.gains.dTermUnmeasured).toBe(true);
        expect(Math.abs(result.gains.phaseMargin - le.margin)).toBeLessThan(3);
        expect(result.gains.phaseMargin).toBeCloseTo(result.gains.piPhaseMargin, 9);
        const old = recommendGains(result.transferFunction, SLIDERS, 60);
        expect(result.gains.proposed).toEqual(old.proposed);
        expect(result.gains.appliedGain).toBe(old.analysis.piScale);
        expect(result.sensitivity.peakDb).toBeCloseTo(computeSensitivity(result.transferFunction).peakDb, 9);

        expect(analyse(missing, 0).gains.dTermUnmeasured).toBe(false);
    });

    it("treats an axis without axisD as having no D loop", () => {
        const noD = simulate(0);
        const real = truth((f) => sampled(f, 0).l, 500, 0.05);
        const result = analyse(noD, 0);
        expect(result.dLoop).toBeNull();
        expect(result.gains.dTermUnmeasured).toBe(false);
        expect(analyse(noD, 1).gains.dTermUnmeasured).toBe(false);
        expect(Math.abs(result.gains.phaseMargin - real.margin)).toBeLessThan(1.5);
        expect(result.gains.phaseMargin).toBeCloseTo(result.gains.piPhaseMargin, 9);
    });
});
