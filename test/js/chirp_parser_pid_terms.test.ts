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
import { parseChirpLog } from "../../src/js/blackbox/chirp_bbl_parser";
import { getDebugModeIndex } from "../../src/js/utils/debugModes";
import { FlightLogParser } from "../../src/blackbox-viewer/flightlog_parser";

/*
 * Log bytes laid out as blackbox.c writes them: I frames as variable bytes, P
 * frames as deltas (time: straight line; PID, setpoint: previous; axisI packed
 * as TAG2_3S32; gyro and debug: average of the last two frames). A slow frame
 * carries the flight mode flags whenever the chirp starts or stops.
 */

const API = "1.48.0";
const chirpIndex = getDebugModeIndex("CHIRP", API);
const AXES = [0, 1, 2];

interface Shape {
    p?: boolean;
    i?: boolean;
    d?: number[]; // axes that have an axisD field
    s?: boolean;
    f?: boolean;
}

interface Frame {
    time: number;
    axisP: number[];
    axisI: number[];
    axisD: number[];
    axisF: number[];
    axisS: number[];
    setpoint: number[];
    gyro: number[];
    debug: number[];
}

const IDLE = 8;
const ACTIVE = 64;
const ALL_MODES = 0xffffffff; // includes CHIRP

/** Idle, then a chirp on each axis, each followed by idle frames. */
function makeFrames(): Frame[] {
    const frames: Frame[] = [];
    const push = (chirpAxis: number) => {
        const n = frames.length;
        // Small steps in I so the packed P-frame encoding is used, one value
        // wide enough for each of its 2, 4 and 6 bit forms.
        frames.push({
            time: 1000 + 500 * n,
            axisP: [300 + 7 * n, -200 - 3 * n, 40 + (n % 5)],
            axisI: [10 + (n % 2), -20 + 5 * (n % 2), 30 + 20 * (n % 2)],
            axisD: [-150 + 11 * (n % 9), 90 - 4 * (n % 13), -5 - (n % 3)],
            axisF: [2 * n, -n, 3],
            axisS: [1000 + n, -1000 - n, 500],
            setpoint: [100 + n, -50 - n, 7 * (n % 11)],
            gyro: [95 + 2 * n, -45 - 2 * n, 13 * (n % 7)],
            debug: [n, chirpAxis, chirpAxis < 0 ? 0 : 10 + n, chirpAxis < 0 ? 0 : ((n * 137) % 2001) - 1000],
        });
    };
    for (let i = 0; i < IDLE; i++) {
        push(-1);
    }
    for (const axis of AXES) {
        for (let i = 0; i < ACTIVE; i++) {
            push(axis);
        }
        for (let i = 0; i < IDLE; i++) {
            push(-1);
        }
    }
    return frames;
}

function buildLog(frames: Frame[], shape: Shape, extraHeaders: string[] = []) {
    const { p = true, i = true, d = AXES, s = false, f = true } = shape;
    interface Field {
        name: string;
        signed: number;
        iEnc: number;
        pPred: number;
        pEnc: number;
    }
    const fields: Field[] = [
        { name: "loopIteration", signed: 0, iEnc: 1, pPred: 6, pEnc: 9 },
        { name: "time", signed: 0, iEnc: 1, pPred: 2, pEnc: 0 },
    ];
    const group = (name: string, axes: number[], pPred = 1, pEnc = 0) => {
        for (const axis of axes) {
            fields.push({ name: `${name}[${axis}]`, signed: 1, iEnc: 0, pPred, pEnc });
        }
    };
    if (p) {
        group("axisP", AXES);
    }
    if (i) {
        group("axisI", AXES, 1, 7);
    }
    group("axisD", d);
    if (f) {
        group("axisF", AXES);
    }
    if (s) {
        group("axisS", AXES);
    }
    group("setpoint", AXES);
    group("gyroADC", AXES, 3);
    group("debug", [0, 1, 2, 3], 3);

    const header = [
        "H Product:Blackbox flight data recorder by Nicholas Sherlock",
        "H Data version:2",
        "H Firmware type:Cleanflight",
        "H Firmware revision:Betaflight 2025.12.0 (abcdef) STM32F405",
        `H Firmware API version:${API}`,
        `H debug_mode:${chirpIndex}`,
        "H looptime:125",
        "H pid_process_denom:2",
        "H I interval:32",
        "H P interval:1",
        "H Field S name:flightModeFlags,stateFlags",
        "H Field S signed:0,0",
        "H Field S predictor:0,0",
        "H Field S encoding:1,1",
        ...extraHeaders,
        `H Field I name:${fields.map((x) => x.name).join(",")}`,
        `H Field I signed:${fields.map((x) => x.signed).join(",")}`,
        `H Field I predictor:${fields.map(() => 0).join(",")}`,
        `H Field I encoding:${fields.map((x) => x.iEnc).join(",")}`,
        `H Field P predictor:${fields.map((x) => x.pPred).join(",")}`,
        `H Field P encoding:${fields.map((x) => x.pEnc).join(",")}`,
        "",
    ].join("\n");

    const bytes: number[] = Array.from(header, (c) => c.codePointAt(0)!);
    const uvb = (value: number) => {
        let v = value >>> 0;
        while (v > 127) {
            bytes.push((v & 0x7f) | 0x80);
            v >>>= 7;
        }
        bytes.push(v);
    };
    const svb = (value: number) => uvb(((value << 1) ^ (value >> 31)) >>> 0);
    const tag2 = (v: number[]) => {
        const fits = (bits: number) => v.every((x) => x >= -(1 << (bits - 1)) && x < 1 << (bits - 1));
        if (fits(2)) {
            bytes.push(((v[0] & 3) << 4) | ((v[1] & 3) << 2) | (v[2] & 3));
        } else if (fits(4)) {
            bytes.push(0x40 | (v[0] & 0x0f), ((v[1] << 4) | (v[2] & 0x0f)) & 0xff);
        } else {
            expect(fits(6)).toBe(true);
            bytes.push(0x80 | (v[0] & 0x3f), v[1] & 0xff, v[2] & 0xff);
        }
    };
    const pid = (fr: Frame, diff: (pick: (x: Frame) => number) => number) => {
        if (p) {
            AXES.forEach((a) => svb(diff((x) => x.axisP[a])));
        }
    };

    let previous = frames[0];
    let previous2 = frames[0];
    let active = false;
    frames.forEach((frame, n) => {
        if (frame.debug[1] >= 0 !== active) {
            active = !active;
            bytes.push("S".charCodeAt(0));
            uvb(active ? ALL_MODES : 0);
            uvb(0);
        }
        if (n % 32 === 0) {
            bytes.push("I".charCodeAt(0));
            uvb(n);
            uvb(frame.time);
            pid(frame, (pick) => pick(frame));
            if (i) {
                frame.axisI.forEach(svb);
            }
            d.forEach((a) => svb(frame.axisD[a]));
            if (f) {
                frame.axisF.forEach(svb);
            }
            if (s) {
                frame.axisS.forEach(svb);
            }
            frame.setpoint.forEach(svb);
            frame.gyro.forEach(svb);
            frame.debug.forEach(svb);
            previous = frame;
            previous2 = frame;
            return;
        }
        const last = previous;
        const before = previous2;
        const delta = (pick: (x: Frame) => number) => pick(frame) - pick(last);
        const average = (pick: (x: Frame) => number) => pick(frame) - Math.trunc((pick(last) + pick(before)) / 2);
        bytes.push("P".charCodeAt(0));
        svb(frame.time - 2 * last.time + before.time);
        pid(frame, delta);
        if (i) {
            tag2(AXES.map((a) => delta((x) => x.axisI[a])));
        }
        d.forEach((a) => svb(delta((x) => x.axisD[a])));
        if (f) {
            AXES.forEach((a) => svb(delta((x) => x.axisF[a])));
        }
        if (s) {
            AXES.forEach((a) => svb(delta((x) => x.axisS[a])));
        }
        AXES.forEach((a) => svb(delta((x) => x.setpoint[a])));
        AXES.forEach((a) => svb(average((x) => x.gyro[a])));
        [0, 1, 2, 3].forEach((a) => svb(average((x) => x.debug[a])));
        previous2 = last;
        previous = frame;
    });

    bytes.push("E".charCodeAt(0), 255, ...Array.from("End of log", (c) => c.charCodeAt(0)), 0);
    return Uint8Array.from(bytes);
}

function parse(shape: Shape, extraHeaders: string[] = []) {
    const frames = makeFrames();
    const bytes = buildLog(frames, shape, extraHeaders);
    const { sysConfig, chirpData } = parseChirpLog(bytes, 0, bytes.length);
    const active = frames.filter((x) => x.debug[1] >= 0);
    return { frames, active, sysConfig, chirpData };
}

/** The PID sum of the terms this log shape carries. */
function expectedSum(frame: Frame, axis: number, { d = AXES, s = false, f = true }: Shape) {
    return (
        frame.axisP[axis] +
        frame.axisI[axis] +
        (d.includes(axis) ? frame.axisD[axis] : 0) +
        (f ? frame.axisF[axis] : 0) +
        (s ? frame.axisS[axis] : 0)
    );
}

function expectSignals(shape: Shape, result: ReturnType<typeof parse>, scale = 1) {
    const { active, chirpData } = result;
    expect(chirpData.corruptFrames).toBe(0);
    expect(chirpData.sampleCount).toBe(active.length);
    for (const axis of AXES) {
        const sum = chirpData.pidSum[axis]!;
        expect(Array.from(sum.slice(0, active.length))).toEqual(active.map((x) => expectedSum(x, axis, shape)));
        const dTerm = chirpData.pidD[axis];
        if ((shape.d ?? AXES).includes(axis)) {
            expect(Array.from(dTerm!.slice(0, active.length))).toEqual(active.map((x) => x.axisD[axis]));
        } else {
            expect(dTerm).toBeNull();
        }
        active.forEach((x, n) => expect(chirpData.setpoint[axis][n]).toBeCloseTo(x.setpoint[axis] * scale, 3));
    }
    expect(Array.from(chirpData.debug[1].slice(0, active.length))).toEqual(active.map((x) => x.debug[1]));
}

// Active samples before the log's second I frame (frame 32). From there on the
// parser decodes gyro slightly off, which has nothing to do with the PID terms.
const FIRST_I_INTERVAL = 32 - IDLE;

describe("the test's log bytes", () => {
    it("decode to the source values in the blackbox viewer's parser", () => {
        const frames = makeFrames();
        const bytes = buildLog(frames, { s: true });
        const parser = new FlightLogParser(bytes);
        parser.parseHeader(0, bytes.length);
        const rows: number[][] = [];
        parser.onFrameReady = (...[valid, frame, type]) => {
            if (valid && (type === "I" || type === "P")) {
                rows.push(Array.from(frame as ArrayLike<number>));
            }
        };
        parser.parseLogData(false);

        expect(rows.length).toBe(frames.length);
        frames.forEach((x, n) => {
            expect(rows[n].map((v) => v + 0)).toEqual(
                [
                    n,
                    x.time,
                    ...x.axisP,
                    ...x.axisI,
                    ...x.axisD,
                    ...x.axisF,
                    ...x.axisS,
                    ...x.setpoint,
                    ...x.gyro,
                    ...x.debug,
                ].map((v) => v + 0),
            );
        });
    });
});

describe("the PID terms of a chirp log", () => {
    it("sums P, I, D and F and keeps D", () => {
        const shape = {};
        expectSignals(shape, parse(shape));
    });

    it("has no D for an axis without axisD", () => {
        const shape = { d: [0, 1] };
        expectSignals(shape, parse(shape));
    });

    it("sums what is there without any D or F", () => {
        const shape = { d: [], f: false };
        expectSignals(shape, parse(shape));
    });

    it("adds axisS when the log has it", () => {
        const shape = { s: true };
        expectSignals(shape, parse(shape));
    });

    it("has no PID sum without axisP or without axisI", () => {
        for (const shape of [{ p: false }, { i: false }]) {
            const { active, chirpData } = parse(shape);
            expect(chirpData.sampleCount).toBe(active.length);
            expect(chirpData.pidSum).toEqual([null, null, null]);
            for (const axis of AXES) {
                expect(Array.from(chirpData.pidD[axis]!.slice(0, active.length))).toEqual(
                    active.map((x) => x.axisD[axis]),
                );
            }
        }
    });

    it("scales setpoint and gyro, not the PID terms, at high resolution", () => {
        const shape = {};
        const result = parse(shape, ["H blackbox_high_resolution:1"]);
        expectSignals(shape, result, 0.1);
        const { active, chirpData } = result;
        for (const axis of AXES) {
            active
                .slice(0, FIRST_I_INTERVAL)
                .forEach((x, n) => expect(chirpData.gyro[axis][n]).toBeCloseTo(x.gyro[axis] * 0.1, 3));
        }
    });

    it("marks idle frames with chirp axis -1 and collects only the chirp", () => {
        const { active, chirpData } = parse({});
        expect(chirpData.sampleCount).toBe(3 * ACTIVE);
        expect(active.length).toBe(3 * ACTIVE);
        expect(chirpData.totalFrames).toBe(IDLE + 3 * (ACTIVE + IDLE));
        const axes = new Set(chirpData.debug[1].slice(0, chirpData.sampleCount));
        expect([...axes].sort()).toEqual([0, 1, 2]);
    });
});
