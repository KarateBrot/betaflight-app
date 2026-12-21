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
import { FlightLogParser } from "../../src/blackbox-viewer/flightlog_parser";
import { parseChirpLog } from "../../src/js/blackbox/chirp_bbl_parser";
import { getDebugModeIndex } from "../../src/js/utils/debugModes";
import { headerBytes, signedVB, START_MARKER, unsignedVB } from "../blackbox-viewer/syntheticLog";

/*
 * The frame history that P frames are predicted from, across an I frame.
 *
 * Firmware predicts gyroADC and debug as the average of the last two frames, and
 * writeIntraframe() (blackbox.c) sets both of them to the I frame it just wrote.
 * The frames before an I frame therefore never count towards a later prediction.
 */

const CHIRP_API = "1.48.0";
const I_INTERVAL = 4;

const HEADER = [
    START_MARKER,
    "H Data version:2",
    `H Firmware API version:${CHIRP_API}`,
    `H debug_mode:${getDebugModeIndex("CHIRP", CHIRP_API)}`,
    `H I interval:${I_INTERVAL}`,
    "H P interval:1",
    "H Field I name:loopIteration,time,setpoint[0],setpoint[1],setpoint[2],gyroADC[0],gyroADC[1],gyroADC[2],debug[0],debug[1],debug[2],debug[3]",
    "H Field I signed:0,0,1,1,1,1,1,1,1,1,1,1",
    "H Field I predictor:0,0,0,0,0,0,0,0,0,0,0,0",
    "H Field I encoding:1,1,0,0,0,0,0,0,0,0,0,0",
    "H Field P predictor:6,2,1,1,1,3,3,3,3,3,3,3",
    "H Field P encoding:9,0,0,0,0,0,0,0,0,0,0,0",
    "H Field S name:flightModeFlags,stateFlags",
    "H Field S signed:0,0",
    "H Field S predictor:0,0",
    "H Field S encoding:1,1",
];

const CHIRP_MODE_FLAG = 1 << 6;

// One row per logged frame. Rows 0, 4 and 8 are I frames. The values jump at each I frame and
// include negative odd sums, which have to round toward zero.
const GYRO = [
    [100, -7, 0],
    [131, -20, 3],
    [90, -51, -8],
    [55, -90, -15],
    [-240, 33, 400],
    [-255, 40, 377],
    [-198, 12, 351],
    [-301, -5, 298],
    [77, -1000, -63],
    [80, -1013, -70],
    [64, -987, -41],
];
const DEBUG_3 = [500, 460, 390, 333, -900, -871, -816, -745, 1200, 1187, 1123];

// Field values in the order of the "Field I name" header line. debug[1] is the chirp axis (roll).
const FRAMES = GYRO.map((gyro, i) => [i, 1000 + 125 * i + (i % 3), 10 * i, 0, 0, ...gyro, i, 0, 0, DEBUG_3[i]]);

const TIME = 1;
const FIRST_SETPOINT = 2;
const FIRST_AVERAGED = 5;

const marker = (type: string) => type.codePointAt(0)!;

function intraframe(frame: number[]): number[] {
    return [marker("I"), ...frame.flatMap((value, i) => (i <= TIME ? unsignedVB(value) : signedVB(value)))];
}

function interframe(frame: number[], last: number[], beforeLast: number[]): number[] {
    const residuals = frame.map((value, i) => {
        if (i === TIME) {
            return value - 2 * last[i] + beforeLast[i];
        }
        if (i < FIRST_AVERAGED) {
            return value - last[i];
        }
        return value - Math.trunc((last[i] + beforeLast[i]) / 2);
    });
    // loopIteration is not written: it always increments
    return [marker("P"), ...residuals.slice(TIME).flatMap(signedVB)];
}

function logBytes(): Uint8Array {
    const bytes = [...headerBytes(HEADER), marker("S"), ...unsignedVB(CHIRP_MODE_FLAG), ...unsignedVB(0)];
    let last: number[] = [];
    let beforeLast: number[] = [];
    FRAMES.forEach((frame, i) => {
        if (i % I_INTERVAL === 0) {
            bytes.push(...intraframe(frame));
            beforeLast = frame;
        } else {
            bytes.push(...interframe(frame, last, beforeLast));
            beforeLast = last;
        }
        last = frame;
    });
    return new Uint8Array(bytes);
}

function viewerFrames(bytes: Uint8Array) {
    const parser = new FlightLogParser(bytes);
    const frames: { type: string; values: number[] }[] = [];
    parser.onFrameReady = (valid, frame, frameType, _offset, _size) => {
        if (valid && (frameType === "I" || frameType === "P")) {
            frames.push({ type: frameType, values: [...frame] });
        }
    };
    parser.parseHeader(0, bytes.length);
    parser.parseLogData(false, undefined, bytes.length);
    return frames;
}

const column = (index: number) => FRAMES.map((frame) => frame[index]);

describe("chirp log frames after an I frame", () => {
    it("are encoded here the way the blackbox viewer decodes them", () => {
        const frames = viewerFrames(logBytes());

        expect(frames.map((frame) => frame.type).join("")).toBe("IPPPIPPPIPP");
        expect(frames.map((frame) => frame.values)).toEqual(FRAMES);
    });

    it("decode to the logged gyro and debug[3] values", () => {
        const bytes = logBytes();
        const { chirpData } = parseChirpLog(bytes, 0, bytes.length);

        expect(chirpData.corruptFrames).toBe(0);
        expect(chirpData.setpoint.map((values) => [...values])).toEqual(
            [0, 1, 2].map((axis) => column(FIRST_SETPOINT + axis)),
        );
        expect({
            gyro: chirpData.gyro.map((values) => [...values]),
            debug3: [...chirpData.debug[3]],
        }).toEqual({
            gyro: [0, 1, 2].map((axis) => column(FIRST_AVERAGED + axis)),
            debug3: DEBUG_3,
        });
    });
});
