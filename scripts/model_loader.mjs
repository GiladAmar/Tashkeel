// Load the extension's CATT model from disk in Node (tests, benchmarks, eval).
import {readFile} from 'node:fs/promises';
import {join} from 'node:path';
import * as tf from '@tensorflow/tfjs-core';
import {buildCattModel, concatBuffers} from '../catt_model.mjs';

/**
 * Read model/weights_manifest.json + its shards and build the model.
 * @param {string} dir  Directory holding weights_manifest.json.
 * @returns {Promise<import('../catt_model.mjs').CattModel>}
 */
async function loadModelFromDisk(dir) {
    const manifest = JSON.parse(await readFile(join(dir, 'weights_manifest.json'), 'utf8'));
    const paths = manifest.weightsManifest.flatMap(g => g.paths);
    const parts = await Promise.all(paths.map(p => readFile(join(dir, p))));
    return buildCattModel(tf, manifest, concatBuffers(parts.map(b => new Uint8Array(b))));
}

export {loadModelFromDisk};
