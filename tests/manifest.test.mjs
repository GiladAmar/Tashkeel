import {test, describe} from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {join, dirname} from 'node:path';
import {fileURLToPath} from 'node:url';

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), '..');
const manifest = JSON.parse(await readFile(join(repoRoot, 'manifest.json'), 'utf8'));

describe('manifest', () => {
    test('is manifest v3 with a service worker', () => {
        assert.equal(manifest.manifest_version, 3);
        assert.equal(manifest.background.service_worker, 'background.js');
    });

    test('is the Arabic Tashkeel extension', () => {
        // The store listing title is the manifest name; it leads with the
        // brand and carries the search terms the store indexes.
        assert.match(manifest.name, /^Tashkeel\b/);
        assert.match(manifest.name, /Arabic/);
    });

    test('content script is injected on demand only, not on every page', () => {
        assert.equal(manifest.content_scripts, undefined,
            'always-on content_scripts waste memory on every tab and run against an empty selection');
    });

    test('model files are not web-accessible (fingerprinting surface)', () => {
        assert.equal(manifest.web_accessible_resources, undefined,
            'only the extension itself fetches model/*; exposing it lets sites detect the extension');
    });

    test('permissions stay minimal', () => {
        // offscreen: the model runs in an offscreen document (offscreen.js),
        // which gets wasm threads; it adds no install-time warning.
        assert.deepEqual([...manifest.permissions].sort(),
            ['activeTab', 'contextMenus', 'offscreen', 'scripting']);
    });

    test('extension pages are cross-origin isolated (wasm threads need SharedArrayBuffer)', () => {
        assert.equal(manifest.cross_origin_embedder_policy?.value, 'require-corp');
        assert.equal(manifest.cross_origin_opener_policy?.value, 'same-origin');
    });

    test('minimum Chrome is 116, not the offscreen API\'s 109', () => {
        // Checked on a real Chromium 109.0.5414 build: createDocument rejects
        // reasons ['WORKERS'] there, so 109 would install and then never load
        // the model. 116 has getContexts and is what Nekudot ships; lower it
        // only after testing that version for real.
        assert.equal(manifest.minimum_chrome_version, '116');
    });

    test('keyboard command is declared', () => {
        assert.ok(manifest.commands['add-tashkeel'].suggested_key.default);
    });

    test('CSP allows WebAssembly for the wasm backend', () => {
        assert.match(manifest.content_security_policy.extension_pages,
            /'wasm-unsafe-eval'/);
    });
});
