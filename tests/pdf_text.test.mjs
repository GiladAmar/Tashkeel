// Text copied out of the PDFs in tests/pdf-kit with Chrome's own PDF viewer
// (select all, copy). PDF text is messier than web text: broken lines, formulas,
// look-alike letters. Rebuild a .txt by pasting such a copy into it.
import {test, before} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {join, dirname} from 'node:path';
import {fileURLToPath} from 'node:url';
import {loadModelFromDisk} from '../scripts/model_loader.mjs';
import {diacritize, remove_tashkeel} from '../text_encoding.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const LETTERS = /[\u0621-\u063A\u0641-\u064A\u06A9\u06CC]/g;
const MARK = /[\u064B-\u0652]/;
let model;
before(async () => { model = await loadModelFromDisk(join(here, '..', 'model')); });

for (const name of ['arabic-guide', 'arabic-exam']) {
    test(`copied PDF text: ${name}`, async () => {
        const text = readFileSync(join(here, 'pdf-kit', `${name}.txt`), 'utf8');
        const out = await diacritize(model, text);
        // Only marks were added: nothing dropped, reordered or replaced.
        assert.equal(remove_tashkeel(out), remove_tashkeel(text));
        const words = out.split(/\s+/).filter(w => (w.match(LETTERS) ?? []).length > 3);
        assert.ok(words.length > 30, 'the sample has too few words to mean anything');
        assert.deepEqual(words.filter(w => !MARK.test(w)), []);
    });
}
