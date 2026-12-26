// Accuracy tests: are the marks RIGHT, not just present?
//
// The other tests check round-tripping and that marks appear. This file pins
// what the model actually predicts, so a model swap, a quantization change or
// a pipeline change (windowing, batching, tokenization) cannot silently make
// diacritization worse. Accuracy is the extension's first priority; the 2★
// review that started the v1.2 work was about wrong case endings.
//
// Three layers:
//   GOOD   target words the model gets right today, in a context that decides
//          them (case endings, a homograph, verbs from the review). Asserted.
//   WEAK   target words it gets wrong today, pinned with the CORRECT answer
//          and run as `todo`: they document known errors without failing CI
//          and show up as passing if a better model fixes them.
//   floor  word error rate on the whole learner benchmark
//          (eval/data/learner_msa.txt), through the extension's own chunking
//          and batching. Catches broad regressions no single case would.
//
// A target word is compared with the scorer the benchmark uses
// (eval/metrics.mjs), leniently: sukun and no mark count as the same, because
// writing it is a convention (e.g. on the lam of al-), not a reading.
// Each case runs alone, so the result does not depend on batch-mates (dynamic
// int8 quantization makes marks slightly batch-dependent; docs/CATT_MODEL.md).

import {test, describe, before} from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {join, dirname} from 'node:path';
import {fileURLToPath} from 'node:url';
import {loadModelFromDisk} from '../scripts/model_loader.mjs';
import {diacritize, diacritize_batch, chunkSegments, remove_tashkeel} from '../text_encoding.mjs';
import {scoreLine, scoreCorpus, stripForInput} from '../eval/metrics.mjs';

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), '..');

/**
 * @typedef {{text: string, i: number, gold: string, why: string}} Case
 *   text: undiacritized sentence; i: index of the target word in
 *   text.split(' '); gold: its correct diacritization; why: what it tests.
 */

/** @type {Case[]} Correct today: must stay correct. */
const GOOD = [
    {text: 'كتب الطالب الدرس في الدفتر', i: 1, gold: 'الطَّالِبُ', why: 'subject: nominative'},
    {text: 'قرأت الكتاب في المكتبة', i: 1, gold: 'الْكِتَابَ', why: 'object: accusative'},
    {text: 'ذهبت إلى المدرسة صباحا', i: 2, gold: 'الْمَدْرَسَةِ', why: 'after a preposition: genitive'},
    {text: 'طلب العلم فريضة على كل مسلم', i: 1, gold: 'الْعِلْمِ', why: 'homograph: knowledge (genitive)'},
    {text: 'في المكتبة كتب كثيرة', i: 2, gold: 'كُتُبٌ', why: 'homograph: books, not "wrote"'},
    {text: 'أحب القراءة جدا', i: 0, gold: 'أُحِبُّ', why: 'verb from the store review'},
    {text: 'أحب القراءة جدا', i: 1, gold: 'الْقِرَاءَةَ', why: 'object of the review verb'},
    {text: 'أدرس اللغة العربية', i: 0, gold: 'أَدْرُسُ', why: 'verb from the store review'},
    {text: 'ذهبت إلى السوق يوم الجمعة', i: 3, gold: 'يَوْمَ', why: 'adverb of time: accusative'},
    {text: 'إن الله غفور رحيم', i: 2, gold: 'غَفُورٌ', why: 'predicate of inna: nominative tanween'},
    {text: 'كان الجو باردا', i: 2, gold: 'بَارِدًا', why: 'predicate of kana: accusative tanween'},
    {text: 'رأيت المعلمين في الساحة', i: 1, gold: 'الْمُعَلِّمِينَ', why: 'sound masculine plural, accusative'},
    {text: 'هذان كتابان جديدان', i: 1, gold: 'كِتَابَانِ', why: 'dual, nominative'},
];

/** @type {Case[]} Wrong today (model output in `why`): documented, not asserted. */
const WEAK = [
    {text: 'اسمي أحمد', i: 1, gold: 'أَحْمَدُ', why: 'predicate: nominative (model: أَحْمَدَ) — the store review'},
    {text: 'أبي طبيب', i: 1, gold: 'طَبِيبٌ', why: 'predicate: nominative tanween (model: no ending)'},
    {text: 'الطقس جميل اليوم', i: 1, gold: 'جَمِيلٌ', why: 'indefinite predicate needs tanween (model: جَمِيلُ)'},
    {text: 'كتب الطالب الدرس في الدفتر', i: 4, gold: 'الدَّفْتَرِ', why: 'after a preposition: genitive (model: الدَّفْتَرَ)'},
    {text: 'رفع الجندي العلم فوق المبنى', i: 2, gold: 'الْعَلَمَ', why: 'homograph: flag, not knowledge (model: الْعِلْمَ)'},
    {text: 'رأيت المعلمين في الساحة', i: 0, gold: 'رَأَيْتُ', why: 'first person past (model: رَأَيْت)'},
    // Words v1.1 (Shakkala) got right and v1.2 gets wrong. The released CATT
    // weights make these same errors, so they are not caused by the port.
    {text: 'مرحبا، اسمي أحمد', i: 1, gold: 'اسْمِي', why: 'v1.1 regression: after a greeting (model: اسْمَي)'},
    {text: 'المطعم مغلق يوم الأحد', i: 1, gold: 'مُغْلَقٌ', why: 'v1.1 regression: indefinite predicate (model: مُغْلَقُ)'},
    {text: 'أنا متعب قليلا اليوم', i: 1, gold: 'مُتْعَبٌ', why: 'v1.1 regression: "tired", not "tiring" (model: مُتْعِبٌ)'},
];

/** Learner-benchmark WER ceiling. v1.2 measures 13.7%; dynamic int8 moves it by ~±1 point. */
const LEARNER_WER_MAX = 0.15;

let model;
before(async () => {
    model = await loadModelFromDisk(join(repoRoot, 'model'));
});

/**
 * Diacritize a case's sentence alone and return the target word.
 * @param {Case} c
 * @returns {Promise<string>}
 */
async function predictTarget(c) {
    const out = await diacritize(model, c.text);
    return out.split(' ')[c.i];
}

/** @param {string} gold @param {string} got @returns {boolean} lenient word match */
function sameWord(gold, got) {
    return scoreLine(gold, got).wordErrLenient === 0;
}

describe('case gold is well-formed', () => {
    for (const c of [...GOOD, ...WEAK]) {
        test(`${c.gold}: gold round-trips to the input word`, () => {
            assert.equal(remove_tashkeel(c.gold), c.text.split(' ')[c.i]);
        });
    }
});

describe('locked correct words (GOOD)', () => {
    for (const c of GOOD) {
        test(`${c.gold} — ${c.why}`, async () => {
            const got = await predictTarget(c);
            assert.ok(sameWord(c.gold, got), `expected ${c.gold}, got ${got} in "${c.text}"`);
        });
    }
});

describe('known errors (WEAK, todo until a model fixes them)', () => {
    for (const c of WEAK) {
        test(`${c.gold} — ${c.why}`, {todo: true}, async () => {
            const got = await predictTarget(c);
            assert.ok(sameWord(c.gold, got), `expected ${c.gold}, got ${got}`);
        });
    }
});

describe('aggregate accuracy floor', () => {
    test(`learner benchmark WER <= ${LEARNER_WER_MAX * 100}%`, async () => {
        const gold = (await readFile(join(repoRoot, 'eval', 'data', 'learner_msa.txt'), 'utf8'))
            .split('\n').filter(l => l.trim() && !l.startsWith('#'));
        const segments = gold.map((line, id) => ({id, text: stripForInput(line)}));
        const hyp = [];
        // the extension's own chunking + batching path
        for (const chunk of chunkSegments(segments))
            hyp.push(...await diacritize_batch(model, chunk.map(s => s.text)));
        const {wer} = scoreCorpus(gold, hyp);
        console.log(`# learner benchmark WER ${(wer * 100).toFixed(1)}% (ceiling ${LEARNER_WER_MAX * 100}%)`);
        assert.ok(wer <= LEARNER_WER_MAX, `learner WER ${(wer * 100).toFixed(1)}% exceeds ${LEARNER_WER_MAX * 100}%`);
    });
});
