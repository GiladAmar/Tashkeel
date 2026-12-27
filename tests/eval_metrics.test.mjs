// Unit tests for the accuracy scorer in eval/metrics.mjs.
import {test, describe} from 'node:test';
import assert from 'node:assert/strict';
import {canonicalLabel, lenientEqual, parseWords, alignWords, scoreLine, scoreCorpus, stripForInput}
    from '../eval/metrics.mjs';

const GOLD = 'أُحِبُّ الْقِرَاءَةَ جِدًّا.';

describe('canonicalLabel', () => {
    test('shadda+vowel in either order is one label', () => {
        assert.equal(canonicalLabel('ّ' + 'َ'), canonicalLabel('َ' + 'ّ'));
    });
    test('empty marks is the "no mark" label', () => {
        assert.equal(canonicalLabel(''), '');
    });
});

describe('parseWords', () => {
    test('splits words and ignores punctuation', () => {
        const words = parseWords(GOLD);
        assert.deepEqual(words.map(w => w.bare), ['أحب', 'القراءة', 'جدا']);
        // one label per letter
        for (const w of words) assert.equal(w.labels.length, w.bare.length);
    });
    test('drops tatweel and superscript alef, reads wasla as alef', () => {
        assert.deepEqual(parseWords('هَٰذَا ٱلْكِتَـابُ').map(w => w.bare), ['هذا', 'الكتاب']);
    });
});

describe('alignWords', () => {
    test('aligns around a word the model dropped', () => {
        const ref = parseWords('أنا من مصر');
        const hyp = parseWords('أنا مصر');
        assert.deepEqual(alignWords(ref, hyp), [[0, 0], [2, 1]]);
    });
});

describe('scoreLine', () => {
    test('identical text scores zero errors', () => {
        const c = scoreLine(GOLD, GOLD);
        assert.equal(c.letterErr, 0);
        assert.equal(c.wordErr, 0);
        assert.equal(c.words, 3);
    });
    test('a case-ending-only error counts for WER but not WER no-CE', () => {
        const c = scoreLine('اسْمِي أَحْمَدُ', 'اسْمِي أَحْمَدَ');
        assert.equal(c.wordErr, 1);
        assert.equal(c.wordErrNoCE, 0);
        assert.equal(c.letterErr, 1);
        assert.equal(c.letterErrNoCE, 0);
    });
    test('an internal vowel error counts in both', () => {
        const c = scoreLine('أُحِبُّ', 'أَحَبُّ');
        assert.equal(c.wordErr, 1);
        assert.equal(c.wordErrNoCE, 1);
        assert.equal(c.letterErr, 2);
    });
    test('sukun vs no mark is strict but not lenient', () => {
        const c = scoreLine('الْعَرَبِيَّةَ', 'العَرَبِيَّةَ');
        assert.equal(c.wordErr, 1);
        assert.equal(c.wordErrLenient, 0);
        assert.ok(lenientEqual('ْ', ''));
    });
    test('words the model lost are fully wrong', () => {
        const c = scoreLine('أَنَا مِنْ مِصْرَ', 'أَنَا مِصْرَ');
        assert.equal(c.unaligned, 1);
        assert.equal(c.wordErr, 1);
    });
});

describe('scoreCorpus', () => {
    test('rejects files of different length', () => {
        assert.throws(() => scoreCorpus(['a'], []), /line count mismatch/);
    });
    test('rates are fractions of the totals', () => {
        const r = scoreCorpus([GOLD, 'أَنَا مِنْ مِصْرَ'], [GOLD, 'أَنَا مِنْ مِصْرُ']);
        assert.equal(r.words, 6);
        assert.equal(r.wer, 1 / 6);
        assert.equal(r.werNoCE, 0);
    });
});

test('stripForInput removes every mark the scorer reads', () => {
    assert.equal(stripForInput(GOLD), 'أحب القراءة جدا.');
});
