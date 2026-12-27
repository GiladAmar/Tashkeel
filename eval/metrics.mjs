// Diacritization accuracy metrics: DER and WER, with and without case endings.
//
// Pure and DOM-free so it can be unit tested and reused by any runner.
//
// Conventions (kept deliberately simple and symmetric for every model):
// - Only Arabic letters U+0621..U+064A are scored. Punctuation, digits,
//   Latin text and spaces are ignored.
// - Each letter's label is the set of tashkeel marks (U+064B..U+0652) that
//   follow it, canonicalised: shadda first, then at most one vowel/tanween/
//   sukun mark, duplicates collapsed. So "shadda+fatha" and "fatha+shadda"
//   are the same label, as they render identically.
// - "No mark" is a label like any other: a model that puts a sukun on a
//   long-vowel letter the reference leaves bare is counted as an error
//   (strict), as is a missing mark. The "lenient" variants treat sukun and
//   no mark as equal, since references and models disagree on writing it
//   (e.g. on the lam of al- or on long vowels) without it changing the
//   reading.
// - Tatweel (U+0640) and superscript alef (U+0670) are dropped, and alef
//   wasla (U+0671) is read as a plain alef, on both sides.
// - "Case ending" = the last letter of each word. The noCE variants ignore
//   that letter's label entirely (standard practice in the literature, e.g.
//   Fadel et al. 2019, CATT 2024).
// - Reference and hypothesis are aligned word by word on their bare
//   letters. When a model alters the text (drops or changes a word), the
//   reference words it lost count as fully wrong.

/** Arabic base letter (hamza .. yeh). */
const LETTER_RE = /[ء-ي]/;
/** A tashkeel mark: tanween, short vowels, shadda, sukun. */
const MARK_RE = /[ً-ْ]/;
const SHADDA = 'ّ';
const SUKUN = 'ْ';

/** Label equality that ignores sukun-vs-nothing. */
function lenientEqual(a, b) {
    return a.replace(SUKUN, '') === b.replace(SUKUN, '');
}

/**
 * @typedef {{bare: string, labels: string[]}} Word
 *   bare: the word's letters without marks; labels[i]: canonical label of letter i.
 */

/**
 * Canonical label for the marks attached to one letter.
 * @param {string} marks - The raw run of mark characters after a letter.
 * @returns {string} Shadda (if any) followed by the last non-shadda mark (if any).
 */
function canonicalLabel(marks) {
    let shadda = false;
    let vowel = '';
    for (const m of marks) {
        if (m === SHADDA) shadda = true;
        else vowel = m; // a second vowel mark is malformed; keep the last
    }
    return (shadda ? SHADDA : '') + vowel;
}

/**
 * Split a diacritized line into words of (letter, label).
 * @param {string} text
 * @returns {Word[]}
 */
function parseWords(text) {
    const cleaned = text
        .replace(/[ـٰ]/g, '')   // tatweel, superscript alef
        .replace(/ٱ/g, 'ا');        // alef wasla -> alef
    const words = [];
    let bare = '';
    let labels = [];
    let marks = '';
    const endLetter = () => {
        if (bare.length > labels.length) labels.push(canonicalLabel(marks));
        marks = '';
    };
    const endWord = () => {
        endLetter();
        if (bare) words.push({bare, labels});
        bare = '';
        labels = [];
    };
    for (const ch of cleaned) {
        if (LETTER_RE.test(ch)) {
            endLetter();
            bare += ch;
        } else if (MARK_RE.test(ch)) {
            if (bare) marks += ch; // a mark with no letter before it is dropped
        } else {
            endWord();
        }
    }
    endWord();
    return words;
}

/**
 * Longest-common-subsequence alignment of two word lists on their bare form.
 * @param {Word[]} ref
 * @param {Word[]} hyp
 * @returns {Array<[number, number]>} Matched (refIndex, hypIndex) pairs, in order.
 */
function alignWords(ref, hyp) {
    // Fast path: identical bare text (the normal case for a well-behaved model).
    if (ref.length === hyp.length && ref.every((w, i) => w.bare === hyp[i].bare))
        return ref.map((_, i) => [i, i]);
    const n = ref.length, m = hyp.length;
    const dp = Array.from({length: n + 1}, () => new Int32Array(m + 1));
    for (let i = n - 1; i >= 0; i--)
        for (let j = m - 1; j >= 0; j--)
            dp[i][j] = ref[i].bare === hyp[j].bare
                ? dp[i + 1][j + 1] + 1
                : Math.max(dp[i + 1][j], dp[i][j + 1]);
    const pairs = [];
    let i = 0, j = 0;
    while (i < n && j < m) {
        if (ref[i].bare === hyp[j].bare) { pairs.push([i, j]); i++; j++; }
        else if (dp[i + 1][j] >= dp[i][j + 1]) i++;
        else j++;
    }
    return pairs;
}

/**
 * @typedef {{letters: number, letterErr: number, letterErrLenient: number,
 *            lettersNoCE: number, letterErrNoCE: number, words: number,
 *            wordErr: number, wordErrLenient: number, wordErrNoCE: number,
 *            unaligned: number}} Counts
 */

/** @returns {Counts} All-zero counts. */
function emptyCounts() {
    return {letters: 0, letterErr: 0, letterErrLenient: 0, lettersNoCE: 0, letterErrNoCE: 0,
        words: 0, wordErr: 0, wordErrLenient: 0, wordErrNoCE: 0, unaligned: 0};
}

/**
 * Error counts for one line. Add the counts of many lines, then call rates().
 * @param {string} refLine - Gold diacritized text.
 * @param {string} hypLine - Model output for the same text.
 * @returns {Counts}
 */
function scoreLine(refLine, hypLine) {
    const ref = parseWords(refLine);
    const hyp = parseWords(hypLine);
    const matched = new Map(alignWords(ref, hyp));
    const c = emptyCounts();
    ref.forEach((rw, i) => {
        const hi = matched.get(i);
        const hw = hi === undefined ? null : hyp[hi];
        if (!hw) c.unaligned++;
        const last = rw.labels.length - 1;
        let wrong = false, wrongNoCE = false, wrongLenient = false;
        rw.labels.forEach((label, k) => {
            const ok = hw !== null && hw.labels[k] === label;
            const okLenient = hw !== null && lenientEqual(hw.labels[k], label);
            c.letters++;
            if (!ok) { c.letterErr++; wrong = true; }
            if (!okLenient) { c.letterErrLenient++; wrongLenient = true; }
            if (k !== last) {
                c.lettersNoCE++;
                if (!ok) { c.letterErrNoCE++; wrongNoCE = true; }
            }
        });
        c.words++;
        if (wrong) c.wordErr++;
        if (wrongNoCE) c.wordErrNoCE++;
        if (wrongLenient) c.wordErrLenient++;
    });
    return c;
}

/**
 * Sum a list of per-line counts.
 * @param {Counts[]} counts
 * @returns {Counts}
 */
function sumCounts(counts) {
    const total = emptyCounts();
    for (const c of counts)
        for (const k of Object.keys(total)) total[k] += c[k];
    return total;
}

/**
 * Error rates (0..1) from summed counts.
 * @param {Counts} t
 * @returns {{der: number, derLenient: number, derNoCE: number, wer: number,
 *            werLenient: number, werNoCE: number, words: number, unaligned: number}}
 */
function rates(t) {
    const div = (a, b) => (b === 0 ? 0 : a / b);
    return {
        der: div(t.letterErr, t.letters),
        derLenient: div(t.letterErrLenient, t.letters),
        derNoCE: div(t.letterErrNoCE, t.lettersNoCE),
        wer: div(t.wordErr, t.words),
        werLenient: div(t.wordErrLenient, t.words),
        werNoCE: div(t.wordErrNoCE, t.words),
        words: t.words,
        unaligned: t.unaligned,
    };
}

/**
 * Score parallel reference/hypothesis line lists.
 * @param {string[]} refLines
 * @param {string[]} hypLines
 */
function scoreCorpus(refLines, hypLines) {
    if (refLines.length !== hypLines.length)
        throw new Error(`line count mismatch: ${refLines.length} ref vs ${hypLines.length} hyp`);
    return rates(sumCounts(refLines.map((r, i) => scoreLine(r, hypLines[i]))));
}

/**
 * Strip every mark this scorer reads, giving the undiacritized model input.
 * @param {string} text
 * @returns {string}
 */
function stripForInput(text) {
    return text.replace(/[ً-ْٰـ]/g, '');
}

export {canonicalLabel, lenientEqual, parseWords, alignWords, scoreLine, sumCounts, rates, scoreCorpus, stripForInput};
