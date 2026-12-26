// Arabic tashkeel encoding/inference for the CATT encoder-only model (see
// catt_ort.mjs and docs/CATT_MODEL.md). CATT is a character tagger: it reads a stream of bare
// Arabic letters and single spaces, and predicts one diacritic class per
// letter. This module maps arbitrary page text onto that stream and back:
// characters inside a word that are not letters (tatweel, format controls)
// are skipped, and every other character CATT does not know (punctuation,
// digits, Latin, newlines, most Persian letters...) acts as a word break.
// Both are re-emitted verbatim, so output always round-trips to the input
// once the marks are stripped. The one exception: presentation-form glyphs
// (PDF copy/paste) come out as plain letters (split_presentation_forms).

// ---- Vocabulary (CATT's TashkeelTokenizer, Buckwalter-based) -------------

// Input ids: 0 <PAD>, 1 <BOS>, 2 <EOS>, then these Buckwalter symbols, then
// <MASK>. The Arabic letter each symbol stands for is given alongside.
const LETTERS = [
    [' ', ' '], ['$', 'ش'], ['&', 'ؤ'], ["'", 'ء'], ['*', 'ذ'], ['<', 'إ'],
    ['>', 'أ'], ['A', 'ا'], ['D', 'ض'], ['E', 'ع'], ['H', 'ح'], ['S', 'ص'],
    ['T', 'ط'], ['Y', 'ى'], ['Z', 'ظ'], ['b', 'ب'], ['d', 'د'], ['f', 'ف'],
    ['g', 'غ'], ['h', 'ه'], ['j', 'ج'], ['k', 'ك'], ['l', 'ل'], ['m', 'م'],
    ['n', 'ن'], ['p', 'ة'], ['q', 'ق'], ['r', 'ر'], ['s', 'س'], ['t', 'ت'],
    ['v', 'ث'], ['w', 'و'], ['x', 'خ'], ['y', 'ي'], ['z', 'ز'], ['|', 'آ'],
    ['}', 'ئ'],
];
const PAD_ID = 0;
const EOS_ID = 2;
const SPACE_ID = 3;
/** Arabic letter -> model input id. */
const LETTER_ID = new Map(LETTERS.map(([, ar], i) => [ar, i + 3]));
LETTER_ID.delete(' ');
// CATT's clean_text reads alef wasla as a plain alef.
LETTER_ID.set('ٱ', LETTER_ID.get('ا'));
// Persian keheh and Farsi yeh are common stand-ins for kaf and yeh in Arabic
// web text (Persian keyboards); read as the Arabic letter so the word stays
// whole. The page's own character is kept in the output.
LETTER_ID.set('\u06A9', LETTER_ID.get('ك'));
LETTER_ID.set('\u06CC', LETTER_ID.get('ي'));

// Arabic presentation forms (U+FB50-FDFF, U+FE70-FEFC): positional glyph codes
// and ligatures that text copied from some PDFs and legacy pages uses instead
// of letters.
const PRESENTATION_RE_G = /[\uFB50-\uFDFF\uFE70-\uFEFC]/g;
/** Letters (and marks) only: no space, tatweel or symbol. */
const LETTERS_ONLY_RE = /^(?!.*\u0640)[\p{L}\p{M}]+$/u;
// Vowel marks stored as glyphs of their own: each decomposes to a space or a
// tatweel plus the mark(s). U+FC5E-FC63 and U+FCF2-FCF4 are shadda pairs.
const MARK_FORM = '\\uFC5E-\\uFC63\\uFCF2-\\uFCF4\\uFE70-\\uFE72\\uFE74\\uFE76-\\uFE7F';
const MARK_FORM_RE_G = new RegExp(`[${MARK_FORM}]`, 'g');
/** An Arabic letter (not tatweel) with all the marks and mark glyphs after it. */
const MARKED_LETTER_RE_G = new RegExp(
    `[\\u0620-\\u063F\\u0641-\\u064A\\u0671-\\u06D3][\\p{M}${MARK_FORM}]*[${MARK_FORM}]`, 'gu');
const RIAL_SIGN = '\uFDFC'; // a currency symbol, though it decomposes to letters

/**
 * Turn presentation forms into plain letters: positional glyphs, lam-alef, and
 * longer ligatures such as U+FDF2 (Allah), so that each letter can carry its
 * own mark. Every form in the text is converted, Persian ones included, since
 * a plain letter does not join up with a fixed glyph beside it. Whole-phrase
 * signs (U+FDFA, U+FDFB) and the rial sign stay as they are.
 *
 * Mark glyphs become ordinary marks only right after a letter. One standing
 * alone is page content (a lesson showing what a fatha looks like), and as an
 * ordinary mark it would be stripped.
 * @param {string} text
 * @returns {string}
 */
function split_presentation_forms(text) {
    return text.replace(PRESENTATION_RE_G, c => {
        const letters = c.normalize('NFKC');
        return c !== RIAL_SIGN && LETTERS_ONLY_RE.test(letters) ? letters : c;
    }).replace(MARKED_LETTER_RE_G, run =>
        run.replace(MARK_FORM_RE_G, c => c.normalize('NFKC').replace(/[ \u0640]/g, '')));
}

// Output classes: <PAD> <BOS> <EOS> <NT> <SD> <SDD> <SF> <SFF> <SK> <SKK>
// F K N a i o u ~ — as the marks appended after the letter. Shadda pairs are
// written vowel-first, Unicode's canonical order (shadda has the highest
// combining class), so the output is already NFC: it renders the same either
// way, but copy/paste, search and string comparison then agree.
const SHADDA = 'ّ';
const MARKS = [
    '', '', '', '',                                  // <PAD> <BOS> <EOS> <NT>
    'ُ' + SHADDA, 'ٌ' + SHADDA, 'َ' + SHADDA,  // <SD> <SDD> <SF>
    'ً' + SHADDA, 'ِ' + SHADDA, 'ٍ' + SHADDA,  // <SFF> <SK> <SKK>
    'ً', 'ٍ', 'ٌ',                         // F K N (tanween)
    'َ', 'ِ', 'ْ', 'ُ',               // a i o u
    SHADDA,                                          // ~
];

// ---- Windowing / batching ----------------------------------------------

// CATT's positional table covers 1024 positions, but the cost per token
// grows with row length (attention). Measured in Chromium on the shipped
// runtime (ONNX Runtime Web, int8, 4 threads; dev/bench/README.md), 400
// costs ~12% more whole-page time than 200 (4.8 vs 4.3 s) and is measurably
// more accurate on the full WikiNews set: 0.8 points of WER less, paired
// 95% interval [0.5, 1.1] (dev/significance.mjs); 128 is 1.6 points worse.
// Text shorter than a window (most selections) is unaffected.
const MAX_INPUT = 400;

// Rows are batched by a token budget (rows x padded length) rather than a
// fixed row count: attention memory grows with rows x 16 heads x len^2, and
// sorting pieces by length keeps the padding inside a batch small. 2048 is
// the fastest measured (1024: +15% page time, 4096: same); accuracy does not
// measurably differ between them (dev/significance.mjs).
const TOKENS_PER_PREDICT = 2048;
const MAX_ROWS_PER_PREDICT = 64;

// Segments are grouped into chunks of about this many characters; each chunk
// is diacritized and streamed to the page before the next starts, so results
// appear progressively on large pages. The FIRST chunk is kept small so the
// first marks show up within moments of the click instead of after a whole
// 1500-character chunk (several seconds on a slow machine).
const CHARS_PER_CHUNK = 1500;
const FIRST_CHUNK_CHARS = 300;

// The tashkeel this extension produces: tanwin, the three short vowels,
// shadda and sukun (U+064B..U+0652). Stripped before predicting so
// already-vocalised text is re-diacritized from bare letters rather than
// stacking marks. Superscript alef (U+0670) is orthographic and left alone.
const TASHKEEL_RE = /[ً-ْ]/g;

/**
 * Bare text: presentation forms as plain letters, and no tashkeel.
 * @param {string} text
 * @returns {string}
 */
function remove_tashkeel(text) {
    return split_presentation_forms(text).replace(TASHKEEL_RE, '');
}

// Characters that sit INSIDE a word without being a letter CATT knows:
// tatweel (kashida), superscript alef, soft hyphen, zero-width and bidi
// format controls (ZWSP/ZWNJ/ZWJ, LRM/RLM/ALM, embeddings, isolates, BOM),
// word joiner and invisible operators, combining grapheme joiner,
// and Arabic combining annotation marks. They are skipped (no token, kept verbatim in
// the output) instead of acting as a word break, so 'الكتـاب' or 'هٰذا' reach
// the model as one word, as CATT's own text cleaning would give it.
const IN_WORD_RE = /[\u0640\u0670\u00AD\u034F\u061C\u180E\u200B-\u200F\u202A-\u202E\u2060-\u2064\u2066-\u2069\uFEFF\u0610-\u061A\u0656-\u065F\u06D6-\u06DC\u06DF-\u06E8\u06EA-\u06ED]/;
// Decomposed hamza/madda (maddah above, hamza above, hamza below), e.g. NFD
// text: combined with the preceding letter into the precomposed letter the
// model knows (ا + U+0654 -> أ); the mark then goes after the combining char.
const COMBINING_HAMZA_RE = /[\u0653-\u0655]/;

/**
 * Map text onto CATT's token stream.
 * @param {string[]} chars  The text's code points.
 * @returns {{ids: number[], pos: number[]}}  Token ids, and for each token the
 *   index in `chars` after which its mark goes (-1 for a word-break space).
 */
function tokenize(chars) {
    const ids = [], pos = [];
    const last = () => ids.length - 1;
    for (let i = 0; i < chars.length; i++) {
        const ch = chars[i];
        const id = LETTER_ID.get(ch);
        if (id !== undefined) {
            ids.push(id);
            pos.push(i);
        } else if (COMBINING_HAMZA_RE.test(ch) && ids.length && ids[last()] !== SPACE_ID) {
            const composed = LETTER_ID.get((chars[pos[last()]] + ch).normalize('NFC'));
            if (composed !== undefined) ids[last()] = composed;
            pos[last()] = i; // the vowel mark follows the combining char
        } else if (IN_WORD_RE.test(ch) && ids.length && ids[last()] !== SPACE_ID) {
            continue; // inside a word: neither a token nor a break
        } else if (ids.length && ids[last()] !== SPACE_ID) {
            ids.push(SPACE_ID); // any other non-letter run is one word break
            pos.push(-1);
        }
    }
    if (ids.length && ids[last()] === SPACE_ID) { ids.pop(); pos.pop(); }
    return {ids, pos};
}

/**
 * Bare characters, plus the tashkeel their author wrote on each of them.
 * @param {string} text
 * @returns {{chars: string[], own: string[]}}
 */
function separate_tashkeel(text) {
    const chars = [], own = [];
    let letter = -1; // where a mark belongs: past a kashida or a hidden character
    for (const c of split_presentation_forms(text)) {
        if (/[\u064B-\u0652]/.test(c)) {
            if (letter >= 0) own[letter] += c;
            continue;
        }
        if (letter < 0 || !IN_WORD_RE.test(c)) letter = chars.length;
        chars.push(c);
        own.push('');
    }
    return {chars, own};
}

/**
 * The marks for one letter: the author's, completed by the model's. A writer who
 * marks one letter does it to rule out a misreading, so their mark wins.
 * @param {string} own
 * @param {string} model
 * @returns {string}  the vowel before the shadda, Unicode's canonical order
 */
function merge_marks(own, model) {
    if (!own) return model;
    const vowelOf = marks => (marks.match(/[\u064B-\u0650\u0652]/) || [''])[0];
    const SUKUN = '\u0652';
    const written = vowelOf(own);
    let shadda = own.includes(SHADDA);
    if (!shadda && written !== SUKUN) shadda = model.includes(SHADDA);
    const vowel = written || (shadda && vowelOf(model) === SUKUN ? '' : vowelOf(model));
    return vowel + (shadda ? SHADDA : '');
}

/**
 * Split a token stream into windows of at most `size` tokens, breaking at a
 * word-break token so words stay whole (a single word longer than a window
 * is cut). Returns [start, end) ranges; break tokens at a cut are dropped.
 * @param {number[]} ids
 * @param {number} size
 * @returns {Array<[number, number]>}
 */
function split_windows(ids, size = MAX_INPUT) {
    const out = [];
    let start = 0;
    while (start < ids.length) {
        let end = Math.min(start + size, ids.length);
        if (end < ids.length) {
            let brk = end;
            while (brk > start && ids[brk] !== SPACE_ID) brk--;
            if (brk > start) end = brk; // cut at the space; it is dropped
        }
        out.push([start, end]);
        start = end;
        while (start < ids.length && ids[start] === SPACE_ID) start++;
    }
    return out;
}

/**
 * Diacritize many texts at once. Each text is windowed into pieces; every
 * piece gets its own model row (CATT was trained one text per row, and
 * packing unrelated pieces into a shared row measurably hurts accuracy).
 * Pieces are sorted by length and batched under a token budget, so short
 * page segments cost little. Results align with the input array, and each
 * result equals its input once tashkeel is removed. Tashkeel already in the
 * text is kept, and the model fills in the rest.
 *
 * @param {{predictClasses: (ids: Int32Array, batch: number, len: number) => Promise<Int32Array>}} model
 *        any CATT runtime: maps a row-major [batch, len] id matrix to one
 *        class id per token (catt_ort.mjs)
 * @param {string[]} texts
 * @param {{window?: number, tokensPerPredict?: number, gaps?: (string|null|undefined)[]}} [opts]
 *        gaps[i] is the text between texts[i - 1] and texts[i] when they belong
 *        to one block of text ('' when a word runs on from one into the other).
 *        The model then reads them, and the gap, as one text; the gap itself is
 *        not part of the results. Without one, the texts are unrelated.
 * @returns {Promise<string[]>}
 */
async function diacritize_batch(model, texts, opts = {}) {
    const window = opts.window ?? MAX_INPUT;
    const tokenBudget = opts.tokensPerPredict ?? TOKENS_PER_PREDICT;
    const gaps = opts.gaps ?? [];

    // 1. Bare each text, join those of one block, tokenize, and cut into
    //    windows ("pieces"). Each row
    //    is the piece's tokens followed by <EOS>: CATT was trained (and its
    //    reference inference runs) by chopping the first and last COLUMN off
    //    a padded [<BOS> letters <EOS>] batch, so all but the longest row of
    //    every batch kept its <EOS>. The model expects it after the last
    //    letter; without it accuracy drops measurably (eval/README.md).
    const sources = texts.map(separate_tashkeel);
    const bare = sources.map(s => s.chars);
    const marks = bare.map(chars => new Array(chars.length).fill(''));
    // One entry per block: its characters, and where each one's mark belongs
    // (null inside a gap).
    const blocks = [];
    bare.forEach((chars, owner) => {
        if (owner === 0 || gaps[owner] == null) blocks.push({chars: [], home: []});
        const block = blocks.at(-1);
        if (owner > 0 && gaps[owner]) {
            for (const c of remove_tashkeel(gaps[owner])) {
                block.chars.push(c);
                block.home.push(null);
            }
        }
        chars.forEach((c, i) => {
            block.chars.push(c);
            block.home.push([owner, i]);
        });
    });
    const pieces = [];
    for (const {chars, home} of blocks) {
        const {ids, pos} = tokenize(chars);
        for (const [s, e] of split_windows(ids, window))
            pieces.push({home, ids: [...ids.slice(s, e), EOS_ID], pos: pos.slice(s, e)});
    }

    // 2. Longest first, so each batch pads to (nearly) its own length.
    pieces.sort((a, b) => b.ids.length - a.ids.length);

    // 3. Predict batches and scatter each letter's mark back to its text.
    for (let i = 0; i < pieces.length;) {
        const len = pieces[i].ids.length; // the batch's longest row
        const rows = Math.max(1, Math.min(MAX_ROWS_PER_PREDICT,
            Math.floor(tokenBudget / len), pieces.length - i));
        const batch = pieces.slice(i, i + rows);
        i += rows;
        const ids = new Int32Array(batch.length * len).fill(PAD_ID);
        batch.forEach((p, b) => ids.set(p.ids, b * len));
        const cls = await model.predictClasses(ids, batch.length, len);
        batch.forEach((p, b) => p.pos.forEach((charIdx, k) => {
            const home = charIdx >= 0 ? p.home[charIdx] : null;
            if (home) marks[home[0]][home[1]] = MARKS[cls[b * len + k]] ?? '';
        }));
    }
    return bare.map((chars, ti) => {
        const {own} = sources[ti];
        return chars.map((c, i) => {
            let model = marks[ti][i];
            // رسمياً: the author put the tanween on the alef, the model before it
            if (/[اى]/.test(chars[i + 1] ?? '') && own[i + 1].includes('\u064B'))
                model = model.replace('\u064B', '');
            return c + merge_marks(own[i], model);
        }).join('');
    });
}

/**
 * Diacritize a single text (see diacritize_batch).
 * @param {Parameters<typeof diacritize_batch>[0]} model
 * @param {string} text
 * @returns {Promise<string>}
 */
async function diacritize(model, text) {
    const [result] = await diacritize_batch(model, [text]);
    return result;
}

/** Whether the text can be cut before `next` without cutting a word. */
function cutsBetweenWords(previous, next) {
    return /\s$/.test(previous.text) || /\s/.test(next.gap) || /^\s/.test(next.text);
}

/**
 * Group consecutive segments that belong to one block of text (see `gap` in
 * content_lib.mjs). A block longer than maxChars is cut between words.
 * @template {{text: string, gap?: string|null}} T
 * @param {T[]} segments
 * @param {number} maxChars
 * @returns {{segments: T[], chars: number}[]}
 */
function groupRuns(segments, maxChars) {
    const runs = [];
    let run = null;
    for (const segment of segments) {
        const continues = run && segment.gap != null
            && !(run.chars >= maxChars && cutsBetweenWords(run.segments.at(-1), segment));
        if (!continues) runs.push(run = {segments: [], chars: 0});
        run.segments.push(segment);
        run.chars += segment.text.length;
    }
    return runs;
}

/**
 * Group segments into chunks by character count (never splitting a segment):
 * the first chunk holds about firstChunkChars, later ones about charsPerChunk.
 * Segments of one block of text stay together, so the model reads them whole.
 * @template {{text: string, gap?: string|null}} T
 * @param {T[]} segments
 * @param {number} [charsPerChunk]
 * @param {number} [firstChunkChars]
 * @returns {T[][]}
 */
function chunkSegments(segments, charsPerChunk = CHARS_PER_CHUNK, firstChunkChars = FIRST_CHUNK_CHARS) {
    const chunks = [];
    let chunk = [], chars = 0;
    for (const run of groupRuns(segments, charsPerChunk)) {
        const limit = chunks.length === 0 ? firstChunkChars : charsPerChunk;
        if (chunk.length > 0 && chars + run.chars > limit) {
            chunks.push(chunk);
            chunk = [];
            chars = 0;
        }
        chunk.push(...run.segments);
        chars += run.chars;
    }
    if (chunk.length > 0) chunks.push(chunk);
    return chunks;
}

export {
    MAX_INPUT, MARKS, LETTER_ID, split_presentation_forms,
    remove_tashkeel, TASHKEEL_RE, tokenize, split_windows,
    diacritize, diacritize_batch, chunkSegments, CHARS_PER_CHUNK, FIRST_CHUNK_CHARS,
};
