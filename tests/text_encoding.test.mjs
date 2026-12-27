import {test, describe, before} from 'node:test';
import assert from 'node:assert/strict';
import {join, dirname} from 'node:path';
import {fileURLToPath} from 'node:url';
import {loadModelFromDisk} from '../scripts/model_loader.mjs';
import {MAX_INPUT, remove_tashkeel, split_presentation_forms, tokenize, split_windows, diacritize, diacritize_batch, chunkSegments, LETTER_ID} from '../text_encoding.mjs';

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), '..');
const TASHKEEL = /[ً-ْ]/;

// The sentence from the 2-star store review that prompted the switch to CATT,
// with its fully correct vocalization (eval/data/learner_msa.txt, lines 1-5).
// The previous model (Shakkala) got 6 of its 15 words wrong.
const REF_IN = 'مرحبا، اسمي أحمد. أنا من مصر. عمري خمس وعشرون سنة. أدرس اللغة العربية. أحب القراءة جدا';
const REF_OUT = 'مَرْحَبًا، اسْمِي أَحْمَدُ. أَنَا مِنْ مِصْرَ. عُمْرِي خَمْسٌ وَعِشْرُونَ سَنَةً. أَدْرُسُ اللُّغَةَ الْعَرَبِيَّةَ. أُحِبُّ الْقِرَاءَةَ جِدًّا';


const SPACE = 3;

describe('tokenize', () => {
    test('in-word non-letters (tatweel, superscript alef, ZWNJ) do not split the word', () => {
        const ids = t => tokenize(Array.from(t)).ids;
        assert.deepEqual(ids('الكتـاب'), ids('الكتاب'));
        assert.deepEqual(ids('هٰذا'), ids('هذا'));
        assert.deepEqual(ids('كتا\u200Cب'), ids('كتاب'));
        assert.ok(!ids('الكتـاب').includes(SPACE));
    });

    test('bidi/format controls, soft hyphen and Persian keheh/yeh keep a word whole', () => {
        const ids = t => tokenize(Array.from(t)).ids;
        assert.deepEqual(ids('الكت\u200Fاب'), ids('الكتاب'));
        assert.deepEqual(ids('الكت\u00ADاب'), ids('الكتاب'));
        for (const c of ['\u034F', '\u180E', '\u2060', '\u2064']) // CGJ, MVS, word joiner, invisible plus
            assert.deepEqual(ids(`الكت${c}اب`), ids('الكتاب'), `U+${c.codePointAt(0).toString(16)}`);
        assert.deepEqual(ids('فی'), ids('في'));
        assert.deepEqual(ids('کتاب'), ids('كتاب'));
    });

    test('presentation forms become plain letters, ligatures one letter each', () => {
        assert.equal(remove_tashkeel('\uFE8D\uFEDF\uFEDC\uFE98\uFE8E\uFE8F'), 'الكتاب'); // positional glyphs
        assert.equal(remove_tashkeel('\uFEFB'), 'لا');
        assert.equal(remove_tashkeel('\uFDF2 \uFDF4'), 'الله محمد');
        assert.equal(remove_tashkeel('\uFD3D'), 'ا', 'built-in tanween is stripped like any other');
        assert.equal(remove_tashkeel('\uFB56\uFEAA\uFEAD'), 'پدر', 'Persian forms too, so the word joins up');
        for (const sign of ['\uFDFA', '\uFDFB', '\uFDFC', '\uFD3E', '\uFE76']) // phrases, rial, bracket, spacing mark
            assert.equal(remove_tashkeel(sign), sign);
    });

    test('mark glyphs after a letter are ordinary marks; standing alone they are kept', () => {
        assert.equal(split_presentation_forms('ك\uFE76ت\uFE77ب\uFE7E'), 'كَتَبْ', 'spacing and tatweel variants');
        assert.equal(split_presentation_forms('م\uFE7C\uFE76'), 'م\u0651\u064E', 'two glyphs on one letter');
        assert.equal(split_presentation_forms('م\uFC60 م\uFCF2'), 'م\u064E\u0651 م\u064E\u0651', 'shadda pairs');
        assert.equal(remove_tashkeel('\uFEDB\uFE76\uFE98\uFE77\uFE90'), 'كتب', 'with positional letters');
        for (const lesson of ['الفتحة (\uFE77)', 'الفتحة \uFE76', '\u0640\uFE76']) // illustrations, not vowels
            assert.equal(remove_tashkeel(lesson), lesson);
        // every compatibility form that carries only marks is covered
        for (let cp = 0xFB50; cp <= 0xFEFC; cp++) {
            const c = String.fromCodePoint(cp);
            if (cp > 0xFDFF && cp < 0xFE70) continue; // not Arabic
            if (/^[ \u0640]\p{M}+$/u.test(c.normalize('NFKC')))
                assert.match(split_presentation_forms('ب' + c), /^ب\p{M}+$/u, `U+${cp.toString(16)}`);
        }
    });

    test('decomposed hamza/madda compose with their letter; the mark goes after the combining char', () => {
        const nfd = 'ا\u0654حمد'; // NFD of أحمد
        const {ids, pos} = tokenize(Array.from(nfd));
        assert.deepEqual(ids, tokenize(Array.from('أحمد')).ids);
        assert.equal(pos[0], 1, 'mark slot is after U+0654, not between alef and hamza');
    });

    test('letters map to ids, any non-letter run is one space', () => {
        const chars = Array.from('أنا، من  مصر!');
        const {ids, pos} = tokenize(chars);
        assert.equal(ids.filter(i => i === SPACE).length, 2);
        assert.equal(ids.length, pos.length);
        // every letter token points back at its own character
        pos.forEach((p, k) => { if (p >= 0) assert.equal(LETTER_ID.get(chars[p]), ids[k]); });
    });
    test('no leading or trailing spaces', () => {
        const {ids} = tokenize(Array.from(' (سلام) '));
        assert.notEqual(ids[0], SPACE);
        assert.notEqual(ids[ids.length - 1], SPACE);
    });
    test('alef wasla reads as alef; Latin and digits are breaks', () => {
        assert.equal(LETTER_ID.get('ٱ'), LETTER_ID.get('ا'));
        assert.deepEqual(tokenize(Array.from('abc 123')).ids, []);
    });
});

/** Check windows cover every letter token exactly once, each within the cap. */
function assertValidWindows(ids, windows, size) {
    const covered = [];
    for (const [s, e] of windows) {
        assert.ok(e - s <= size, `window ${e - s} exceeds ${size}`);
        for (let k = s; k < e; k++) covered.push(k);
    }
    const letters = ids.map((id, k) => [id, k]).filter(([id]) => id !== SPACE).map(([, k]) => k);
    assert.deepEqual(covered.filter(k => ids[k] !== SPACE), letters);
}

describe('split_windows', () => {
    test('short input is a single window', () => {
        const {ids} = tokenize(Array.from(REF_IN));
        assert.deepEqual(split_windows(ids), [[0, ids.length]]);
    });
    test('empty input yields no windows', () => {
        assert.deepEqual(split_windows([]), []);
    });
    test('breaks at spaces so words are never split', () => {
        const {ids} = tokenize(Array.from(Array(120).fill('المنطقة').join(' ')));
        const windows = split_windows(ids, 50);
        assert.ok(windows.length >= 2);
        assertValidWindows(ids, windows, 50);
        for (const [s, e] of windows) {
            assert.notEqual(ids[s], SPACE);
            if (e < ids.length) assert.equal(ids[e], SPACE, 'cut must fall on a space');
        }
    });
    test('a word longer than a window is cut but fully covered', () => {
        const {ids} = tokenize(Array.from('ا'.repeat(130)));
        const windows = split_windows(ids, 50);
        assert.equal(windows.length, 3);
        assertValidWindows(ids, windows, 50);
    });
    test('lengths around the window boundary', () => {
        for (const n of [1, MAX_INPUT - 1, MAX_INPUT, MAX_INPUT + 1, 2 * MAX_INPUT + 1]) {
            const {ids} = tokenize(Array.from('سلام ' + 'ب'.repeat(n) + ' عالم'));
            assertValidWindows(ids, split_windows(ids), MAX_INPUT);
        }
    });
});

describe('remove_tashkeel', () => {
    test('strips all tashkeel (harakat, tanwin, shadda, sukun)', () => {
        assert.equal(remove_tashkeel('وَقَالَتْ'), 'وقالت');
        assert.equal(remove_tashkeel('مَجَلَّةُ'), 'مجلة');
        assert.equal(remove_tashkeel(REF_OUT), REF_IN);
    });
    test('preserves superscript alef (orthographic) and punctuation', () => {
        // U+0670 is part of the spelling, not tashkeel we add — it survives.
        assert.equal(remove_tashkeel('هَٰذَا، نعم.'), 'هٰذا، نعم.');
    });
    test('leaves unmarked text alone', () => {
        const text = 'سلام hello 123';
        assert.equal(remove_tashkeel(text), text);
    });
});

describe('end-to-end with the real model', () => {
    let model;

    before(async () => {
        model = await loadModelFromDisk(join(repoRoot, 'model'));
    });

    test('vocalizes the store-review sentence exactly right', async () => {
        const out = await diacritize(model, REF_IN);
        assert.equal(out, REF_OUT);
    });

    test('presentation-form text gets the same marks as the same text in letters', async () => {
        const letters = 'ذهبت إلى المدرسة صباحا';
        // one positional form per letter (isolated forms; shaping is irrelevant to the model)
        const toForm = new Map();
        for (let cp = 0xFE70; cp <= 0xFEFC; cp++) {
            const ch = String.fromCodePoint(cp), k = ch.normalize('NFKC');
            if (k.length === 1 && !toForm.has(k)) toForm.set(k, ch);
        }
        const forms = [...letters].map(c => toForm.get(c) ?? c).join('');
        assert.equal(forms.normalize('NFKC'), letters);
        assert.equal(await diacritize(model, forms), await diacritize(model, letters));
        // the same words already vocalised with mark glyphs, which used to split them
        // (they say "she went", which the bare text leaves open, and are kept)
        assert.equal(await diacritize(model, 'ذ\uFE77ه\uFE77ب\uFE77ت\uFE7E إلى المدر\uFE77سة صباحا'),
            await diacritize(model, 'ذَهَبَتْ إلى المدرَسة صباحا'));
        // word ligatures: one glyph for Allah and for Muhammad
        assert.equal(await diacritize(model, 'عبد \uFDF2 بن \uFDF4'), await diacritize(model, 'عبد الله بن محمد'));
    });

    test('short MSA sentences round-trip and receive tashkeel', async () => {
        const samples = [
            'الطقس اليوم حار وجاف في معظم المناطق',
            'أعلنت الحكومة عن خطة جديدة لتطوير التعليم',
            'فاز الفريق بثلاثة أهداف في مباراة الأمس',
        ];
        for (const text of samples) {
            const out = await diacritize(model, text);
            assert.ok(TASHKEEL.test(out), 'output should contain tashkeel marks');
            assert.equal(remove_tashkeel(out), text, 'stripping the marks restores the input');
        }
    });

    test('a paragraph longer than one window round-trips (windowing)', async () => {
        const text = Array(15).fill('الطقس اليوم حار وجاف في معظم مناطق البلاد').join(' ');
        assert.ok(text.length > MAX_INPUT, 'sanity: this must exceed one window');
        const out = await diacritize(model, text);
        assert.equal(remove_tashkeel(out), text);
        assert.ok(TASHKEEL.test(out));
    });

    test('a single word longer than a window does not crash and round-trips', async () => {
        const blob = [
            Array(50).fill('أخبار').join(' '),
            'https://www.aljazeera.net/news/2024/1/1/example',
            'ا'.repeat(400),
            'عنوان رئيسي: شيء ما حدث صباح اليوم.',
        ].join(' ');
        const out = await diacritize(model, blob);
        assert.equal(remove_tashkeel(out), remove_tashkeel(blob));
    });

    test('diacritize_batch: every segment aligns back to its own text and gets tashkeel', async () => {
        const texts = [
            'الطقس اليوم حار وجاف في معظم المناطق',
            'عنوان رئيسي: شيء ما حدث اليوم.',
            'فقرة أخرى بنص عربي عادي تماما.',
        ];
        const batched = await diacritize_batch(model, texts);
        assert.equal(batched.length, texts.length);
        for (let i = 0; i < texts.length; i++) {
            assert.equal(remove_tashkeel(batched[i]), texts[i], `segment ${i} must round-trip exactly`);
            assert.ok(TASHKEEL.test(batched[i]), `segment ${i} should get tashkeel`);
        }
    });

    test('one huge segment (paste-page case) round-trips exactly', async () => {
        const text = Array(400).fill('هم جزء من جهود الجمعية الوطنية لحماية الطبيعة').join(' ');
        const out = await diacritize(model, text);
        assert.equal(remove_tashkeel(out), text);
        assert.ok(TASHKEEL.test(out));
    });

    test('characters are preserved exactly, including newlines and tabs', async () => {
        const text = 'السطر الأول\nالسطر الثاني\tالنهاية';
        const out = await diacritize(model, text);
        assert.equal(remove_tashkeel(out), text);
    });

    test('Latin-only text is returned unchanged', async () => {
        const latin = ('lorem ipsum dolor sit amet, consectetur adipiscing elit. '.repeat(20)).trim();
        const out = await diacritize(model, latin);
        assert.equal(out, latin);
    });

    test('digits and punctuation pass through verbatim', async () => {
        const text = 'ارتفع العدد إلى 1,234 شخصا (بنسبة 5%)';
        const out = await diacritize(model, text);
        assert.equal(remove_tashkeel(out), text);
    });

    test('in-word non-letters round-trip and do not change the marks', async () => {
        const plain = await diacritize(model, 'قرأت الكتاب');
        const kashida = await diacritize(model, 'قرأت الكتـاب');
        assert.equal(remove_tashkeel(kashida), 'قرأت الكتـاب');
        assert.equal(kashida.replace('ـ', ''), plain);
        const nfd = await diacritize(model, 'اسمي ا\u0654حمد');
        assert.equal(remove_tashkeel(nfd), 'اسمي ا\u0654حمد');
    });

    test('repeated calls give identical results (no state leaks between runs)', async () => {
        const first = await diacritize(model, 'اختبار الذاكرة الأول');
        await diacritize_batch(model, ['اختبار الذاكرة الثاني', 'وواحد آخر']);
        assert.equal(await diacritize(model, 'اختبار الذاكرة الأول'), first);
    });
});

describe('chunkSegments', () => {
    test('first chunk is small, later ones larger, order and segments preserved', async () => {
        const {chunkSegments, CHARS_PER_CHUNK, FIRST_CHUNK_CHARS} = await import('../text_encoding.mjs');
        const segs = Array.from({length: 100}, (_, id) => ({id, text: 'ب'.repeat(50)}));
        const chunks = chunkSegments(segs);
        assert.ok(chunks[0].length * 50 <= FIRST_CHUNK_CHARS);
        assert.ok(chunks[1].length * 50 <= CHARS_PER_CHUNK && chunks[1].length > chunks[0].length);
        assert.deepEqual(chunks.flat().map(s => s.id), segs.map(s => s.id));
    });
    test('a single oversized segment is its own chunk', async () => {
        const {chunkSegments} = await import('../text_encoding.mjs');
        const chunks = chunkSegments([{text: 'ب'.repeat(5000)}, {text: 'ت'}]);
        assert.equal(chunks.length, 2);
    });
});

describe('diacritize_batch gaps and chunkSegments', () => {
    let model;
    before(async () => { model = await loadModelFromDisk(join(repoRoot, 'model')); });

    test('joined pieces get the marks of the unsplit text', async () => {
        const text = 'يجلس الأطفال في المكتبة الكبيرة كل يوم';
        const [whole] = await diacritize_batch(model, [text]);
        const cut = [0, 1, text.indexOf(' ') + 2, text.length - 2, text.length];
        const pieces = cut.slice(1).map((end, i) => text.slice(cut[i], end));
        const out = await diacritize_batch(model, pieces, {gaps: pieces.map(() => '')});
        assert.equal(out.length, pieces.length);
        assert.equal(out.join(''), whole);
        out.forEach((o, i) => assert.equal(remove_tashkeel(o), pieces[i]));
    });

    test('a gap is read as context but never returned', async () => {
        const [whole] = await diacritize_batch(model, ['يجلس الأطفال في المكتبة الكبيرة كل يوم']);
        const words = 'يجلس الأطفال في المكتبة الكبيرة كل يوم'.split(' ');
        // the middle words are the gap, already marked as on a second run
        const gap = ` ${whole.split(' ').slice(1, -1).join(' ')} `;
        const out = await diacritize_batch(model, [words[0], words.at(-1)], {gaps: [null, gap]});
        assert.deepEqual(out, [whole.split(' ')[0], whole.split(' ').at(-1)]);
    });

    test('chunks keep a block together, unless it alone is too long', () => {
        const seg = (n, gap) => ({text: 'x'.repeat(n), gap});
        const sizes = chunks => chunks.map(c => c.map(s => s.text.length));
        assert.deepEqual(sizes(chunkSegments([seg(60, null), seg(30, null), seg(30, ''), seg(10, null)], 100, 100)),
            [[60], [30, 30, 10]]);
        // cut between words only
        assert.deepEqual(sizes(chunkSegments([seg(90, null), seg(20, ''), seg(20, ''), seg(20, ' ')], 100, 100)),
            [[90, 20, 20], [20]]);
    });
});

describe('marks the author wrote', () => {
    let model;
    before(async () => { model = await loadModelFromDisk(join(repoRoot, 'model')); });
    /** The marks on each letter. */
    const byLetter = text => text.normalize('NFC').match(/[^\u064B-\u0652][\u064B-\u0652]*/g);

    test('are all kept, and the model fills in the rest', async () => {
        for (const [bare, written] of [['ذهبت', 'ذَهَبَتْ'], ['رسميا', 'رسمياً'], ['المحتلة', 'المحتلّة'], ['علم', 'عُلم'], ['مدرسة', 'مُدرِّسة']]) {
            const out = await diacritize(model, written);
            assert.equal(remove_tashkeel(out), bare);
            const source = byLetter(written);
            byLetter(out).forEach((letter, i) => {
                for (const mark of source[i].slice(1)) assert.ok(letter.includes(mark), `${written} became ${out}`);
            });
            assert.equal(out, out.normalize('NFC'));
            assert.equal(await diacritize(model, out), out, 'running again changes nothing');
        }
    });
    test('do not change the rest of the sentence', async () => {
        const plain = (await diacritize(model, 'يجلس الأطفال في المكتبة الكبيرة كل يوم')).split(' ');
        const words = 'يجلس الأطفال في المكتبة الكبيرة كل يوم'.split(' ');
        const [first] = plain;
        const out = (await diacritize(model, [first, ...words.slice(1)].join(' '))).split(' ');
        assert.deepEqual(out, plain);
    });
});
