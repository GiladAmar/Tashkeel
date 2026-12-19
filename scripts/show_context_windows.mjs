// Show exactly what the model sees in one pass: how a paragraph becomes
// CATT's token stream (letters + single spaces; punctuation/digits become
// word breaks) and how that stream is split into windows of at most
// MAX_INPUT tokens, broken at word boundaries.
// Usage: node scripts/show_context_windows.mjs
import {tokenize, split_windows, MAX_INPUT} from '../text_encoding.mjs';

const paragraph =
    'اجتمع وزراء الحكومة صباح اليوم في جلسة طويلة لمناقشة ميزانية التعليم ' +
    'للعام المقبل، وتقرر في نهايتها زيادة الاستثمار في المدارس الابتدائية في ' +
    'مختلف أنحاء البلاد. ورحب أولياء الأمور بالقرار لكنهم طلبوا التأكد من أن ' +
    'الميزانية ستصل فعلا إلى الصفوف نفسها.';

const chars = [...paragraph];
const {ids, pos} = tokenize(chars);
const windows = split_windows(ids);

console.log(`paragraph: ${chars.length} characters -> ${ids.length} tokens -> ` +
    `${windows.length} window(s) of up to ${MAX_INPUT} tokens\n`);
windows.forEach(([start, end], i) => {
    // what the model sees: its letters, with every word break as one space
    const seen = pos.slice(start, end).map(p => (p < 0 ? ' ' : chars[p])).join('');
    console.log(`window ${i + 1}: ${seen.split(' ').length} words, ${end - start} tokens`);
    console.log(`  ${seen}`);
});
