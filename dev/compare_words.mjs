// Per-word regression: words Shakkala got right that the shipped model gets wrong, and vice versa.
// Usage: node dev/compare_words.mjs   (after `npm run eval`)
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
const EVAL = fileURLToPath(new URL('../eval', import.meta.url));
import {scoreLine} from '../eval/metrics.mjs';
/** @param {string} f @returns {string[]} gold-format lines, comments dropped */
const lines = f => readFileSync(f, 'utf8').split('\n').filter(l => l.trim() && !l.startsWith('#'));
for (const set of ['learner_msa', 'wikinews_test']) {
  const gold = lines(`${EVAL}/data/${set}.txt`);
  const old = lines(`${EVAL}/predictions/shakkala/${set}.txt`);
  const neu = lines(`${EVAL}/predictions/extension/${set}.txt`);
  let both=0, fixed=0, broke=0, bothWrong=0; const ex=[];
  for (let i=0;i<gold.length;i++){
    const g=gold[i].split(/\s+/), o=(old[i]||'').split(/\s+/), n=(neu[i]||'').split(/\s+/);
    if (g.length!==o.length||g.length!==n.length) continue;
    for (let j=0;j<g.length;j++){
      const ok=h=>scoreLine(g[j],h).wordErrLenient===0;
      const a=ok(o[j]), b=ok(n[j]);
      if(a&&b)both++; else if(!a&&b)fixed++; else if(a&&!b){broke++; if(ex.length<15)ex.push(`${g[j]}  old ${o[j]}  new ${n[j]}`);} else bothWrong++;
    }
  }
  const tot=both+fixed+broke+bothWrong;
  console.log(`${set}: words ${tot}, fixed ${fixed} (${(100*fixed/tot).toFixed(1)}%), broke ${broke} (${(100*broke/tot).toFixed(1)}%), both wrong ${bothWrong}`);
  console.log(ex.join('\n'));
}
