# What's new in Tashkeel

## Next version (unreleased)

- **Right tashkeel for text with links and formatting.** A word split by bold,
  colour or a link (الأطفال with a bold ال) was read as separate words, and a sentence with
  a link in it as separate sentences. Both are now read whole.
  With about one link per eight words, wrong words on news sentences drop from
  30% to 21%, the same as for text without links; with bold letters, from 31% to
  21%.
- **Words with one mark are completed.** A short text with the odd mark (رسمياً)
  was skipped as already done. It now gets its missing marks, and marks the
  author wrote are always kept.
- **Text inside web components** is processed; it used to be reported as
  "no Arabic text". Large decorative first letters are read with their word.
- **PDF tabs and Chrome's own pages**, where extensions cannot work, now open the
  paste page. In a PDF, select text and right-click to send it there.
- **Persian and Urdu pages are recognized** and left alone instead of getting wrong
  tashkeel. Select the text to add it anyway.

## Version 1.2

**A new, more accurate — and faster — diacritization model.**

- Tashkeel now uses **CATT** (Character-based Arabic Tashkeel Transformer)
  instead of Shakkala. On a new benchmark of everyday learner sentences, the
  share of words with a wrong mark drops from 30% to about 13%; on news text
  (WikiNews) from 38% to about 21%. Common verbs like أُحِبُّ and أَدْرُسُ, which the
  old model often got wrong, now come out right. Details and the benchmark
  itself are in `eval/README.md` (`npm run eval`).
- **Much faster.** The model now runs on ONNX Runtime's WebAssembly engine,
  with several CPU threads, in a dedicated background page. Measured in Chrome
  (`dev/bench/README.md`): a short selection takes ~15–25 ms instead of ~0.8 s,
  and a long news page ~4–7 s instead of ~37 s, depending on the number of CPU
  cores. The first lines of a page appear within moments of the click.
- Still entirely on your device and offline. The model inside the extension
  grows from about 5 MB to about 19 MB, plus the 15 MB WebAssembly engine.
- New permission: **offscreen**, for that background page (no new access to
  any website; it shows no install warning). It closes itself after a few
  idle minutes to free memory.
- The paste page has a link for rating Tashkeel on the Web Store, like the
  toolbar icon's right-click menu.
- Text in Arabic **presentation forms** (often what copying from a PDF
  gives) now gets marks; it used to be left bare. Joined signs such as ﷲ and ﻻ
  are written out as letters, so each letter can carry its mark, and vowel
  marks stored as separate characters no longer split words.
- Needs Chrome 116 or later (older versions lack parts of the background-page
  support the new engine uses).
- The paste page stays responsive while a long text is being processed.
- Output marks are written in Unicode's canonical order (vowel, then shadda),
  so copied text compares and searches consistently.

## Version 1.1

A small maintenance release.

- **Rate Tashkeel**: the toolbar icon's right-click menu now has a "★ Rate
  Tashkeel on the Web Store" shortcut that opens the listing's reviews — the
  main way other Arabic learners find the extension. No change to how
  diacritization works.
- The "Homepage" link on the extension's details page now points at the
  project repository instead of the author's GitHub profile.

## Version 1.0

The first release. Tashkeel adds full diacritics (tashkeel / harakat) to
Arabic text on any web page, entirely on your device.

### Core

- **Diacritize any page**: highlight Arabic text and click the icon to rewrite
  it in place with full tashkeel. Click with nothing selected and the whole
  page is diacritized.
- **Results appear as they are computed.** The page fills in progressively
  instead of freezing until everything is done — a full news homepage finishes
  in a few seconds, with the first results on screen in about a second.
- **Right-click menu**: "Add tashkeel (أضف تشكيل)" on a selection, "Add
  tashkeel to the whole page" anywhere, and "Remove tashkeel (أزل تشكيل)" to
  take it back.
- **Remove / undo**: "Remove tashkeel" undoes exactly what the extension
  added, and nothing else — text that arrived with its own diacritics (a
  Qur'an, a poem, a learning site) is never stripped, and anything you edited
  afterwards is left alone.
- **Keyboard shortcut**: Alt+Shift+N (⌥+Shift+N on Mac), remappable at
  chrome://extensions/shortcuts.
- **Works in text boxes**: select text inside an input field or a comment box
  and it gets tashkeel in place. (Rich editors that keep their own copy of the
  document — Google Docs, and some chat composers — may re-render and drop it;
  use the paste page for those.)
- **Paste page**: right-click the toolbar icon → "Open paste page" for a
  simple paste-and-copy page — useful in apps where the page can't be edited
  directly (Google Docs, Word Online).

### Fast & private

- **Runs entirely on your device (WebAssembly SIMD).** No text ever leaves the
  browser; nothing is sent to a server.
- **Non-Arabic content is skipped entirely.** English text, numbers, links and
  site chrome no longer waste processing time.
- **No first-click delay.** The model warms up in the background when the
  browser starts, so the first use is as fast as every other.
- **Smart re-runs**: running again on the same page only processes text that is
  new since the last run. On sites that keep loading articles as you scroll,
  scroll down and run again — only the new content is processed, and text that
  already has tashkeel is left alone.
- **The extension only runs when you invoke it** (icon, menu, or shortcut) —
  no presence on pages you never use it on, and websites cannot detect that it
  is installed.

### Interface

- **English-first interface**: menu items, buttons and messages are in English
  (with Arabic alongside where it helps) — the extension is for people learning
  Arabic, so the controls shouldn't require reading tashkeel to operate.
