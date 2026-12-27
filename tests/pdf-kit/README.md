# PDF test kit

Arabic PDFs for checking that text copied out of a PDF works in Tashkeel.
They are test files only and are not part of the extension.

## How to test (about two minutes)

1. Open a PDF from this folder in Chrome (drag it onto a tab).
2. Select all, copy.
3. Right-click the Tashkeel toolbar icon, choose "Open paste page", paste, and run it.
4. Compare with the table. Then try the same from Preview or Adobe Reader: other
   PDF apps copy text differently, and only Chrome's viewer is covered by
   `tests/pdf_text.test.mjs`.

| File | What it is | What to look for |
|---|---|---|
| `arabic-guide.pdf` | An 8-page guide in Arabic, made with XeTeX | Sentences are fully marked. A few words have a stray space inside (`الثانو ية`) |
| `arabic-exam.pdf` | A 4-page maths exam, made with xdvipdfmx | Its ي copies as the look-alike ی (Farsi yeh). Those words must still get marks |

The stray spaces, and formulas that come out jumbled, are how the PDFs copy,
before Tashkeel sees the text. A word split by a space is read as two words.

## Where the files come from

Both are documentation of the LaTeX package `sexam`
(<https://ctan.org/pkg/sexam>), unmodified apart from their file names, under the
[LaTeX Project Public License](https://www.latex-project.org/lppl/):
`sexam_wexam_doc_ar.pdf` and `bac_template-DZ.pdf`. The package's sources are at
that address.

The `.txt` files hold the text Chrome's viewer copies from the PDFs.
