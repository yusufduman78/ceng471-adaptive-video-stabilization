# Report source

| File | Contents |
| --- | --- |
| `report.txt` | The report text in a small markup. Edit this file. |
| `refs.txt` | References, one per line: `key\|text\|URL`. Cite with `[@key]`. |
| `build.py`, `style.css` | Turn the text into HTML and print it to PDF. The cover and the abstract are in `build.py`. |
| `figs_charts.py` | Charts drawn from the measurements in `docs/`. |
| `figs_visual.py`, `figs_cover.py` | Figures computed from video frames. They need the prepared clips in `outputs/`. |
| `figures/` | The charts. Figures that contain NUS frames are not tracked because the data set states no license. |
| `technical-qa.md` | Defense notes. |

## Build

`python3 build.py` needs Node.js, Poppler (`pdftotext`) and Google Chrome (set `CHROME` to use another path). Fonts are STIX Two and Helvetica Neue, both part of macOS. If the script prints "page numbers changed, run again", run it a second time.

`student-number.txt` (one line, not tracked) fills the cover. Without it the PDF shows a placeholder.

Redraw figures with the project environment plus `matplotlib`: `python figs_charts.py`, or `python figs_visual.py slices stages` for selected ones. The untracked figures come from `python figs_visual.py slices stages crop_room samples`, `python figs_cover.py`, and `figures/app.jpg`, a screenshot of the web demo. They need the NUS clips; see [data preparation](../data/README.md).

## Markup

- `# Title`, `## Subsection {#key}`, and `#* Title` for an unnumbered heading. Numbers are assigned automatically.
- `:::fig key width | caption`, and `:::table key | caption | w:col,widths num:first-numeric-column` followed by the rows.
- Refer to items with `{f:key}` for figures, `{t:key}` for tables, `{s:key}` for sections and `{e:key}` for equations.
- `$...$` for inline math, `$$...$$` on its own line for display math.

KaTeX in `assets/katex` is MIT licensed. `figures/ransac.svg` contains a frame of `Walking_4` from [Shakiness-QuAD v1](https://doi.org/10.17632/zndt65jb5s.1), Dakkar et al. (2024), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), resized and annotated.
