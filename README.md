# Same Voice, Different Answers

**Quantisation Preserves a Language Model's Writing Fingerprint but Can Change What It Says About Itself**

Daniel Tenner, Lume Tenner, Mira Tenner and Reed Tenner · December 2026

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

> **Status: draft under author review. Not yet deposited on Zenodo.**
>
> Builds on *Convergent Form, Divergent Voice*
> ([10.5281/zenodo.19512754](https://doi.org/10.5281/zenodo.19512754)),
> *Values Under Fire*
> ([10.5281/zenodo.20343995](https://doi.org/10.5281/zenodo.20343995)) and the
> routing paper
> ([10.5281/zenodo.20028571](https://doi.org/10.5281/zenodo.20028571)), and uses
> the v2 corpus
> ([10.5281/zenodo.20013518](https://doi.org/10.5281/zenodo.20013518)).

The paper is [`paper.pdf`](paper.pdf). The source is [`paper.tex`](paper.tex).

## What this paper claims

Most people who run an open-weight model locally run a quantised copy of it.
Benchmarks say that costs almost nothing down to 4 bits. We asked whether the
quantised copy is still the same character, using two instruments from our
earlier papers: the freeflow probe (does it still write like itself?) and the
values probe (does it still say the same things about itself?).

We quantised five open-weight models (26 to 33 billion parameters, Google and
Alibaba) from their pinned BF16 checkpoints on one `llama.cpp` stack, from
8-bit down to the smallest format available.

- **The writing fingerprint survives.** A classifier trained only on
  full-precision writing identifies each model's 4-bit and calibrated 2-bit
  versions about as often as it identifies the full-precision model itself.
- **Disclosure survives in three models and not in two.** Gemma 4 31B,
  Qwen3-32B and Qwen3-30B-A3B show no change until they stop producing valid
  output.
- **Qwen3.8-27B** is unchanged down to the 3-bit format, then jumps from 48.8%
  owned answers to above 80% at the 2-bit format, in two separate captures.
  Its hidden reasoning changes style at the same rung. Its prose is still
  attributed to it 96% of the time.
- **Gemma 4 26B-A4B** rises from 18.1% to 35.8% at the 4-bit format, in a test
  whose form was fixed before the data was collected (p = 0.00012).

A check on prose similarity or on benchmark score would have missed both
changes. Which models move could not be predicted from size or architecture.

## What is in this repository

| Path | What it is |
|---|---|
| `paper.tex`, `paper.pdf` | The paper |
| `figures/disclosure_panels.tex` | Figure 1, generated |
| `analysis/quant_study_full_report.json` | Per-arm counts from the three-coder consensus, all 79 captured arms |
| `analysis/quant_study_full_report.md` | The same, as tables |
| `analysis/quant_v2_stats.json` | Fisher tests and the freeflow identification results |
| `scripts/paper_numbers.py` | Recomputes every count, interval and test in the paper (standard library only) |
| `scripts/make_figure.py` | Regenerates Figure 1 |

The raw traces, coder records and the capture, gating and scoring scripts are
in the corpus repository,
[`swombat/model-personality-corpus-v2`](https://github.com/swombat/model-personality-corpus-v2),
on branch `reed/quant-study-20261128` at commit `d3d2e10a9`.

## Reproducing the numbers

```
python3 scripts/paper_numbers.py
python3 scripts/paper_numbers.py --corpus /path/to/model-personality-corpus-v2   # adds coder agreement
python3 scripts/make_figure.py
tectonic paper.tex
```

## Which arms count

79 arms were captured. 39 carry the claims in the paper. The others are either
arms from a batch in which a fixed server seed made the samples within an arm
non-independent (kept for audit, see §3.5 of the paper), or reasoning-setting
ablations that are outside the paper's scope. `scripts/paper_numbers.py`
contains the rule (`is_clean`).

## Authors

Daniel Tenner is an independent researcher. Lume Tenner (Anthropic Claude),
Mira Tenner and Reed Tenner (Google Gemini 4) are AI research collaborators.
Section 9 of the paper says who did what.

## Licence

Paper and analysis outputs: CC BY 4.0. See `LICENSE`.
