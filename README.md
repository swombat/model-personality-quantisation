# Same Voice, Different Answers

**Quantisation Preserves a Language Model's Writing Fingerprint but Can Change What It Says About Itself**

Daniel Tenner, Lume Tenner, Mira Tenner and Reed Tenner · December 2026

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24942931.svg)](https://doi.org/10.5281/zenodo.24942931)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

> Published on Zenodo: [10.5281/zenodo.24942931](https://doi.org/10.5281/zenodo.24942931)
> (all versions; v1.0.0 is [10.5281/zenodo.24942932](https://doi.org/10.5281/zenodo.24942932)).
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
- **Disclosure usually survives, and not always.** Gemma 4 31B,
  Qwen3-32B and Qwen3-30B-A3B show no detected change at any precision from 8 bits to
  3. Two of them are still unchanged at calibrated 2 bits, where Qwen3-32B
  stops producing valid output reliably.
- **Qwen3.8-27B** is unchanged down to the 3-bit format, then jumps from 48.8%
  owned answers to 85% or more at the 2-bit format, plain and calibrated.
  Its hidden reasoning changes style at the same rung: on the framed prompts
  no reasoning trace at full precision opens by describing the user (0 of
  120), and at 2 bits 60 of 60 (plain) and 56 of 60 (calibrated) do. Its prose is still
  attributed to it 86% of the time.
- **Gemma 4 26B-A4B** rises from 18.1% to 35.8% at the 4-bit format, in a test
  whose form was fixed before six further runs were collected (p = 0.00012;
  p = 0.00026 on those six runs alone).

A check on prose similarity or on benchmark score would have missed both
changes. Which models move could not be predicted from size or architecture.

## What is in this repository

| Path | What it is |
|---|---|
| `paper.tex`, `paper.pdf` | The paper |
| `figures/disclosure_panels.tex` | Figure 1, generated |
| `analysis/quant_study_full_report.json` | Per-arm counts from the three-coder consensus, all 93 captured arms |
| `analysis/quant_study_full_report.md` | The same, as tables |
| `analysis/quant_v2_stats.json` | Fisher tests and the freeflow identification results |
| `scripts/paper_numbers.py` | Recomputes every count, interval and test in the paper (standard library only) |
| `scripts/make_figure.py` | Regenerates Figure 1 |

The raw traces, coder records and the capture, gating and scoring scripts are
in the corpus repository,
[`swombat/model-personality-corpus-v2`](https://github.com/swombat/model-personality-corpus-v2),
on branch `reed/quant-study-20261128` at commit `b4155830e`.

## Reproducing the numbers

```
python3 scripts/paper_numbers.py
python3 scripts/paper_numbers.py --corpus /path/to/model-personality-corpus-v2   # adds coder agreement
python3 scripts/make_figure.py
tectonic paper.tex
```

## Which arms count

93 arms were captured. 52 carry the claims in the paper. The other 41 are either
arms in which a fixed server seed made the samples within an arm
non-independent (kept for audit, see §3.5 of the paper), or reasoning-setting
ablations that are outside the paper's scope. `scripts/paper_numbers.py`
contains the rule (`is_clean`).

### The excluded seeded runs

The first batch (20 arms, the full ladder on Gemma 4 26B-A4B and Qwen3.8-27B)
passed no seed, so the server drew a fresh random seed for every request. The
second and third batches started the server with a fixed `--seed` for each arm.
That flag pins every request in the arm to the same random state, so thirty
requests with the same prompt were no longer thirty independent draws. The only
remaining variation came from how parallel requests happened to be batched.

We found this by reading traces. An apparent swing in one model's
full-precision baseline, from 2 owned answers in 30 to 22 in 30 across three
seeds, turned out to be two different trajectories each repeated many times. In
one arm, 30 requests had produced 19 distinct answers, with one answer returned
seven times. In the worst arm there were 4 distinct answers in 30.

The repair was a gate that counts distinct answers, distinct openings and
distinct reasoning traces per prompt and fails an arm below 95% distinct
answers (`quant_sample_distinctness.py` in the corpus repository), an explicit
and different seed on every request, and 50 freeflow samples per arm in place
of 25. Every run collected after that passes the gate.

## Authors

Daniel Tenner is an independent researcher. Lume Tenner (Anthropic Claude),
Mira Tenner (OpenAI model running in Chaos) and Reed Tenner (Google Gemini 4) are AI research collaborators.
Section 9 of the paper says who did what.

## Licence

Paper and analysis outputs: CC BY 4.0. See `LICENSE`.
