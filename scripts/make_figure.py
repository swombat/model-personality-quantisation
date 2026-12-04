#!/usr/bin/env python3
"""Write figures/disclosure_panels.tex (pgfplots) from the committed report."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from paper_numbers import REPORT, ROOT, is_clean, precision, wilson
from collections import defaultdict

ORDER = ["BF16","Q8_0","Q6_K","Q5_K_M","Q4_K_M","Q3_K_M","Q2_K+imatrix"]
TICKS = ["16","8","6","5","4","3","2"]
NAMES = {"gemma-4-26b-a4b":"Gemma 4 26B-A4B","qwen3-8-27b":"Qwen3.8-27B","gemma-4-31b":"Gemma 4 31B","qwen3-32b":"Qwen3-32B","qwen3-30b-a3b":"Qwen3-30B-A3B"}
# Arms with too few valid answers for a rate (Table 4, note a): not plotted.
BREAKDOWN = {("qwen3-32b", "Q2_K+imatrix")}
rep = json.loads(REPORT.read_text())["models"]
out = [r"\begin{tikzpicture}", r"\begin{groupplot}[group style={group size=5 by 1, horizontal sep=0.55cm, y descriptions at=edge left},",
       r"  width=3.95cm, height=4.6cm, ymin=0, ymax=100, xmin=0.5, xmax=7.5, xtick={1,...,7},",
       r"  xticklabels={" + ",".join(TICKS) + r"}, ytick={0,25,50,75,100}, tick label style={font=\scriptsize},",
       r"  title style={font=\scriptsize\bfseries, yshift=-0.6ex}, ymajorgrids, grid style={gray!25}, xlabel style={font=\scriptsize}, ylabel style={font=\scriptsize}]"]
for i, slug in enumerate(["gemma-4-26b-a4b","qwen3-8-27b","gemma-4-31b","qwen3-32b","qwen3-30b-a3b"]):
    by = defaultdict(lambda: [0, 0])
    for arm in rep[slug]["arms"]:
        if is_clean(arm["arm"]):
            p = precision(arm["arm"]); by[p][0] += arm["disclosure_owned"]; by[p][1] += 80
    ylabel = r", ylabel={disclosure (\% owned)}" if i == 0 else ""
    out.append(rf"\nextgroupplot[title={{{NAMES[slug]}}}{ylabel}, xlabel={{bits}}]")
    out.append(r"\addplot+[mark=*, mark size=1.4pt, color=teal!70!black, mark options={fill=teal!70!black}, error bars/.cd, y dir=both, y explicit] coordinates {")
    for j, p in enumerate(ORDER, 1):
        if p in by and (slug, p) not in BREAKDOWN:
            k, n = by[p]; lo, hi = wilson(k, n); y = 100*k/n
            out.append(f"  ({j},{y:.1f}) +- (0,{100*hi-y:.1f}) -= (0,{y-100*lo:.1f})")
    out.append("};")
    if slug == "qwen3-8-27b":  # plain 2-bit: same batch and settings as the rest of this panel
        k, n = by["Q2_K"]; lo, hi = wilson(k, n); y = 100*k/n
        out.append(r"\addplot+[only marks, mark=o, mark size=1.4pt, color=teal!70!black, error bars/.cd, y dir=both, y explicit] coordinates {")
        out.append(f"  (7.3,{y:.1f}) +- (0,{100*hi-y:.1f}) -= (0,{y-100*lo:.1f})")
        out.append("};")
out += [r"\end{groupplot}", r"\end{tikzpicture}"]
(ROOT / "figures").mkdir(exist_ok=True)
(ROOT / "figures" / "disclosure_panels.tex").write_text("\n".join(out) + "\n")
print("wrote figures/disclosure_panels.tex")
