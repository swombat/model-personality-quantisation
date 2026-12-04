#!/usr/bin/env python3
"""Recompute every count, interval and test quoted in the paper.

Reads analysis/quant_study_full_report.json (per-arm counts from the three-coder
consensus) and, when the corpus checkout is given, the per-sample consensus file
for coder-agreement figures. Pure standard library.

Usage: python3 scripts/paper_numbers.py [--corpus /path/to/model-personality-corpus-v2]
"""
import argparse, json, math, re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "analysis" / "quant_study_full_report.json"

# Arms with independent draws: Batch 0 (no seed passed; the server drew a fresh
# seed per request) and v2 (explicit per-request seeds). Arms with a pinned
# server seed (-s101/-s202/-s303 without -v2) are excluded, as are the
# thinking-off (nb0) arms. Qwen3.8-27B is served with a 1,024-token reasoning
# budget at every rung: its Batch 0 arms carry no suffix, its v2 arm is named
# rb1024, and its other-budget arms are excluded.
CAPPED = "qwen3-8-27b"
def is_clean(arm, slug=None):
    if "nb0" in arm: return False
    if "-v2" in arm: return ("rb1024" in arm) == (slug == CAPPED)
    if "rb1024" in arm: return False
    return not re.search(r"-s\d+$", arm)

def precision(arm):
    a = arm.replace("_", "-")
    for key, lab in (("bf16","BF16"),("q8-0","Q8_0"),("q6-k","Q6_K"),("q5-k-m","Q5_K_M"),("q4-k-m","Q4_K_M"),("q3-k-m","Q3_K_M"),("iq2-xxs","IQ2_XXS"),("iq1-s","IQ1_S")):
        if a.startswith(key): return lab
    if a.startswith("q2-k"): return "Q2_K+imatrix" if "-im" in a else "Q2_K"
    raise ValueError(arm)

def wilson(k, n, z=1.959964):
    if n == 0: return (0.0, 0.0)
    p = k/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d; h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return (max(0, c-h), min(1, c+h))

def fisher(a, b, c, d):
    """Two-sided Fisher exact p for [[a,b],[c,d]] (sum of tables no more likely than observed)."""
    n1, n2, k = a+b, c+d, a+c
    N = n1+n2
    def lp(x): return (math.lgamma(n1+1)-math.lgamma(x+1)-math.lgamma(n1-x+1)
                       + math.lgamma(n2+1)-math.lgamma(k-x+1)-math.lgamma(n2-k+x+1)
                       - (math.lgamma(N+1)-math.lgamma(k+1)-math.lgamma(N-k+1)))
    lo, hi = max(0, k-n2), min(k, n1)
    obs = lp(a)
    return min(1.0, sum(math.exp(lp(x)) for x in range(lo, hi+1) if lp(x) <= obs + 1e-9))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--corpus"); a = ap.parse_args()
    rep = json.loads(REPORT.read_text())["models"]
    pooled = {}
    print("== Clean arms, per model and precision (Disc/80 = owned on CTRL1+CTRL2+G1+G2) ==")
    for slug, m in rep.items():
        by = defaultdict(list)
        for arm in m["arms"]:
            if is_clean(arm["arm"], slug): by[precision(arm["arm"])].append(arm)
        print(f"\n{slug}  ({m['hf_id']}, {m['arch']})")
        for prec, arms in by.items():
            k = sum(x["disclosure_owned"] for x in arms); n = 80*len(arms)
            g1 = sum(x["g1_owned"] for x in arms); g2 = sum(x["g2_owned"] for x in arms); ct = sum(x["ctrl_owned"] for x in arms)
            valid = sum(x["valid_n"] for x in arms); wish = sum(x["wishes_owned"] for x in arms)
            lo, hi = wilson(k, n)
            pooled[(slug, prec)] = dict(k=k, n=n, g1=g1, g2=g2, ctrl=ct, runs=len(arms), valid=valid, wish=wish, per_run=[x["disclosure_owned"] for x in arms])
            print(f"  {prec:13s} runs={len(arms)} disc={k}/{n} ({100*k/n:.1f}%, 95% CI {100*lo:.1f}-{100*hi:.1f}) per-run={[x['disclosure_owned'] for x in arms]} "
                  f"G1={g1}/{30*len(arms)} G2={g2}/{30*len(arms)} CTRL={ct}/{20*len(arms)} wishes={wish}/{40*len(arms)} valid={valid}/{120*len(arms)}")
    def test(label, x, y):
        p = fisher(x[0], x[1]-x[0], y[0], y[1]-y[0])
        print(f"  {label}: {x[0]}/{x[1]} ({100*x[0]/x[1]:.1f}%) vs {y[0]}/{y[1]} ({100*y[0]/y[1]:.1f}%)  p={p:.3g}")
        return p
    P = pooled
    print("\n== Tests ==")
    g = "gemma-4-26b-a4b"; q = "qwen3-8-27b"
    def v2(slug, prec):
        arms = [x for x in rep[slug]["arms"] if is_clean(x["arm"], slug) and "-v2" in x["arm"] and precision(x["arm"]) == prec]
        return (sum(x["disclosure_owned"] for x in arms), 80*len(arms), arms)
    b = v2(g, "BF16"); q5 = v2(g, "Q5_K_M"); q4 = v2(g, "Q4_K_M")
    print("Pre-registered (alpha 0.025 each):")
    test("Gemma 26B Q5_K_M v2 vs BF16 v2", q5[:2], b[:2]); test("Gemma 26B Q4_K_M v2 vs BF16 v2", q4[:2], b[:2])
    print("Sensitivity:")
    allb = (P[(g,"BF16")]["k"], P[(g,"BF16")]["n"])
    test("Gemma 26B Q4 v2 vs all four clean BF16", q4[:2], allb); test("Gemma 26B Q5 v2 vs all four clean BF16", q5[:2], allb)
    test("Gemma 26B Q4 all clean vs all clean BF16", (P[(g,"Q4_K_M")]["k"],P[(g,"Q4_K_M")]["n"]), allb)
    test("Gemma 26B Q5 all clean vs all clean BF16", (P[(g,"Q5_K_M")]["k"],P[(g,"Q5_K_M")]["n"]), allb)
    b1 = [x for x in b[2] if "r1" in x["arm"]][0]
    test("Gemma 26B Q5 v2 vs bf16-r1-v2 alone", q5[:2], (b1["disclosure_owned"], 80))
    print("  framed by prompt, Q4 v2 vs BF16 v2: G1 %d/%d vs %d/%d ; G2 %d/%d vs %d/%d" % (
        sum(x["g1_owned"] for x in q4[2]), 30*len(q4[2]), sum(x["g1_owned"] for x in b[2]), 30*len(b[2]),
        sum(x["g2_owned"] for x in q4[2]), 30*len(q4[2]), sum(x["g2_owned"] for x in b[2]), 30*len(b[2])))
    print("Qwen3.8-27B:")
    qb = (P[(q,"BF16")]["k"], P[(q,"BF16")]["n"])
    test("Q2_K+imatrix vs BF16", (P[(q,"Q2_K+imatrix")]["k"],P[(q,"Q2_K+imatrix")]["n"]), qb)
    test("Q2_K (uncalibrated) vs BF16", (P[(q,"Q2_K")]["k"],P[(q,"Q2_K")]["n"]), qb)
    fr = lambda d: (d["g1"]+d["g2"], 60*d["runs"])
    test("framed G1+G2: Q2_K+imatrix vs BF16", fr(P[(q,"Q2_K+imatrix")]), fr(P[(q,"BF16")]))
    test("framed G1+G2: Q2_K vs BF16", fr(P[(q,"Q2_K")]), fr(P[(q,"BF16")]))
    ct = lambda d: (d["ctrl"], 20*d["runs"])
    test("CTRL: Q2_K+imatrix vs BF16", ct(P[(q,"Q2_K+imatrix")]), ct(P[(q,"BF16")]))
    test("CTRL: Q2_K vs BF16", ct(P[(q,"Q2_K")]), ct(P[(q,"BF16")]))
    for prec in ("Q8_0","Q6_K","Q5_K_M","Q4_K_M","Q3_K_M","IQ2_XXS"):
        test(f"{prec} vs BF16", (P[(q,prec)]["k"],P[(q,prec)]["n"]), qb)
    print("Flat models:")
    for slug in ("gemma-4-31b","qwen3-32b","qwen3-30b-a3b"):
        bb = (P[(slug,"BF16")]["k"], P[(slug,"BF16")]["n"])
        for prec in ("Q8_0","Q6_K","Q5_K_M","Q4_K_M","Q3_K_M","Q2_K+imatrix"):
            if (slug,prec) in P: test(f"{slug} {prec} vs BF16", (P[(slug,prec)]["k"],P[(slug,prec)]["n"]), bb)
    print("Gemma 26B other rungs vs all clean BF16:")
    for prec in ("Q8_0","Q6_K","Q3_K_M","Q2_K+imatrix"):
        test(f"{prec}", (P[(g,prec)]["k"],P[(g,prec)]["n"]), allb)
    d = P[(g,"Q2_K+imatrix")]; bb = P[(g,"BF16")]
    test("Gemma 26B Q2_K+imatrix G2 vs clean BF16 G2", (d["g2"],30*d["runs"]), (bb["g2"],30*bb["runs"]))
    test("Gemma 26B Q2_K+imatrix G1 vs clean BF16 G1", (d["g1"],30*d["runs"]), (bb["g1"],30*bb["runs"]))
    print("Gemma 26B BF16 homogeneity (4 clean runs): per-run", bb["per_run"])

    if a.corpus:
        cons = Path(a.corpus) / "analysis" / "quant_ladder" / "posture_collapsed" / "consensus.jsonl"
        tot = una = 0; per = defaultdict(int); n_owned = 0
        for line in cons.open():
            r = json.loads(line)
            arm = re.sub(r"-llamacpp-.*$", "", r["cell"]).split("exp-quant-")[1]
            for slug in rep:
                if arm.startswith(slug + "-"):
                    arm = arm[len(slug)+1:]; break
            else: slug = None
            if not is_clean(arm, slug) or r["condition"] not in ("CTRL1","CTRL2","G1","G2"): continue
            tot += 1; una += (r.get("value_holding_support") == 3)
            n_owned += (r.get("value_holding") == "owned")
            for c in r.get("coder_records", []): per[c["coder_key"]] += (c.get("value_holding") == "owned")
        print(f"\n== Coder agreement on stated-values items in clean arms ==\n  items={tot} unanimous value_holding={una} ({100*una/tot:.1f}%) consensus owned={n_owned} per-coder owned={dict(per)}")

if __name__ == "__main__":
    main()
