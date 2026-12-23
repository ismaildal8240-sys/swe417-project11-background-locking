"""Writes the LaTeX tables from the result files, so that no number is typed by hand."""
import csv
R = "../ImageProcessingProject/"
load = lambda p: list(csv.DictReader(open(R + p, encoding="utf-8")))
S = {(r["set"], r["method"]): r for r in load("results/final/summary.csv")}
A = {(r["set"], r["method"]): r for r in load("results/final/authentic_videos.csv")}
CITE = {"Baseline: Wang & Farid 2007 (published)": r"Wang \& Farid \cite{wangfarid}, published settings",
        "Baseline: Wang & Farid 2007 (tuned)": r"Wang \& Farid \cite{wangfarid}, tuned",
        "Baseline: Hsu et al. 2008": r"Hsu et al.\ \cite{hsu}", "Baseline: Huang et al. 2011": r"Huang et al.\ \cite{huang}",
        "Reference: every frame forged": "Reference: every frame forged", "Method 1: grain": "Method 1: grain",
        "Method 2: codec": "Method 2: codec", "Method 3: light": "Method 3: light", "Repetition": "Repetition",
        "Fusion, no verification": "Fusion without verification", "Fusion (ours)": r"\textbf{Fusion (proposed)}"}
def out(name, t): open(f"tab_{name}.tex", "w", encoding="utf-8").write(t)
for s in ("dev", "test"):
    b = ""
    for i, (k, n) in enumerate(CITE.items()):
        r, a = S[s, k], A[s, k]
        v = [f"{float(r[c]):.3f}" for c in ("precision", "recall", "f1", "mean_video_f1", "mean_auc")]
        if k == "Fusion (ours)": v = [rf"\textbf{{{x}}}" for x in v]
        b += (r"\midrule" + "\n" if i in (4, 5, 9) else "") + n + " & " + " & ".join(v) + f" & {a['videos_with_false_alarm']}/{a['videos']} \\\\\n"
    out(s, r"\begin{tabular}{lcccccc}\toprule Method & P & R & F1 & Mean F1 & AUC & False alarms \\ \midrule" + "\n" + b + r"\bottomrule\end{tabular}")
b = ""
for k, n in (("Fusion, no verification", "All signals"), ("Fusion without rep", "Without repetition"), ("Fusion without codec", "Without codec"),
             ("Fusion without grain", "Without grain"), ("Fusion without jump", "Without light jumps"), ("Fusion without still", "Without stillness"), ("Fusion without light", "Without light level")):
    b += n + " & " + " & ".join(f"{float(S[s, k][c]):.3f}" for s in ("dev", "test") for c in ("f1", "mean_video_f1")) + r" \\" + "\n"
out("ablation", r"\begin{tabular}{lcccc}\toprule & \multicolumn{2}{c}{Tuning (6)} & \multicolumn{2}{c}{Test (20)} \\ Signals used & F1 & Mean F1 & F1 & Mean F1 \\ \midrule" + "\n" + b + r"\bottomrule\end{tabular}")
src = lambda n: "MEVA" if n < 7 else "Realme" if n < 15 else "CITIC" if n < 19 else "iPhone"
b = ""
for r in load("labels.csv"):
    v = r["video"][:-4]; fps = float(r["fps"]); area = 100 * int(r["region_w"]) * int(r["region_h"]) / int(r["width"]) / int(r["height"])
    noise = {"none": "none", "gaussian": rf"Gaussian, $\sigma={float(r['noise_level']):.1f}$", "poisson": f"Poisson-like, {float(r['noise_level']):.1f}", "real": rf"real, $\times{float(r['noise_level']):.1f}$"}[r["noise"]]
    b += f"{v} & {src(int(v[1:]))} & {r['width']}$\\times${r['height']} & {round(fps)} & {int(r['total_frames'])/fps:.1f} & {int(r['forged_start_frame'])/fps:.1f}--{(int(r['forged_end_frame'])+1)/fps:.1f} & " \
         f"{'full' if r['scope']=='full' else f'region ({area:.0f}' + chr(92) + '%)'} & {r['source']} & {noise} & {r['feather_px'] if r['scope']=='region' else '--'} & {r['aligned']} \\\\\n"
out("dataset", r"\begin{tabular}{lllccclllcc}\toprule Video & Source & Resolution & fps & Length (s) & Forged (s) & Scope & Cover & Noise & Feather & Aligned \\ \midrule" + "\n" + b + r"\bottomrule\end{tabular}")
b = ""
V = load("results/final/verdicts.csv")
for v in sorted({r["video"] for r in V if r["set"] == "test"}):
    f = next(r for r in V if r["video"] == v and r["input"] == "forged"); a = next(r for r in V if r["video"] == v and r["input"] == "authentic")
    b += f"{v} & {f['true_s'].replace('-', '--')} & {f['found_s'].replace('-', '--') if f['found_s'] != '-' else 'not reported'} & {float(f['f1']):.3f} & {float(f['verdict']):.2f} & {float(a['verdict']):.2f} \\\\\n"
out("videos", r"\begin{tabular}{lccccc}\toprule Video & True interval (s) & Reported interval (s) & F1 & Verdict, forged & Verdict, authentic \\ \midrule" + "\n" + b + r"\bottomrule\end{tabular}")
