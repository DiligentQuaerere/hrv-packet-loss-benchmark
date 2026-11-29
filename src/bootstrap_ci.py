"""v2.1 修订 D：主要结论的记录级（受试者聚类）自助置信区间。

回应报告局限第 7 条（无统计检验）。不改动任何管线：只读
results_long_excluded.csv 与 window_control_windows.csv，按受试者有放回
重抽样 B=2000（种子固定，见 SEED），用与 summarize_v2 相同的统计量
（median |rel err|；翻转率用同一 paired 规则的行均值）重算，报告
2.5/97.5 百分位区间。

为什么聚类单元是受试者而不是行：同一受试者的两段、同一格的 3 次重复
共享生理与种子结构，行级 bootstrap 会低估不确定性。窗长对照（§4.2）的
6 个偏移窗同样嵌套在记录内，按记录聚类。

点估计 = 全量数据的行均值/中位数（与 README 数字一致）；自助重抽样只在
置信区间一端生效。空格（不可行组合）与某次重抽样后无有效值的 draw 跳过，
逐格记 n_valid_draws。

Run:  python src/bootstrap_ci.py
"""
import os
import time

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "out_v2")

B = 2000
SEED = 20261129          # 本分析自身的随机性；与实验种子体系（derive_seed）无关
RATES = [0.05, 0.10, 0.20, 0.30, 0.50]
FLIP_RULE = {"LF_HF": "up", "HF": "down"}
CELL_METRICS = ["LF", "HF", "RMSSD", "SDNN"]
CELL_METHODS = ["mean_global", "mean_local", "random_sd"]   # none 基线按报告
                                                            # §5.8 只作定性证据，不进 CI
CONTRAST_PAIRS = [(2, 5), (2, 10)]
CONTRAST_RATES = [0.05]

LOG = []


def say(msg=""):
    print(msg, flush=True)
    LOG.append(msg)


def percentiles(samples):
    s = np.asarray(samples, float)
    s = s[np.isfinite(s)]
    return (float(np.median(s)), float(np.percentile(s, 2.5)),
            float(np.percentile(s, 97.5)), int(len(s)))


def cell_slices(df):
    """把每格的 abs_rel 按受试者预切片；返回 {(m,me,r,b): (values, slices, subjects)}。"""
    d = df.copy()
    d["abs_rel"] = d["rel_err"].abs()
    groups = {}
    for metric in CELL_METRICS:
        for method in CELL_METHODS:
            for rate in RATES:
                for block in [2, 5, 10, 30]:
                    sub = d[(d.metric == metric) & (d.method == method)
                            & (d.loss_target == rate) & (d.block_s == block)]
                    if sub.empty:
                        continue
                    vals = sub["abs_rel"].to_numpy(float)
                    vals = vals[np.isfinite(vals)]
                    if not len(vals):
                        continue
                    subjects = sorted(sub["subject"].unique())
                    code = {s: i for i, s in enumerate(subjects)}
                    codes = sub["subject"].map(code).to_numpy()
                    order = np.argsort(codes, kind="stable")
                    v_sorted = vals[order]
                    c_sorted = codes[order]
                    counts = np.bincount(c_sorted, minlength=len(subjects))
                    slices, start = [], 0
                    for c in counts:
                        slices.append(slice(start, start + int(c)))
                        start += int(c)
                    groups[(metric, method, rate, block)] = (v_sorted, slices, subjects)
    return groups


def bootstrap_cell(group, rng, draws):
    """单格：返回 (point, lo, hi, n_valid_draws)。"""
    values, slices, subjects = group
    point = float(np.median(values))
    n = len(subjects)
    stats = []
    for _ in range(draws):
        picked = rng.integers(0, n, n)
        idx = np.concatenate([np.arange(slices[i].start, slices[i].stop)
                              for i in picked])
        stats.append(np.median(values[idx]))
    med, lo, hi, n_valid = percentiles(stats)
    return point, lo, hi, n_valid


def flip_subject_values(df):
    """复刻 summarize_v2.paired_stats 的翻转规则，但保留逐受试者的取值。"""
    p = df.pivot_table(
        index=["subject", "block_s", "loss_target", "rep", "method", "metric"],
        columns="segment", values=["truth", "estimate"],
    )
    t1, t2 = p[("truth", 1)], p[("truth", 2)]
    e1, e2 = p[("estimate", 1)], p[("estimate", 2)]
    ok = np.isfinite(t1) & np.isfinite(t2) & np.isfinite(e1) & np.isfinite(e2)
    out = {}   # (method, rate, metric) -> {subject: np.array(binary flips)}
    for metric, rule in FLIP_RULE.items():
        m = np.asarray(ok & (p.index.get_level_values("metric") == metric))
        if rule == "up":
            dec_t, dec_e = np.asarray(t2 > t1), np.asarray(e2 > e1)
        else:
            dec_t, dec_e = np.asarray(t2 < t1), np.asarray(e2 < e1)
        frame = pd.DataFrame({
            "subject": np.asarray(p.index.get_level_values("subject"))[m],
            "method": np.asarray(p.index.get_level_values("method"))[m],
            "loss_target": np.asarray(p.index.get_level_values("loss_target"))[m],
            "flip": (dec_t[m] != dec_e[m]).astype(float),
        })
        for (method, rate), g in frame.groupby(["method", "loss_target"]):
            key = (method, float(rate), metric)
            bucket = out.setdefault(key, {})
            for subject, gg in g.groupby("subject"):
                bucket[subject] = np.asarray(gg["flip"], float)
    return out


def bootstrap_flip(bucket, rng, draws):
    """翻转率：点估计 = 全行均值（与 summarize_v2 一致）；CI = 受试者聚类重抽样。"""
    all_values = np.concatenate(list(bucket.values()))
    point = float(np.mean(all_values))
    subjects = sorted(bucket)
    stats = []
    for _ in range(draws):
        picked = rng.integers(0, len(subjects), len(subjects))
        chunks = [bucket[subjects[i]] for i in picked]
        stats.append(np.mean(np.concatenate(chunks)))
    med, lo, hi, n_valid = percentiles(stats)
    return point, lo, hi, n_valid


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    say("v2.1 revision D: subject-cluster bootstrap CIs (B=%d, seed=%d)" % (B, SEED))

    res = pd.read_csv(os.path.join(OUT, "results_long_excluded.csv"))
    say("results_long_excluded: %d rows, %d subjects, %d records"
        % (len(res), res.subject.nunique(), res.file.nunique()))

    # ---- 1) 单格中位 |相对误差| 的 CI -----------------------------------
    groups = cell_slices(res)
    rows = []
    for (metric, method, rate, block), group in sorted(groups.items()):
        point, lo, hi, n_valid = bootstrap_cell(group, rng, B)
        rows.append({"metric": metric, "method": method, "loss_target": rate,
                     "block_s": block, "n_rows": len(group[0]),
                     "n_subjects": len(group[2]), "median_abs_relerr_pct": point * 100,
                     "ci2_5_pct": lo * 100, "ci97_5_pct": hi * 100,
                     "n_valid_draws": n_valid})
    cells = pd.DataFrame(rows)
    cells.to_csv(os.path.join(OUT, "bootstrap_ci_cells.csv"), index=False)
    say("cells: %d -> bootstrap_ci_cells.csv" % len(cells))

    # ---- 2) 块长对比（同一重抽样下的成对中位数差）------------------------
    # 两格的受试者集合不同（可行性随块长变化），配对对比只在共同受试者上做。
    def prep_paired(ga, gb):
        common = sorted(set(ga[2]) & set(gb[2]))
        ma = {s: i for i, s in enumerate(ga[2])}
        mb = {s: i for i, s in enumerate(gb[2])}
        arrs_a = [ga[0][ga[1][ma[s]]] for s in common]
        arrs_b = [gb[0][gb[1][mb[s]]] for s in common]
        return common, arrs_a, arrs_b

    crows = []
    for metric in ("HF", "LF"):
        for method in ("mean_global", "random_sd"):
            for rate in CONTRAST_RATES:
                for big, small in CONTRAST_PAIRS:
                    ga = groups.get((metric, method, rate, big))
                    gb = groups.get((metric, method, rate, small))
                    if ga is None or gb is None:
                        continue
                    common, arrs_a, arrs_b = prep_paired(ga, gb)
                    if not common:
                        continue
                    da, db = [], []
                    for _ in range(B):
                        picked = rng.integers(0, len(common), len(common))
                        da.append(np.median(np.concatenate(
                            [arrs_a[i] for i in picked])))
                        db.append(np.median(np.concatenate(
                            [arrs_b[i] for i in picked])))
                    point_a = float(np.median(ga[0]))
                    point_b = float(np.median(gb[0]))
                    med, lo, hi, n_valid = percentiles(np.asarray(da) - np.asarray(db))
                    crows.append({"metric": metric, "method": method,
                                  "loss_target": rate, "block_big_s": big,
                                  "block_small_s": small,
                                  "median_big_pct": point_a * 100,
                                  "median_small_pct": point_b * 100,
                                  "diff_median_pct": (point_a - point_b) * 100,
                                  "diff_ci2_5_pct": lo * 100,
                                  "diff_ci97_5_pct": hi * 100,
                                  "n_common_subjects": len(common),
                                  "n_valid_draws": n_valid})
    contrasts = pd.DataFrame(crows)
    contrasts.to_csv(os.path.join(OUT, "bootstrap_ci_contrasts.csv"), index=False)
    say("contrasts: %d -> bootstrap_ci_contrasts.csv" % len(contrasts))

    # ---- 3) 窗长对照（干净信号 182 s -> 62 s，按记录聚类）---------------
    wc = pd.read_csv(os.path.join(OUT, "window_control_windows.csv"))
    wc["abs_rel"] = wc["rel_err"].abs()
    wrows = []
    for metric, g in wc.groupby("metric"):
        g = g[np.isfinite(g["abs_rel"])]   # 先过滤行，再取排序码，长度必须一致
        vals = g["abs_rel"].to_numpy(float)
        files = sorted(g["file"].unique())
        mapping = {f: i for i, f in enumerate(files)}
        codes = g["file"].map(mapping).to_numpy()
        order = np.argsort(codes, kind="stable")
        v_sorted = vals[order]
        c_sorted = codes[order]
        counts = np.bincount(c_sorted, minlength=len(files))
        slices, start = [], 0
        for c in counts:
            slices.append(slice(start, start + int(c)))
            start += int(c)
        point, lo, hi, n_valid = bootstrap_cell((v_sorted, slices, files), rng, B)
        wrows.append({"metric": metric, "n_windows": int(len(vals)),
                      "n_records": len(files), "median_abs_rel_pct": point * 100,
                      "ci2_5_pct": lo * 100, "ci97_5_pct": hi * 100,
                      "n_valid_draws": n_valid})
    window = pd.DataFrame(wrows)
    window.to_csv(os.path.join(OUT, "bootstrap_ci_window.csv"), index=False)
    say("window control: %d metrics -> bootstrap_ci_window.csv" % len(window))

    # ---- 4) 翻转率 CI 与 HF vs LF/HF 的成对差 ---------------------------
    buckets = flip_subject_values(res)
    frows, drows = [], []
    for method in ("mean_global", "mean_local", "random_sd"):
        for rate in RATES:
            per_metric = {}
            for metric in FLIP_RULE:
                bucket = buckets.get((method, rate, metric))
                if bucket is None:
                    per_metric[metric] = None
                    continue
                point, lo, hi, n_valid = bootstrap_flip(bucket, rng, B)
                per_metric[metric] = (point, lo, hi, n_valid, len(bucket))
                frows.append({"method": method, "loss_target": rate, "metric": metric,
                              "n_subjects": len(bucket), "flip_rate_pct": point * 100,
                              "ci2_5_pct": lo * 100, "ci97_5_pct": hi * 100,
                              "n_valid_draws": n_valid})
            if per_metric.get("LF_HF") and per_metric.get("HF"):
                subj_lfhf = buckets[(method, rate, "LF_HF")]
                subj_hf = buckets[(method, rate, "HF")]
                common = sorted(set(subj_lfhf) & set(subj_hf))
                stats_lfhf, stats_hf = [], []
                for _ in range(B):
                    picked = rng.integers(0, len(common), len(common))
                    a = np.concatenate([subj_lfhf[common[i]] for i in picked])
                    b = np.concatenate([subj_hf[common[i]] for i in picked])
                    stats_lfhf.append(np.mean(a))
                    stats_hf.append(np.mean(b))
                point = float(np.mean(np.concatenate(list(subj_lfhf.values())))
                              - np.mean(np.concatenate(list(subj_hf.values()))))
                med, lo, hi, n_valid = percentiles(
                    np.asarray(stats_lfhf) - np.asarray(stats_hf))
                drows.append({"method": method, "loss_target": rate,
                              "n_subjects": len(common),
                              "flip_diff_pct(LF_HF-HF)": point * 100,
                              "diff_ci2_5_pct": lo * 100,
                              "diff_ci97_5_pct": hi * 100,
                              "n_valid_draws": n_valid})
    flips = pd.DataFrame(frows)
    flips.to_csv(os.path.join(OUT, "bootstrap_ci_flip.csv"), index=False)
    fdiff = pd.DataFrame(drows)
    fdiff.to_csv(os.path.join(OUT, "bootstrap_ci_flip_contrast.csv"), index=False)
    say("flip CIs: %d -> bootstrap_ci_flip.csv; paired contrasts: %d -> "
        "bootstrap_ci_flip_contrast.csv" % (len(flips), len(fdiff)))

    # ---- 5) 与 README 已发布数字的核对 ----------------------------------
    checks = [
        ("HF M1 5% 2s (README 62.5)", cells[(cells.metric == "HF")
         & (cells.method == "mean_global") & (cells.loss_target == 0.05)
         & (cells.block_s == 2)], "median_abs_relerr_pct", 62.5),
        ("HF M1 5% 10s (README 5.2)", cells[(cells.metric == "HF")
         & (cells.method == "mean_global") & (cells.loss_target == 0.05)
         & (cells.block_s == 10)], "median_abs_relerr_pct", 5.2),
        ("LF M1 5% 2s (README 151.0)", cells[(cells.metric == "LF")
         & (cells.method == "mean_global") & (cells.loss_target == 0.05)
         & (cells.block_s == 2)], "median_abs_relerr_pct", 151.0),
        ("window LF (README 43.5)", window[window.metric == "LF"],
         "median_abs_rel_pct", 43.5),
        ("flip M1 LF/HF 5% (README 29.6)", flips[(flips.method == "mean_global")
         & (flips.loss_target == 0.05) & (flips.metric == "LF_HF")],
         "flip_rate_pct", 29.6),
        ("flip M1 HF 5% (README 14.0)", flips[(flips.method == "mean_global")
         & (flips.loss_target == 0.05) & (flips.metric == "HF")],
         "flip_rate_pct", 14.0),
    ]
    say("")
    say("== README 核对（点估计应与已发布数字一致，容差 = 报告舍入）==")
    ok_all = True
    for label, sub, col, expected in checks:
        if sub.empty:
            say("%-28s MISSING ROW" % label)
            ok_all = False
            continue
        got = float(sub[col].iloc[0])
        ok = abs(got - expected) < 0.15
        ok_all = ok_all and ok
        say("%-28s got %.2f  expect %.2f  %s"
            % (label, got, expected, "OK" if ok else "MISMATCH"))
    say("all checks passed: %s" % ok_all)

    say("")
    say("total %.0fs" % (time.time() - t0))
    with open(os.path.join(OUT, "bootstrap_ci.log"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
