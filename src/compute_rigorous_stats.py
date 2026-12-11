import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
N_BOOT = 2000


def bootstrap_ci(values: np.ndarray) -> tuple[float, float, float]:
    """Returns (mean, ci_low, ci_high) in percentages via task-level bootstrap."""
    n = len(values)
    mean_val = float(np.mean(values)) * 100.0
    idx = RNG.integers(0, n, size=(N_BOOT, n))
    boot_means = values[idx].mean(axis=1) * 100.0
    low, high = np.percentile(boot_means, [2.5, 97.5])
    return round(mean_val, 1), round(float(low), 1), round(float(high), 1)


def summarize_df(df: pd.DataFrame, group_cols: list[str], label: str):
    print(f"\n==================== {label} ====================")
    for keys, grp in df.groupby(group_cols):
        # Task-level means (each task is 1 independent cluster)
        task_acc = grp.groupby("task_id")["is_correct"].mean().values
        if "json_valid" in grp.columns:
            strict_ok = (grp["json_valid"] & grp["is_correct"]).astype(float)
            grp = grp.copy()
            grp["strict_correct"] = strict_ok
            task_strict = grp.groupby("task_id")["strict_correct"].mean().values
            strict_m, strict_l, strict_h = bootstrap_ci(task_strict)
            json_rate = grp["json_valid"].mean() * 100.0
        else:
            strict_m = strict_l = strict_h = json_rate = float("nan")

        # Determinism: all K runs have identical non-empty extracted_answer
        def is_det(s):
            vals = [str(x).strip() for x in s if pd.notna(x) and str(x).strip() != ""]
            return 1.0 if (len(vals) == len(s) and len(set(vals)) == 1) else 0.0

        task_det = grp.groupby("task_id")["extracted_answer"].apply(is_det).values

        acc_m, acc_l, acc_h = bootstrap_ci(task_acc)
        det_m, det_l, det_h = bootstrap_ci(task_det)

        print(
            f"{str(keys):42s} | N={grp['task_id'].nunique():3d} | "
            f"JSON={json_rate:5.1f}% | "
            f"Acc={acc_m:5.1f}% [{acc_l:4.1f}, {acc_h:4.1f}] | "
            f"Strict={strict_m:5.1f}% [{strict_l:4.1f}, {strict_h:4.1f}] | "
            f"Det={det_m:5.1f}% [{det_l:4.1f}, {det_h:4.1f}]"
        )


def main():
    res_dir = Path("data/results")
    llama = pd.read_csv(res_dir / "llama3.1_8b_full.csv")
    qwen = pd.read_csv(res_dir / "qwen3_8b_full.csv")
    nothink = pd.read_csv(res_dir / "qwen3_8b_nothink_ablation.csv")
    sweep = pd.read_csv(res_dir / "temp_sweep_results.csv")

    # Normalize column names if needed
    for df in (llama, qwen):
        if "extracted" in df.columns and "extracted_answer" not in df.columns:
            df.rename(columns={"extracted": "extracted_answer"}, inplace=True)
        if "correct" in df.columns and "is_correct" not in df.columns:
            df.rename(columns={"correct": "is_correct"}, inplace=True)

    summarize_df(llama, ["tier"], "LLAMA 3.1 8B (T=0.2, 240 TASKS, K=3)")
    summarize_df(qwen, ["tier"], "QWEN 3 8B THINKING-ON (T=0.2, 240 TASKS, K=3)")
    summarize_df(nothink, ["tier"], "QWEN 3 8B THINKING-OFF (T=0.2, 240 TASKS, K=3)")
    summarize_df(sweep, ["model", "tier", "temperature"], "TEMP SWEEP (60 TASKS, K=5)")

    # Matched 60-task subset at T=0.2 for apples-to-apples Table 4 comparison
    subset_ids = set(sweep["task_id"].unique())
    llama_sub = llama[(llama["tier"] == "T3_few_shot_cot") & (llama["task_id"].isin(subset_ids))]
    qwen_sub = qwen[(qwen["tier"] == "T1_schema_only") & (qwen["task_id"].isin(subset_ids))]
    summarize_df(llama_sub, ["tier"], "LLAMA 3.1 8B T3 AT T=0.2 (MATCHED 60 TASKS, K=3)")
    summarize_df(qwen_sub, ["tier"], "QWEN 3 8B T1 AT T=0.2 (MATCHED 60 TASKS, K=3)")


if __name__ == "__main__":
    main()