import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
N_BOOT = 2000


def boot_ci(vals: np.ndarray) -> str:
    n = len(vals)
    m = float(np.mean(vals)) * 100.0
    idx = RNG.integers(0, n, size=(N_BOOT, n))
    bm = vals[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return f"{m:5.1f}% [{lo:4.1f}, {hi:4.1f}]"


def is_det(s: pd.Series) -> float:
    vals = [str(x).strip() for x in s if pd.notna(x) and str(x).strip() != ""]
    return 1.0 if (len(vals) == len(s) and len(set(vals)) == 1) else 0.0


def main():
    res = Path("data/results")

    # 1. EXP 1: Qwen3 Digital Logic 16k + Vendor Sampling (T=0.6, top_p=0.95, top_k=20)
    e1 = pd.read_csv(res / "exp1_qwen3_logic_16k_vendor.csv")
    acc1 = boot_ci(e1.groupby("task_id")["is_correct"].mean().values)
    strict1 = boot_ci((e1["json_valid"] & e1["is_correct"]).groupby(e1["task_id"]).mean().values)
    det1 = boot_ci(e1.groupby("task_id")["extracted_answer"].apply(is_det).values)
    print("=== EXP 1: QWEN3 DIGITAL LOGIC (16K + T=0.6, top_p=0.95, top_k=20) ===")
    print(
        f"JSON: {e1['json_valid'].mean()*100:5.1f}% | Acc: {acc1} | Strict: {strict1} | "
        f"Det: {det1} | Latency: {e1['latency_ms'].mean():7.1f} ms | Tokens: {e1['completion_tokens'].mean():6.1f}"
    )
    print("done_reason counts:", e1["done_reason"].value_counts().to_dict())

    # 2. EXP 2: Complete Qwen3 Thinking-OFF Ablation (T0-T3)
    nt = pd.read_csv(res / "qwen3_8b_nothink_ablation.csv")
    print("\n=== EXP 2: COMPLETE QWEN3 THINKING-OFF ABLATION (T0-T3, 240 TASKS) ===")
    for tier in ["T0_zero_shot", "T1_schema_only", "T2_zero_shot_cot", "T3_few_shot_cot"]:
        g = nt[nt["tier"] == tier]
        acc = boot_ci(g.groupby("task_id")["is_correct"].mean().values)
        det = boot_ci(g.groupby("task_id")["extracted_answer"].apply(is_det).values)
        j_str = "  N/A " if tier == "T0_zero_shot" else f"{g['json_valid'].mean()*100:5.1f}%"
        print(
            f"{tier:18s} | JSON: {j_str} | Acc: {acc} | Det: {det} | "
            f"Latency: {g['latency_ms'].mean():7.1f} ms | Tokens: {g['completion_tokens'].mean():6.1f}"
        )

    # 3. EXP 3: Fully Matched (N=60, K=5) Temperature Sweep across T in {0.0, 0.2, 0.7}
    sw = pd.read_csv(res / "temp_sweep_results.csv")
    e3 = pd.read_csv(res / "exp3_t02_matched60_k4_k5.csv")
    llama_base = pd.read_csv(res / "llama3.1_8b_full.csv")
    qwen_base = pd.read_csv(res / "qwen3_8b_full.csv")

    for df in (llama_base, qwen_base):
        if "extracted" in df.columns and "extracted_answer" not in df.columns:
            df.rename(columns={"extracted": "extracted_answer"}, inplace=True)
        if "correct" in df.columns and "is_correct" not in df.columns:
            df.rename(columns={"correct": "is_correct"}, inplace=True)
        if "valid_json" in df.columns and "json_valid" not in df.columns:
            df.rename(columns={"valid_json": "json_valid"}, inplace=True)

    sub60_ids = set(sw["task_id"].unique())
    l_1_3 = llama_base[(llama_base["tier"] == "T3_few_shot_cot") & (llama_base["task_id"].isin(sub60_ids))].copy()
    l_1_3["temperature"] = 0.2
    q_1_3 = qwen_base[(qwen_base["tier"] == "T1_schema_only") & (qwen_base["task_id"].isin(sub60_ids))].copy()
    q_1_3["temperature"] = 0.2

    full_sweep = pd.concat([sw, l_1_3, q_1_3, e3], ignore_index=True)
    print("\n=== EXP 3: FULLY MATCHED (N=60, K=5) TEMPERATURE SWEEP ===")
    for (model, tier, temp), g in full_sweep.groupby(["model", "tier", "temperature"]):
        acc = boot_ci(g.groupby("task_id")["is_correct"].mean().values)
        det = boot_ci(g.groupby("task_id")["extracted_answer"].apply(is_det).values)
        print(
            f"{model:12s} ({tier}) | T={temp:.1f} | K={g.groupby('task_id').size().iloc[0]} | "
            f"JSON: {g['json_valid'].mean()*100:5.1f}% | Acc: {acc} | Det: {det} | "
            f"Tokens: {g['completion_tokens'].mean():6.1f}"
        )


if __name__ == "__main__":
    main()