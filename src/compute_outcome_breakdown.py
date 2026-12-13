import pandas as pd
from collections import Counter
from pathlib import Path


def decompose_outcomes(df: pd.DataFrame, label: str):
    print(f"\n=== OUTCOME DECOMPOSITION & MAJ@K: {label} ===")
    for tier, grp in df.groupby("tier"):
        cc = cw = inc = fail = maj_ok = 0
        n_tasks = grp["task_id"].nunique()
        for _, tdf in grp.groupby("task_id"):
            ans = [str(x).strip() if pd.notna(x) else "" for x in tdf["extracted_answer"]]
            corr = list(tdf["is_correct"])
            non_empty = [a for a in ans if a != ""]

            # Majority vote accuracy (Maj@K)
            if non_empty:
                top_ans = Counter(non_empty).most_common(1)[0][0]
                # Check if any run with top_ans was marked correct
                top_corr = any(c for a, c in zip(ans, corr) if a == top_ans)
                if top_corr:
                    maj_ok += 1

            if len(non_empty) < len(ans):
                fail += 1
            elif len(set(ans)) == 1:
                if all(corr):
                    cc += 1
                else:
                    cw += 1
            else:
                inc += 1

        print(
            f"{tier:18s} | Cons-Correct: {cc/n_tasks*100:5.1f}% | Cons-Wrong: {cw/n_tasks*100:5.1f}% | "
            f"Inconsistent: {inc/n_tasks*100:5.1f}% | Parse/Trunc-Fail: {fail/n_tasks*100:5.1f}% | "
            f"Maj@K Acc: {maj_ok/n_tasks*100:5.1f}%"
        )


def main():
    res = Path("data/results")
    llama = pd.read_csv(res / "llama3.1_8b_full.csv").rename(
        columns={"extracted": "extracted_answer", "correct": "is_correct"}
    )
    qwen = pd.read_csv(res / "qwen3_8b_full.csv").rename(
        columns={"extracted": "extracted_answer", "correct": "is_correct"}
    )
    nothink = pd.read_csv(res / "qwen3_8b_nothink_ablation.csv")

    decompose_outcomes(llama, "LLAMA 3.1 8B (T=0.2, K=3)")
    decompose_outcomes(qwen, "QWEN 3 8B THINKING-ON (T=0.2, K=3)")
    decompose_outcomes(nothink, "QWEN 3 8B THINKING-OFF (T=0.2, K=3)")


if __name__ == "__main__":
    main()