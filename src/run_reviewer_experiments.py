import json
import re
import time
import urllib.request
from pathlib import Path
import pandas as pd

from prompts import PROMPT_TIERS

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
TASKS_FILE = Path("data/raw/dataset.json")
RESULTS_DIR = Path("data/results")


def call_ollama(
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    num_predict: int,
    think: bool | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
) -> dict:
    """Calls Ollama /api/chat and logs exact done_reason and token breakdowns."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    final_user = f"{user_prompt} /no_think" if (think is False and "qwen3" in model) else user_prompt
    messages.append({"role": "user", "content": final_user})

    options: dict = {
        "temperature": temperature,
        "num_predict": num_predict,
        "num_ctx": 16384 if num_predict > 4096 else 4096,
    }
    if top_p is not None:
        options["top_p"] = top_p
    if top_k is not None:
        options["top_k"] = top_k

    payload: dict = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": options,
    }
    if think is not None and "qwen3" in model:
        payload["think"] = think

    req = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "raw_content": data.get("message", {}).get("content", ""),
            "thinking_trace": data.get("message", {}).get("thinking", ""),
            "latency_ms": round(latency_ms, 2),
            "completion_tokens": data.get("eval_count", 0),
            "done_reason": data.get("done_reason", "unknown"),
        }
    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "raw_content": "",
            "thinking_trace": "",
            "latency_ms": round(latency_ms, 2),
            "completion_tokens": num_predict,
            "done_reason": f"timeout_or_error:{type(exc).__name__}",
        }


def parse_and_grade(raw_text: str, tier: str, expected: str, tolerance: float) -> tuple[bool, str, bool]:
    """Strips <think>, parses JSON on T1-T3 (regex fallback on T0/failures), and grades."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    cleaned_fences = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()

    json_valid = False
    extracted = ""

    if tier != "T0_zero_shot":
        try:
            obj = json.loads(cleaned_fences)
            if isinstance(obj, dict) and str(obj.get("final_answer", "")).strip() != "":
                json_valid = True
                extracted = str(obj["final_answer"]).strip()
        except Exception:
            pass

    if extracted == "":
        matches = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
        extracted = matches[-1] if matches else ""

    is_correct = False
    if extracted != "":
        if tolerance > 0.0:
            try:
                is_correct = abs(float(extracted) - float(expected)) <= tolerance
            except ValueError:
                is_correct = False
        else:
            is_correct = extracted.strip() == str(expected).strip()

    return json_valid, extracted, is_correct


def load_tasks() -> list[dict]:
    with open(TASKS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def get_stratified_60(tasks: list[dict]) -> list[dict]:
    by_dom: dict[str, list[dict]] = {}
    for t in tasks:
        if len(by_dom.setdefault(t["domain"], [])) < 15:
            by_dom[t["domain"]].append(t)
    out = []
    for d in sorted(by_dom):
        out.extend(by_dom[d])
    return out


# -------------------------------------------------------------------------
# EXPERIMENT 1: Qwen3 Vendor-Recommended Config + 16k Ceiling on Digital Logic
# -------------------------------------------------------------------------
def run_exp1_digital_logic_16k(tasks: list[dict]):
    out_csv = RESULTS_DIR / "exp1_qwen3_logic_16k_vendor.csv"
    logic_tasks = [t for t in tasks if t["domain"] == "digital_logic"]
    tier = "T1_schema_only"
    prompt_builder = PROMPT_TIERS[tier]
    runs = 3

    completed = set()
    if out_csv.exists():
        df_ex = pd.read_csv(out_csv)
        completed = {(r["task_id"], int(r["run_idx"])) for _, r in df_ex.iterrows()}

    total = len(logic_tasks) * runs
    done = len(completed)
    print(f"\n[EXP 1] Qwen3 Digital Logic 16k + Vendor Sampling ({done}/{total})...", flush=True)

    for task in logic_tasks:
        tid = task["id"]
        expected = str(task["expected_answer"])
        tol = float(task.get("tolerance", 0.0))
        sys_p, usr_p = prompt_builder(task["task"])

        for run_idx in range(1, runs + 1):
            if (tid, run_idx) in completed:
                continue

            res = call_ollama(
                model="qwen3:8b",
                system_prompt=sys_p,
                user_prompt=usr_p,
                temperature=0.6,
                num_predict=16384,
                think=True,
                top_p=0.95,
                top_k=20,
            )
            j_valid, ext, corr = parse_and_grade(res["raw_content"], tier, expected, tol)

            pd.DataFrame([{
                "model": "qwen3:8b_vendor16k",
                "tier": tier,
                "domain": "digital_logic",
                "task_id": tid,
                "run_idx": run_idx,
                "json_valid": j_valid,
                "extracted_answer": ext,
                "expected_answer": expected,
                "is_correct": corr,
                "done_reason": res["done_reason"],
                "latency_ms": res["latency_ms"],
                "completion_tokens": res["completion_tokens"],
            }]).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False, encoding="utf-8")

            done += 1
            print(
                f"[EXP1 {done}/{total}] {tid} r{run_idx} | json={j_valid} | corr={corr} | "
                f"reason={res['done_reason']} | tok={res['completion_tokens']}",
                flush=True,
            )


# -------------------------------------------------------------------------
# EXPERIMENT 2: Complete Qwen3 Thinking-OFF Ablation on T0 and T2
# -------------------------------------------------------------------------
def run_exp2_nothink_t0_t2(tasks: list[dict]):
    out_csv = RESULTS_DIR / "qwen3_8b_nothink_ablation.csv"  # Appends directly to existing ablation CSV!
    tiers = ["T0_zero_shot", "T2_zero_shot_cot"]
    runs = 3

    completed = set()
    if out_csv.exists():
        df_ex = pd.read_csv(out_csv)
        completed = {(r["tier"], r["task_id"], int(r["run_idx"])) for _, r in df_ex.iterrows()}

    total = len(tasks) * len(tiers) * runs
    done = sum(1 for k in completed if k[0] in tiers)
    print(f"\n[EXP 2] Qwen3 Thinking-OFF T0 & T2 ({done}/{total})...", flush=True)

    for tier in tiers:
        prompt_builder = PROMPT_TIERS[tier]
        for task in tasks:
            tid = task["id"]
            dom = task["domain"]
            expected = str(task["expected_answer"])
            tol = float(task.get("tolerance", 0.0))
            sys_p, usr_p = prompt_builder(task["task"])

            for run_idx in range(1, runs + 1):
                if (tier, tid, run_idx) in completed:
                    continue

                res = call_ollama(
                    model="qwen3:8b",
                    system_prompt=sys_p,
                    user_prompt=usr_p,
                    temperature=0.2,
                    num_predict=4096,
                    think=False,
                )
                j_valid, ext, corr = parse_and_grade(res["raw_content"], tier, expected, tol)

                pd.DataFrame([{
                    "model": "qwen3:8b_nothink",
                    "tier": tier,
                    "domain": dom,
                    "task_id": tid,
                    "run_idx": run_idx,
                    "json_valid": j_valid,
                    "extracted_answer": ext,
                    "expected_answer": expected,
                    "is_correct": corr,
                    "latency_ms": res["latency_ms"],
                    "completion_tokens": res["completion_tokens"],
                    "leaked_thinking": len(res["thinking_trace"]) > 0 or "<think>" in res["raw_content"],
                }]).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False, encoding="utf-8")

                done += 1
                if done % 10 == 0 or done == total:
                    print(
                        f"[EXP2 {done}/{total}] {tier} | {tid} r{run_idx} | "
                        f"json={j_valid} | corr={corr} | tok={res['completion_tokens']}",
                        flush=True,
                    )


# -------------------------------------------------------------------------
# EXPERIMENT 3: Extra 2 Runs (K=4, 5) at T=0.2 on Matched 60 Tasks for Table 4
# -------------------------------------------------------------------------
def run_exp3_matched_t02_k5(tasks: list[dict]):
    out_csv = RESULTS_DIR / "exp3_t02_matched60_k4_k5.csv"
    sub60 = get_stratified_60(tasks)
    configs = [
        {"model": "llama3.1:8b", "tier": "T3_few_shot_cot", "think": None},
        {"model": "qwen3:8b", "tier": "T1_schema_only", "think": True},
    ]
    extra_runs = [4, 5]

    completed = set()
    if out_csv.exists():
        df_ex = pd.read_csv(out_csv)
        completed = {(r["model"], r["tier"], r["task_id"], int(r["run_idx"])) for _, r in df_ex.iterrows()}

    total = len(configs) * len(sub60) * len(extra_runs)
    done = len(completed)
    print(f"\n[EXP 3] Matched 60-Task T=0.2 Runs K=4..5 ({done}/{total})...", flush=True)

    for cfg in configs:
        model = cfg["model"]
        tier = cfg["tier"]
        think = cfg["think"]
        prompt_builder = PROMPT_TIERS[tier]

        for task in sub60:
            tid = task["id"]
            dom = task["domain"]
            expected = str(task["expected_answer"])
            tol = float(task.get("tolerance", 0.0))
            sys_p, usr_p = prompt_builder(task["task"])

            for run_idx in extra_runs:
                if (model, tier, tid, run_idx) in completed:
                    continue

                res = call_ollama(
                    model=model,
                    system_prompt=sys_p,
                    user_prompt=usr_p,
                    temperature=0.2,
                    num_predict=4096,
                    think=think,
                )
                j_valid, ext, corr = parse_and_grade(res["raw_content"], tier, expected, tol)

                pd.DataFrame([{
                    "model": model,
                    "tier": tier,
                    "temperature": 0.2,
                    "domain": dom,
                    "task_id": tid,
                    "run_idx": run_idx,
                    "json_valid": j_valid,
                    "extracted_answer": ext,
                    "expected_answer": expected,
                    "is_correct": corr,
                    "done_reason": res["done_reason"],
                    "latency_ms": res["latency_ms"],
                    "completion_tokens": res["completion_tokens"],
                }]).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False, encoding="utf-8")

                done += 1
                print(
                    f"[EXP3 {done}/{total}] {model} | {tid} r{run_idx} | "
                    f"json={j_valid} | corr={corr} | tok={res['completion_tokens']}",
                    flush=True,
                )


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks()
    run_exp1_digital_logic_16k(tasks)
    run_exp2_nothink_t0_t2(tasks)
    run_exp3_matched_t02_k5(tasks)
    print("\nALL REVIEWER FOLLOW-UP EXPERIMENTS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()