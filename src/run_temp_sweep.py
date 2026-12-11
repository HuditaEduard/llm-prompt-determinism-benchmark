import json
import re
import time
import urllib.request
from pathlib import Path
import pandas as pd

from prompts import PROMPT_TIERS

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
TASKS_FILE = Path("data/raw/dataset.json")
OUTPUT_CSV = Path("data/results/temp_sweep_results.csv")

# Exact configurations needed to complete Table 4 (T=0.2 is already completed)
CONFIGS = [
    {"model": "llama3.1:8b", "tier": "T3_few_shot_cot", "think": False},
    {"model": "qwen3:8b", "tier": "T1_schema_only", "think": True},
]
TEMPERATURES = [0.0, 0.7]
TASKS_PER_DOMAIN = 15  # 15 x 4 domains = 60 stratified tasks
RUNS_PER_TASK = 5      # K=5 runs for stronger determinism estimation
MAX_TOKENS = 4096


def load_stratified_tasks(tasks_file: Path, per_domain: int) -> list[dict]:
    """Selects the first `per_domain` tasks from each of the 4 domains (60 total)."""
    with open(tasks_file, "r", encoding="utf-8") as f:
        all_tasks = json.load(f)

    by_domain: dict[str, list[dict]] = {}
    for t in all_tasks:
        dom = t["domain"]
        if len(by_domain.setdefault(dom, [])) < per_domain:
            by_domain[dom].append(t)

    stratified = []
    for dom in sorted(by_domain.keys()):
        stratified.extend(by_domain[dom])
    return stratified


def call_ollama(model: str, system_prompt: str, user_prompt: str, temperature: float, think: bool) -> dict:
    """Calls Ollama /api/chat with explicit temperature and thinking setting."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": MAX_TOKENS,
        },
    }
    if "qwen3" in model:
        payload["think"] = think

    req = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    latency_ms = (time.perf_counter() - t0) * 1000.0

    raw_content = data.get("message", {}).get("content", "")
    completion_tokens = data.get("eval_count", 0)

    return {
        "raw_content": raw_content,
        "latency_ms": round(latency_ms, 2),
        "completion_tokens": completion_tokens,
    }


def parse_and_grade(raw_text: str, expected: str, tolerance: float) -> tuple[bool, str, bool]:
    """Strips <think> tags, validates JSON, and grades against ground truth."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    cleaned_fences = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()

    json_valid = False
    extracted = ""

    try:
        obj = json.loads(cleaned_fences)
        if isinstance(obj, dict) and str(obj.get("final_answer", "")).strip() != "":
            json_valid = True
            extracted = str(obj["final_answer"]).strip()
    except Exception:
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


def main():
    tasks = load_stratified_tasks(TASKS_FILE, TASKS_PER_DOMAIN)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    completed = set()
    if OUTPUT_CSV.exists():
        existing_df = pd.read_csv(OUTPUT_CSV)
        for _, r in existing_df.iterrows():
            completed.add((r["model"], r["tier"], float(r["temperature"]), r["task_id"], int(r["run_idx"])))
        print(f"Resuming: {len(completed)} trials already saved.", flush=True)

    total_trials = len(CONFIGS) * len(TEMPERATURES) * len(tasks) * RUNS_PER_TASK
    done = len(completed)
    print(f"Starting Temperature Sweep ({done}/{total_trials} completed)...", flush=True)

    for cfg in CONFIGS:
        model = cfg["model"]
        tier = cfg["tier"]
        think = cfg["think"]
        prompt_builder = PROMPT_TIERS[tier]

        for temp in TEMPERATURES:
            for task in tasks:
                task_id = task["id"]
                domain = task["domain"]
                expected = str(task["expected_answer"])
                tolerance = float(task.get("tolerance", 0.0))

                system_prompt, user_prompt = prompt_builder(task["task"])

                for run_idx in range(1, RUNS_PER_TASK + 1):
                    if (model, tier, temp, task_id, run_idx) in completed:
                        continue

                    res = call_ollama(model, system_prompt, user_prompt, temp, think)
                    json_valid, extracted, is_correct = parse_and_grade(
                        res["raw_content"], expected, tolerance
                    )

                    row = pd.DataFrame([{
                        "model": model,
                        "tier": tier,
                        "temperature": temp,
                        "domain": domain,
                        "task_id": task_id,
                        "run_idx": run_idx,
                        "json_valid": json_valid,
                        "extracted_answer": extracted,
                        "expected_answer": expected,
                        "is_correct": is_correct,
                        "latency_ms": res["latency_ms"],
                        "completion_tokens": res["completion_tokens"],
                    }])

                    row.to_csv(
                        OUTPUT_CSV,
                        mode="a",
                        header=not OUTPUT_CSV.exists(),
                        index=False,
                        encoding="utf-8",
                    )
                    done += 1
                    print(
                        f"[{done}/{total_trials}] {model} | {tier} | T={temp} | {task_id} (run {run_idx}) | "
                        f"valid={json_valid} | correct={is_correct} | tokens={res['completion_tokens']}",
                        flush=True,
                    )

    # Print formatted summary for Table 4 in main.tex
    df = pd.read_csv(OUTPUT_CSV)
    print("\n=== TEMPERATURE SWEEP SUMMARY (60 STRATIFIED TASKS, K=5 RUNS) ===", flush=True)
    for (model, tier, temp), grp in df.groupby(["model", "tier", "temperature"]):
        det = grp.groupby("task_id")["extracted_answer"].nunique().eq(1).mean() * 100
        print(
            f"{model:12s} ({tier}) | T={temp:.1f} | "
            f"JSON: {grp['json_valid'].mean()*100:5.1f}% | "
            f"Acc: {grp['is_correct'].mean()*100:5.1f}% | "
            f"Det: {det:5.1f}% | "
            f"Tokens: {grp['completion_tokens'].mean():6.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()