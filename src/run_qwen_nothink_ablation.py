import json
import re
import time
import urllib.request
from pathlib import Path
import pandas as pd

from prompts import PROMPT_TIERS

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen3:8b"
OUTPUT_CSV = Path("data/results/qwen3_8b_nothink_ablation.csv")
TASKS_FILE = Path("data/raw/dataset.json")

TIERS = ["T1_schema_only", "T3_few_shot_cot"]
RUNS_PER_TASK = 3
TEMPERATURE = 0.2
MAX_TOKENS = 4096


def call_ollama_nothink(system_prompt: str, user_prompt: str) -> dict:
    """Calls Ollama /api/chat with top-level think=False and /no_think safeguard."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": f"{user_prompt} /no_think"})

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "think": False,  # Top-level parameter required by Ollama
        "stream": False,
        "options": {
            "temperature": TEMPERATURE,
            "num_predict": MAX_TOKENS,
        },
    }

    req = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    latency_ms = (time.perf_counter() - t0) * 1000.0

    raw_content = data.get("message", {}).get("content", "")
    thinking_trace = data.get("message", {}).get("thinking", "")
    completion_tokens = data.get("eval_count", 0)

    return {
        "raw_content": raw_content,
        "thinking_trace": thinking_trace,
        "latency_ms": round(latency_ms, 2),
        "completion_tokens": completion_tokens,
    }


def parse_and_grade(raw_text: str, expected: str, tolerance: float) -> tuple[bool, str, bool]:
    """Strips any residual <think> tags, validates JSON, and grades using task tolerance."""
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
    with open(TASKS_FILE, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    completed = set()
    if OUTPUT_CSV.exists():
        existing_df = pd.read_csv(OUTPUT_CSV)
        for _, r in existing_df.iterrows():
            completed.add((r["tier"], r["task_id"], int(r["run_idx"])))
        print(f"Resuming: {len(completed)} trials already saved.", flush=True)

    total_trials = len(tasks) * len(TIERS) * RUNS_PER_TASK
    done = len(completed)
    print(f"Starting Qwen3:8b Thinking-OFF Ablation ({done}/{total_trials} completed)...", flush=True)

    for tier in TIERS:
        prompt_builder = PROMPT_TIERS[tier]
        for task in tasks:
            task_id = task["id"]
            domain = task["domain"]
            expected = str(task["expected_answer"])
            tolerance = float(task.get("tolerance", 0.0))

            system_prompt, user_prompt = prompt_builder(task["task"])

            for run_idx in range(1, RUNS_PER_TASK + 1):
                if (tier, task_id, run_idx) in completed:
                    continue

                res = call_ollama_nothink(system_prompt, user_prompt)
                json_valid, extracted, is_correct = parse_and_grade(
                    res["raw_content"], expected, tolerance
                )

                row = pd.DataFrame([{
                    "model": "qwen3:8b_nothink",
                    "tier": tier,
                    "domain": domain,
                    "task_id": task_id,
                    "run_idx": run_idx,
                    "json_valid": json_valid,
                    "extracted_answer": extracted,
                    "expected_answer": expected,
                    "is_correct": is_correct,
                    "latency_ms": res["latency_ms"],
                    "completion_tokens": res["completion_tokens"],
                    "leaked_thinking": len(res["thinking_trace"]) > 0 or "<think>" in res["raw_content"],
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
                    f"[{done}/{total_trials}] {tier} | {task_id} (run {run_idx}) | "
                    f"valid={json_valid} | correct={is_correct} | tokens={res['completion_tokens']}",
                    flush=True,
                )

    df = pd.read_csv(OUTPUT_CSV)
    print("\n=== QWEN3:8B (THINKING OFF) ABLATION SUMMARY ===", flush=True)
    for tier, grp in df.groupby("tier"):
        det = grp.groupby("task_id")["extracted_answer"].nunique().eq(1).mean() * 100
        print(
            f"{tier:18s} | JSON: {grp['json_valid'].mean()*100:5.1f}% | "
            f"Acc: {grp['is_correct'].mean()*100:5.1f}% | "
            f"Det: {det:5.1f}% | "
            f"Latency: {grp['latency_ms'].mean():7.1f} ms | "
            f"Tokens: {grp['completion_tokens'].mean():6.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()