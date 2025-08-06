import json

# Step 1: Load instance_ids from your JSONL file
jsonl_path = "evaluation/evaluation_outputs/outputs/princeton-nlp__SWE-bench_Lite-test/CodeActAgent/gpt-4.1-2025-04-14_maxiter_100_N_v0.49.1-no-hint-run_1/output.jsonl"

with open(jsonl_path, "r") as f:
    completed_ids = {json.loads(line)["instance_id"] for line in f}

# Step 2: Load all instance_ids from swebench_lite
from datasets import load_dataset
dataset = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
all_ids = {example["instance_id"] for example in dataset}

# Step 3: Get the remaining instance_ids
remaining_ids = sorted(all_ids - completed_ids)

# `remaining_ids` is the list you're looking for
# print(f"Found {len(remaining_ids)} remaining instance_ids.")
print(remaining_ids)
