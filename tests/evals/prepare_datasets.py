"""Prepare evaluation datasets from docs/golden_dataset_ai_engineering.jsonl.

Creates:
- tests/evals/dataset_20.json (Balanced 20-question eval set: 6 easy, 8 medium, 6 hard)
- tests/evals/dataset_5_smoke.json (5-question quick smoke set: 2 easy, 2 medium, 1 hard)
- tests/evals/dataset_15.json (The remaining 15 questions to complete the 20 set)
- tests/evals/dataset_all_78.json (Complete 78-question benchmark)
"""

import json
from pathlib import Path

SOURCE_FILE = Path("docs/golden_dataset_ai_engineering.jsonl")
OUTPUT_DIR = Path("tests/evals")

# 20 carefully balanced questions across all chapters, difficulty levels, and types
SMOKE_5_IDS = [
    "Q001",  # easy: 100 tokens to words for GPT-4
    "Q004",  # easy: three factors for rapid growth of AI engineering
    "Q009",  # medium: prefill vs decode inference steps
    "Q036",  # medium: TF-IDF IDF computation
    "Q006",  # hard: Gemini Ultra MMLU vs ChatGPT CoT@32
]

REMAINING_15_IDS = [
    # 4 easy
    "Q019",  # easy: pass@k computation
    "Q033",  # easy: three prompt attack types
    "Q041",  # easy: three memory mechanisms
    "Q064",  # easy: DevOps MTTD/MTTR/CFR metrics
    # 6 medium
    "Q003",  # medium: ImageNet labeling costs
    "Q024",  # medium: local vs global factual consistency
    "Q031",  # medium: needle-in-a-haystack prompt positions
    "Q045",  # medium: LoRA weight modification & inference latency
    "Q071",  # medium (multi-hop): term vs embedding retrieval & hybrid RRF
    "Q074",  # medium (unanswerable): GPT-5 context window -> Rule 1 negative constraint test
    # 5 hard
    "Q014",  # hard: OpenAI verifier boost & degradation at 400
    "Q039",  # hard: Reciprocal rank fusion formula & k constant
    "Q058",  # hard: MBU calculation for 7B model
    "Q066",  # hard (multi-hop): decode memory bandwidth bottleneck & speculative decoding
    "Q076",  # hard (unanswerable): Ragas install commands -> Rule 1 negative constraint test
]

ALL_20_IDS = SMOKE_5_IDS + REMAINING_15_IDS


def convert_to_golden_dict(raw: dict) -> dict:
    return {
        "input": raw["question"],
        "expected_output": raw["ground_truth"],
        "context": None,
        "additional_metadata": {
            "id": raw.get("id"),
            "difficulty": raw.get("difficulty"),
            "question_type": raw.get("question_type"),
            "chapter": raw.get("chapter"),
            "section": raw.get("section"),
            "expected_source_pages": raw.get("expected_source_pages", []),
            "must_include": raw.get("must_include", []),
            "answerable": raw.get("answerable", True),
        },
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(SOURCE_FILE, "r", encoding="utf-8") as f:
        all_raw = [json.loads(line) for line in f if line.strip()]

    raw_by_id = {item["id"]: item for item in all_raw}

    # 1. Smoke 5
    smoke_5 = [convert_to_golden_dict(raw_by_id[qid]) for qid in SMOKE_5_IDS]
    with open(OUTPUT_DIR / "dataset_5_smoke.json", "w", encoding="utf-8") as f:
        json.dump(smoke_5, f, indent=2)
    print(f"Created {OUTPUT_DIR / 'dataset_5_smoke.json'} with {len(smoke_5)} goldens")

    # 2. Remaining 15
    rem_15 = [convert_to_golden_dict(raw_by_id[qid]) for qid in REMAINING_15_IDS]
    with open(OUTPUT_DIR / "dataset_15.json", "w", encoding="utf-8") as f:
        json.dump(rem_15, f, indent=2)
    print(f"Created {OUTPUT_DIR / 'dataset_15.json'} with {len(rem_15)} goldens")

    # 3. Full 20
    dataset_20 = [convert_to_golden_dict(raw_by_id[qid]) for qid in ALL_20_IDS]
    with open(OUTPUT_DIR / "dataset_20.json", "w", encoding="utf-8") as f:
        json.dump(dataset_20, f, indent=2)
    print(f"Created {OUTPUT_DIR / 'dataset_20.json'} with {len(dataset_20)} goldens")

    # 4. All 78
    dataset_78 = [convert_to_golden_dict(item) for item in all_raw]
    with open(OUTPUT_DIR / "dataset_all_78.json", "w", encoding="utf-8") as f:
        json.dump(dataset_78, f, indent=2)
    print(f"Created {OUTPUT_DIR / 'dataset_all_78.json'} with {len(dataset_78)} goldens")


if __name__ == "__main__":
    main()
