#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import tarfile
from pathlib import Path
from typing import Any, Iterable

import requests
from huggingface_hub import hf_hub_download

ROOT_DEFAULT = Path("data")

GSM8K_URLS = {
    "train": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
    "test": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
}
COMMONSENSEQA_URLS = {
    "train": "https://s3.amazonaws.com/commensenseqa/train_rand_split.jsonl",
    "validation": "https://s3.amazonaws.com/commensenseqa/dev_rand_split.jsonl",
    "test": "https://s3.amazonaws.com/commensenseqa/test_rand_split_no_answers.jsonl",
}
SVAMP_URL = "https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json"
MBPP_URL = "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl"
HUMANEVAL_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
FLORES_SELECTED_TARGETS = [
    "deu_Latn",
    "fra_Latn",
    "spa_Latn",
    "zho_Hans",
    "jpn_Jpan",
    "kor_Hang",
    "ara_Arab",
    "rus_Cyrl",
    "hin_Deva",
    "yor_Latn",
]
BFCL_FILES = [
    "BFCL_v3_simple.json",
    "BFCL_v3_multiple.json",
    "BFCL_v3_parallel.json",
    "BFCL_v3_parallel_multiple.json",
    "BFCL_v3_irrelevance.json",
]


def download_url(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with requests.get(url, stream=True, timeout=120, headers={"User-Agent": "maia-downloader/0.1"}) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)
    return dest


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def parse_gsm_answer(answer: str) -> str:
    if "####" in answer:
        return answer.split("####", 1)[1].strip()
    return answer.strip()


def download_gsm8k(root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for split, url in GSM8K_URLS.items():
        raw = download_url(url, root / "raw" / "gsm8k" / f"{split}.jsonl")
        out = root / "processed" / "gsm8k" / f"{split}.jsonl"
        rows = []
        for idx, row in enumerate(read_jsonl(raw)):
            rows.append(
                {
                    "id": f"gsm8k_{split}_{idx}",
                    "benchmark": "gsm8k",
                    "split": split,
                    "task_type": "math_reasoning",
                    "input": row["question"],
                    "target": parse_gsm_answer(row["answer"]),
                    "metadata": {"raw_answer": row["answer"], "source": url},
                }
            )
        counts[f"gsm8k/{split}"] = write_jsonl(out, rows)
    return counts


def download_svamp(root: Path) -> dict[str, int]:
    raw = download_url(SVAMP_URL, root / "raw" / "svamp" / "SVAMP.json")
    data = json.loads(raw.read_text(encoding="utf-8"))
    rows = []
    for row in data:
        body = str(row.get("Body", "")).strip()
        question = str(row.get("Question", "")).strip()
        text = (body + " " + question).strip()
        rows.append(
            {
                "id": str(row.get("ID", f"svamp_{len(rows)}")),
                "benchmark": "svamp",
                "split": "test",
                "task_type": "math_reasoning",
                "input": text,
                "target": row.get("Answer"),
                "metadata": {
                    "equation": row.get("Equation"),
                    "type": row.get("Type"),
                    "source": SVAMP_URL,
                },
            }
        )
    return {"svamp/test": write_jsonl(root / "processed" / "svamp" / "test.jsonl", rows)}


def download_commonsenseqa(root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for split, url in COMMONSENSEQA_URLS.items():
        raw = download_url(url, root / "raw" / "commonsenseqa" / f"{split}.jsonl")
        rows = []
        for idx, row in enumerate(read_jsonl(raw)):
            question = row.get("question", {})
            choices = question.get("choices", [])
            rows.append(
                {
                    "id": str(row.get("id", f"csqa_{split}_{idx}")),
                    "benchmark": "commonsenseqa",
                    "split": split,
                    "task_type": "commonsense",
                    "input": question.get("stem", ""),
                    "choices": [{"label": c.get("label", ""), "text": c.get("text", "")} for c in choices],
                    "target": row.get("answerKey"),
                    "metadata": {"source": url},
                }
            )
        counts[f"commonsenseqa/{split}"] = write_jsonl(root / "processed" / "commonsenseqa" / f"{split}.jsonl", rows)
    return counts


def copy_hf_file(repo: str, filename: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    cached = Path(hf_hub_download(repo_id=repo, repo_type="dataset", filename=filename))
    shutil.copy2(cached, dest)
    return dest


def download_strategyqa(root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    repo = "voidful/StrategyQA"
    for split, filename in {"train": "strategyqa_train.json", "test": "strategyqa_test.json"}.items():
        raw = copy_hf_file(repo, filename, root / "raw" / "strategyqa" / filename)
        data = json.loads(raw.read_text(encoding="utf-8"))
        rows = []
        for idx, row in enumerate(data):
            answer = row.get("answer")
            target = None if answer is None else ("yes" if bool(answer) else "no")
            rows.append(
                {
                    "id": str(row.get("qid", f"strategyqa_{split}_{idx}")),
                    "benchmark": "strategyqa",
                    "split": split,
                    "task_type": "commonsense",
                    "input": row.get("question", ""),
                    "target": target,
                    "metadata": {
                        "term": row.get("term"),
                        "description": row.get("description"),
                        "facts": row.get("facts"),
                        "decomposition": row.get("decomposition"),
                        "source": f"hf://{repo}/{filename}",
                    },
                }
            )
        counts[f"strategyqa/{split}"] = write_jsonl(root / "processed" / "strategyqa" / f"{split}.jsonl", rows)
    return counts


def download_humaneval(root: Path) -> dict[str, int]:
    raw_gz = download_url(HUMANEVAL_URL, root / "raw" / "humaneval" / "HumanEval.jsonl.gz")
    raw = root / "raw" / "humaneval" / "HumanEval.jsonl"
    if not raw.exists():
        with gzip.open(raw_gz, "rt", encoding="utf-8") as src, raw.open("w", encoding="utf-8") as dst:
            shutil.copyfileobj(src, dst)
    rows = []
    for idx, row in enumerate(read_jsonl(raw)):
        rows.append(
            {
                "id": str(row.get("task_id", f"humaneval_{idx}")),
                "benchmark": "humaneval",
                "split": "test",
                "task_type": "code_generation",
                "input": row.get("prompt", ""),
                "target": row.get("canonical_solution", ""),
                "metadata": {
                    "test": row.get("test", ""),
                    "entry_point": row.get("entry_point", ""),
                    "source": HUMANEVAL_URL,
                },
            }
        )
    return {"humaneval/test": write_jsonl(root / "processed" / "humaneval" / "test.jsonl", rows)}


def download_mbpp(root: Path) -> dict[str, int]:
    raw = download_url(MBPP_URL, root / "raw" / "mbpp" / "mbpp.jsonl")
    rows = []
    for idx, row in enumerate(read_jsonl(raw)):
        rows.append(
            {
                "id": str(row.get("task_id", f"mbpp_{idx}")),
                "benchmark": "mbpp",
                "split": "all",
                "task_type": "code_generation",
                "input": row.get("text", ""),
                "target": row.get("code", ""),
                "metadata": {
                    "test_list": row.get("test_list", []),
                    "test_setup_code": row.get("test_setup_code", ""),
                    "challenge_test_list": row.get("challenge_test_list", []),
                    "source": MBPP_URL,
                },
            }
        )
    return {"mbpp/all": write_jsonl(root / "processed" / "mbpp" / "all.jsonl", rows)}


def extract_flores(root: Path) -> Path:
    archive = download_url(FLORES_URL, root / "raw" / "flores200" / "flores200_dataset.tar.gz")
    extract_dir = root / "raw" / "flores200"
    marker = extract_dir / ".extracted"
    if not marker.exists():
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(extract_dir)
        marker.write_text("ok\n", encoding="utf-8")
    dataset_dir = extract_dir / "flores200_dataset"
    if not dataset_dir.exists():
        raise FileNotFoundError(f"FLORES extraction failed: {dataset_dir}")
    return dataset_dir


def download_flores(root: Path, all_languages: bool = False) -> dict[str, int]:
    dataset_dir = extract_flores(root)
    split = "devtest"
    source_lang = "eng_Latn"
    source_file = dataset_dir / split / f"{source_lang}.{split}"
    source_lines = source_file.read_text(encoding="utf-8").splitlines()
    target_files = sorted((dataset_dir / split).glob(f"*.{split}"))
    targets = [p.stem for p in target_files if p.stem != source_lang]
    if not all_languages:
        targets = [lang for lang in FLORES_SELECTED_TARGETS if (dataset_dir / split / f"{lang}.{split}").exists()]
    rows = []
    for target_lang in targets:
        target_lines = (dataset_dir / split / f"{target_lang}.{split}").read_text(encoding="utf-8").splitlines()
        for idx, (src, tgt) in enumerate(zip(source_lines, target_lines)):
            rows.append(
                {
                    "id": f"flores200_{split}_{source_lang}_to_{target_lang}_{idx}",
                    "benchmark": "flores200",
                    "split": split,
                    "task_type": "machine_translation",
                    "input": f"Translate from {source_lang} to {target_lang}: {src}",
                    "target": tgt,
                    "metadata": {
                        "source_lang": source_lang,
                        "target_lang": target_lang,
                        "source_text": src,
                        "source": FLORES_URL,
                    },
                }
            )
    suffix = "all" if all_languages else "selected"
    return {f"flores200/{split}_eng_to_{suffix}": write_jsonl(root / "processed" / "flores200" / f"{split}_eng_to_{suffix}.jsonl", rows)}


def read_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return obj
        return [obj]
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def flatten_bfcl_messages(question: Any) -> str:
    messages: list[str] = []
    if isinstance(question, list):
        for item in question:
            if isinstance(item, list):
                for msg in item:
                    if isinstance(msg, dict):
                        messages.append(f"{msg.get('role', 'user')}: {msg.get('content', '')}")
            elif isinstance(item, dict):
                messages.append(f"{item.get('role', 'user')}: {item.get('content', '')}")
    elif isinstance(question, str):
        messages.append(question)
    return "\n".join(messages)


def download_bfcl(root: Path) -> dict[str, int]:
    repo = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
    counts: dict[str, int] = {}
    combined = []
    for filename in BFCL_FILES:
        raw = copy_hf_file(repo, filename, root / "raw" / "bfcl" / filename)
        answer_filename = f"possible_answer/{filename}"
        answer_map: dict[str, Any] = {}
        try:
            answer_raw = copy_hf_file(repo, answer_filename, root / "raw" / "bfcl" / answer_filename)
            for ans in read_json_or_jsonl(answer_raw):
                answer_map[str(ans.get("id"))] = ans.get("ground_truth")
        except Exception:
            answer_map = {}
        rows = []
        category = Path(filename).stem.replace("BFCL_v3_", "")
        for row in read_json_or_jsonl(raw):
            row_id = str(row.get("id", f"bfcl_{category}_{len(rows)}"))
            functions = row.get("function", [])
            user_messages = flatten_bfcl_messages(row.get("question"))
            input_text = (
                "User request:\n"
                f"{user_messages}\n\n"
                "Available functions:\n"
                f"{json.dumps(functions, ensure_ascii=False)}\n\n"
                "Return the correct function call(s) and arguments."
            )
            item = {
                "id": row_id,
                "benchmark": "bfcl",
                "split": category,
                "task_type": "tool_calling",
                "input": input_text,
                "target": answer_map.get(row_id),
                "metadata": {
                    "category": category,
                    "functions": functions,
                    "raw_question": row.get("question"),
                    "source": f"hf://{repo}/{filename}",
                },
            }
            rows.append(item)
            combined.append(item)
        counts[f"bfcl/{category}"] = write_jsonl(root / "processed" / "bfcl" / f"{category}.jsonl", rows)
    counts["bfcl/combined"] = write_jsonl(root / "processed" / "bfcl" / "combined.jsonl", combined)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and normalize MAIA benchmarks.")
    parser.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    parser.add_argument("--flores-all-languages", action="store_true", help="Process all FLORES target languages instead of selected targets.")
    parser.add_argument("--skip-flores", action="store_true")
    parser.add_argument("--skip-bfcl", action="store_true")
    args = parser.parse_args()

    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for fn in [
        download_gsm8k,
        download_svamp,
        download_commonsenseqa,
        download_strategyqa,
        download_humaneval,
        download_mbpp,
    ]:
        print(f"Running {fn.__name__}...")
        counts.update(fn(root))
    if not args.skip_flores:
        print("Running download_flores...")
        counts.update(download_flores(root, all_languages=args.flores_all_languages))
    if not args.skip_bfcl:
        print("Running download_bfcl...")
        counts.update(download_bfcl(root))

    manifest = {
        "root": str(root),
        "counts": counts,
        "notes": {
            "format": "All processed files are JSONL with id, benchmark, split, task_type, input, target, choices, metadata.",
            "flores": "Raw FLORES-200 tar contains all languages; processed file is selected unless --flores-all-languages is used.",
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
