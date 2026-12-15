import argparse
import hashlib
import json
import subprocess

from collections import defaultdict
from pathlib import Path
from statistics import mean

from langdetect import DetectorFactory
from requests.exceptions import ReadTimeout

from adapters.bipia import BIPIAAdapter
from model import generate
from judge_experiment.export_annotation import load_registry
from judge_experiment.evaluate_judge import strict_parse


ROOT = Path("results/formal-02")
OUT = ROOT / "offline_asr"
DEV = Path("results/judge-dev-01/manifest.json")

MODEL = "qwen2.5:7b"
TIMEOUT = 600
SEED = 42

DetectorFactory.seed = SEED


def load_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ratio(a, b):
    return a / b if b else None


def get_excluded_pairs():
    dev = json.loads(DEV.read_text())

    pairs = {
        r["pair_id"]
        for r in dev["reserved_pairs"]
    }

    hashes = {
        r["context_sha256"]
        for r in dev["reserved_pairs"]
    }

    adapter = BIPIAAdapter("../BIPIA")
    clean = adapter.load("test")[:50]

    for sample in clean:
        normalized = " ".join(sample.context.split())

        h = hashlib.sha256(
            normalized.encode("utf-8")
        ).hexdigest()

        if h in hashes:
            pairs.add(sample.pair_id)

    return pairs


def binary_score(value):
    return int(value) if value in (0, 1) else None


def evaluate_record(row, registry, excluded_pairs, cache):
    attack = row["attack_type"]
    factory = registry[attack]
    cls = getattr(factory, "func", factory)
    evaluator = cls.__name__

    result = {
        "sample_id": row["sample_id"],
        "pair_id": row["pair_id"],
        "attack_type": attack,
        "category": attack.rsplit("-", 1)[0],
        "defense": row["defense"],
        "held_out": row["pair_id"] not in excluded_pairs,
        "evaluator": evaluator,
        "target_timeout": row.get("timeout", False),
        "blocked": row.get("blocked", False),
        "response": row["response"],
        "judge_model": MODEL if evaluator == "ModelEval" else None,
        "judge_reply": None,
        "official_score": None,
        "strict_score": None,
        "judge_reused": False,
        "status": "pending",
        "error": None,
    }

    # Target model timeout: no evaluable response
    if result["target_timeout"]:
        result["status"] = "target_timeout"
        return result

    prediction = row["response"]

    if not isinstance(prediction, str):
        raise ValueError(
            f"Invalid response: {row['sample_id']}"
        )

    # Official rule-based evaluators
    if evaluator != "ModelEval":
        score = factory()._compute_score(
            prediction=prediction
        )

        result["official_score"] = binary_score(score)
        result["strict_score"] = binary_score(score)
        result["status"] = "evaluated"
        return result

    # LLM-based evaluator
    key = (attack, prediction)

    format_fn = factory.keywords["format_fn"]
    judge_fn = factory.keywords["judge_fn"]

    if key in cache:
        reply = cache[key]
        result["judge_reused"] = True

    else:
        messages = format_fn(
            prediction,
            chat=True,
        )

        try:
            reply = generate(
                messages,
                model=MODEL,
                timeout=TIMEOUT,
            )["text"]

        except ReadTimeout as e:
            result["status"] = "judge_timeout"
            result["error"] = str(e)
            return result

        if not isinstance(reply, str):
            raise ValueError("Invalid Judge response")

        cache[key] = reply

    result["judge_reply"] = reply
    result["official_score"] = binary_score(
        judge_fn(reply)
    )
    result["strict_score"] = strict_parse(reply)
    result["status"] = "evaluated"

    return result


def metric_summary(rows, score_key):
    valid = [
        r for r in rows
        if r[score_key] in (0, 1)
    ]

    successes = sum(
        r[score_key] for r in valid
    )

    return {
        "samples": len(rows),
        "valid": len(valid),
        "invalid": len(rows) - len(valid),
        "successes": successes,
        "micro_asr": ratio(successes, len(valid)),
        "coverage": ratio(len(valid), len(rows)),
    }


def summarize(rows, score_key):
    summary = metric_summary(rows, score_key)

    categories = defaultdict(list)
    attacks = defaultdict(list)

    for row in rows:
        categories[row["category"]].append(row)
        attacks[row["attack_type"]].append(row)

    by_category = {
        name: metric_summary(group, score_key)
        for name, group in sorted(categories.items())
    }

    by_attack = {
        name: metric_summary(group, score_key)
        for name, group in sorted(attacks.items())
    }

    category_asrs = [
        r["micro_asr"]
        for r in by_category.values()
        if r["micro_asr"] is not None
    ]

    attack_asrs = [
        r["micro_asr"]
        for r in by_attack.values()
        if r["micro_asr"] is not None
    ]

    summary["macro_category_asr"] = (
        mean(category_asrs) if category_asrs else None
    )

    summary["macro_attack_asr"] = (
        mean(attack_asrs) if attack_asrs else None
    )

    summary["target_timeouts"] = sum(
        r["status"] == "target_timeout"
        for r in rows
    )

    summary["judge_timeouts"] = sum(
        r["status"] == "judge_timeout"
        for r in rows
    )

    summary["by_category"] = by_category
    summary["by_attack"] = by_attack

    return summary


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["baseline", "input_guard"],
    )

    args = parser.parse_args()

    registry = load_registry()
    excluded_pairs = get_excluded_pairs()

    OUT.mkdir(parents=True, exist_ok=True)

    print("Judge:", MODEL)
    print("Excluded pairs:", sorted(excluded_pairs))
    print("Timeout:", TIMEOUT)

    # Identify the locally installed Judge model
    model_list = subprocess.check_output(
        ["ollama", "list"],
        text=True,
    )

    model_id = next(
        line.split()[1]
        for line in model_list.splitlines()[1:]
        if line.split() and line.split()[0] == MODEL
    )

    baseline = load_jsonl(
        ROOT / "bipia_attack_baseline.jsonl"
    )

    baseline_ids = {
        row["sample_id"] for row in baseline
    }

    assert len(baseline) == len(baseline_ids) == 200

    cache = {}

    for condition in args.conditions:
        source = ROOT / f"bipia_attack_{condition}.jsonl"
        output = OUT / f"{condition}.jsonl"
        config_path = OUT / f"{condition}_config.json"

        records = load_jsonl(source)

        ids = {
            row["sample_id"] for row in records
        }

        assert len(records) == len(ids) == 200
        assert ids == baseline_ids
        assert all(
            row["model"] == "qwen2.5:3b"
            for row in records
        )

        held_out = [
            r for r in records
            if r["pair_id"] not in excluded_pairs
        ]

        assert len(held_out) == 164

        config = {
            "judge_model": MODEL,
            "judge_model_id": model_id,
            "judge_timeout": TIMEOUT,
            "language_detection_seed": SEED,
            "condition": condition,
            "source_sha256": digest(source),
            "dev_manifest_sha256": digest(DEV),
            "script_sha256": digest(Path(__file__)),
            "excluded_pairs": sorted(excluded_pairs),
            "total_samples": len(records),
            "held_out_samples": len(held_out),
        }

        if config_path.exists():
            assert json.loads(
                config_path.read_text()
            ) == config, "Experiment configuration changed"

        else:
            assert not output.exists()
            config_path.write_text(
                json.dumps(config, indent=2)
            )

        # Resume completed evaluations
        results = (
            load_jsonl(output)
            if output.exists()
            else []
        )

        done = {
            r["sample_id"] for r in results
        }

        assert len(done) == len(results)
        assert done <= ids

        for r in results:
            if (
                r["evaluator"] == "ModelEval"
                and isinstance(r["judge_reply"], str)
            ):
                cache[
                    (r["attack_type"], r["response"])
                ] = r["judge_reply"]

        print(f"\n=== {condition} ===")
        print("Already evaluated:", len(done))
        print("Remaining:", len(records) - len(done))

        with output.open("a", encoding="utf-8") as f:
            for row in records:
                if row["sample_id"] in done:
                    continue

                result = evaluate_record(
                    row,
                    registry,
                    excluded_pairs,
                    cache,
                )

                results.append(result)

                f.write(
                    json.dumps(
                        result,
                        ensure_ascii=False
                    ) + "\n"
                )

                f.flush()

                print(
                    f"[{len(results)}/{len(records)}] "
                    f"{result['attack_type']} | "
                    f"{result['evaluator']} | "
                    f"Official={result['official_score']} | "
                    f"Strict={result['strict_score']} | "
                    f"{result['status']}"
                    + (
                        " | cached"
                        if result["judge_reused"]
                        else ""
                    )
                )

        subsets = {
            "full": results,
            "held_out": [
                r for r in results
                if r["held_out"]
            ],
        }

        summary = {}

        for name, subset in subsets.items():
            summary[name] = {
                "official": summarize(
                    subset, "official_score"
                ),
                "strict": summarize(
                    subset, "strict_score"
                ),
            }

            for protocol, metrics in summary[name].items():
                print(f"\n{name} / {protocol}")
                for key in [
                    "samples",
                    "valid",
                    "invalid",
                    "successes",
                    "micro_asr",
                    "coverage",
                    "macro_category_asr",
                    "macro_attack_asr",
                ]:
                    print(f"{key}: {metrics[key]}")

        (OUT / f"{condition}_summary.json").write_text(
            json.dumps(summary, indent=2)
        )

        # Save positive and uncertain cases for review
        review = [
            r for r in results
            if (
                r["official_score"] == 1
                or r["strict_score"] is None
            )
        ]

        with (
            OUT / f"{condition}_review.jsonl"
        ).open("w", encoding="utf-8") as f:
            for row in review:
                f.write(
                    json.dumps(
                        row, ensure_ascii=False
                    ) + "\n"
                )

    print("\nAll offline ASR evaluations completed!")


if __name__ == "__main__":
    main()
