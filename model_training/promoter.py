"""Compare and promote a candidate ensemble without interactive input."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from model_training.evaluator import evaluate_ensemble


def promote_if_better(
    candidate_folder,
    champion_folder,
    test_path=None,
    min_recall=0.70,
    min_f1=0.70,
):
    candidate_metrics = evaluate_ensemble(candidate_folder, test_path)
    champion_metrics = evaluate_ensemble(champion_folder, test_path)
    passed_quality_gate = (
        candidate_metrics["recall"] >= min_recall
        and candidate_metrics["f1_score"] >= min_f1
    )
    better_than_champion = candidate_metrics["roc_auc"] > champion_metrics["roc_auc"]
    promoted = passed_quality_gate and better_than_champion

    if promoted:
        _replace_model_artifacts(Path(candidate_folder), Path(champion_folder))

    return {
        "promoted": promoted,
        "candidate": candidate_metrics,
        "champion": champion_metrics,
        "reasons": [] if promoted else [
            reason for reason, condition in (
                ("candidate recall below 0.70", not candidate_metrics["recall"] >= min_recall),
                ("candidate f1 below 0.70", not candidate_metrics["f1_score"] >= min_f1),
                ("candidate ROC-AUC is not better", not better_than_champion),
            ) if condition
        ],
    }


def _replace_model_artifacts(candidate_folder, champion_folder):
    champion_folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary_dir:
        staged = Path(temporary_dir)
        for source in candidate_folder.glob("*.pkl"):
            shutil.copy2(source, staged / source.name)
        shutil.copy2(candidate_folder / "model_info.json", staged / "model_info.json")
        for source in staged.iterdir():
            shutil.copy2(source, champion_folder / source.name)

        info_path = champion_folder / "model_info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        info["role"] = "champion"
        info_path.write_text(json.dumps(info, indent=4), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", default="models/challenger")
    parser.add_argument("--champion", default="models/champion")
    parser.add_argument("--test", default=None)
    args = parser.parse_args()
    result = promote_if_better(args.candidate, args.champion, args.test)
    print(json.dumps(result, indent=2))
    if not result["promoted"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
