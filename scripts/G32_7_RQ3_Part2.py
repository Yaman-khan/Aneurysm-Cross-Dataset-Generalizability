# ================================================================
# G32.4 — RQ3 FINAL INDEPENDENT TESTING
# ================================================================

import os
import gc
import time
import json
import hashlib
import zipfile

import numpy as np
import pandas as pd
import torch

from pathlib import Path
from tqdm.auto import tqdm

# ================================================================
# 1. SESSION CONFIGURATION
# ================================================================

MAX_MODELS_THIS_SESSION = 6
MAX_SESSION_HOURS = 4
BACKUP_EVERY = 100

ROOT = Path("/kaggle/working/generalization")
OUT = ROOT / "rq3_adaptation"
TEST_OUT = OUT / "independent_testing"

BACKUP_OUT = Path("/kaggle/working/rq3_test_backups")

TEST_OUT.mkdir(parents=True, exist_ok=True)
BACKUP_OUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda")

assert torch.cuda.is_available()

session_start = time.time()

print("=" * 70)
print("G32.7 — RQ3 INDEPENDENT TESTING: PART 2")
print("=" * 70)

print("GPU:", torch.cuda.get_device_name(0))
print("Maximum models this session:", MAX_MODELS_THIS_SESSION)
print("Maximum session hours:", MAX_SESSION_HOURS)
print("Inference batch size: 1")

# ================================================================
# 2. VERIFY PREPARATION
# ================================================================

with open(
    OUT / "restoration_verification/inference_consistency_report.json"
) as f:
    consistency = json.load(f)

assert consistency["verification_passed"]

for name in [
    "rq3_load_model",
    "rq3_predict",
    "rq3_candidates",
    "rq3_match",
    "sha256_file"
]:
    assert callable(globals().get(name)), (
        f"Missing function: {name}"
    )

assert PATCH == 96
assert STRIDE == 48
assert SPACING == 0.8
assert MIN_SCORE == 0.01
assert NMS_MM == 5.0
assert MATCH_MM == 5.0
assert FILTER_SIZE == 3

# ================================================================
# 3. LOAD VERIFIED MODELS AND TEST MANIFEST
# ================================================================

verified_path = (
    OUT / "restoration_verification"
    / "verified_model_checkpoints.csv"
)

models = pd.read_csv(
    verified_path,
    float_precision="round_trip"
)

threshold_path = (
    OUT / "validation/calibrated_thresholds.csv"
)

thresholds = pd.read_csv(
    threshold_path,
    float_precision="round_trip"
)

manifest_path = (
    ROOT / "independent_testing/rsna/test_manifest.csv"
)

test_manifest = pd.read_csv(
    manifest_path,
    dtype={"id": str}
).reset_index(drop=True)

training_pool = pd.read_csv(
    OUT / "training_pool.csv",
    dtype={"id": str}
)

validation_pool = pd.read_csv(
    OUT / "adaptation_validation.csv",
    dtype={"id": str}
)

assert len(models) == 19
assert models["run_id"].is_unique
assert len(thresholds) == 19
assert thresholds["run_id"].is_unique

assert len(test_manifest) == 592
assert test_manifest["id"].is_unique
assert int(test_manifest["n_points"].sum()) == 303

assert set(test_manifest["id"]).isdisjoint(
    training_pool["id"]
)

assert set(test_manifest["id"]).isdisjoint(
    validation_pool["id"]
)

assert all(
    Path(path).is_file()
    for path in test_manifest["path"]
)

# Verify exact saved validation thresholds and model hashes

threshold_lookup = thresholds.set_index("run_id")

for row in models.itertuples(index=False):

    original = threshold_lookup.loc[row.run_id]

    assert float(row.threshold) == float(
        original["threshold"]
    )

    assert row.sha256 == original["checkpoint_sha256"]

    assert sha256_file(
        Path(row.checkpoint)
    ) == row.sha256

print("\nAll 19 checkpoints verified")
print("All 19 validation thresholds verified")
print("Independent scans:", len(test_manifest))
print("Reference aneurysms:", 303)

# ================================================================
# 4. FIX EXPERIMENT EXECUTION ORDER
# ================================================================

expected_order = ["unadapted_source"]

for sample_size in [30, 60, 120]:

    for seed in [1, 2, 3]:

        for method in ["finetune", "scratch"]:

            expected_order.append(
                f"{method}_n{sample_size}_seed{seed}"
            )

assert set(expected_order) == set(models["run_id"])

models = (
    models.set_index("run_id")
    .loc[expected_order]
    .reset_index()
)

# ================================================================
# 5. ATOMIC FILE SAVING
# ================================================================

def save_json_atomic(data, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(temp, "w") as f:

        json.dump(
            data,
            f,
            indent=2,
            allow_nan=False
        )

    os.replace(temp, path)


def save_csv_atomic(frame, path):

    path = Path(path)

    temp = path.with_suffix(
        path.suffix + ".tmp"
    )

    frame.to_csv(temp, index=False)

    os.replace(temp, path)

# ================================================================
# 6. LOCK THE INDEPENDENT TESTING PROTOCOL
# ================================================================

protocol = {
    "research_question": "RQ3",
    "test_scans": 592,
    "test_aneurysms": 303,
    "model_count": 19,
    "model_order": expected_order,
    "manifest_sha256": sha256_file(manifest_path),
    "threshold_file_sha256": sha256_file(threshold_path),
    "models": [
        {
            "run_id": row.run_id,
            "sha256": row.sha256,
            "threshold": float(row.threshold)
        }
        for row in models.itertuples(index=False)
    ],
    "patch_size": PATCH,
    "stride": STRIDE,
    "voxel_spacing_mm": SPACING,
    "candidate_minimum_score": MIN_SCORE,
    "local_maximum_filter_size": FILTER_SIZE,
    "nms_radius_mm": NMS_MM,
    "matching_tolerance_mm": MATCH_MM,
    "inference_batch_size": 1,
    "threshold_source": "Adaptation validation",
    "validation_fp_budget": 0.5,
    "test_threshold_adjustment": False,
    "additional_training": False,
    "patient_level_independence_verified": False
}

protocol_path = TEST_OUT / "testing_protocol.json"

if protocol_path.exists():

    with open(protocol_path) as f:
        previous_protocol = json.load(f)

    assert previous_protocol == protocol, (
        "Existing testing protocol differs. Stop."
    )

    print("\nExisting testing protocol verified")

else:

    save_json_atomic(protocol, protocol_path)

    print("\nIndependent testing protocol locked")

save_csv_atomic(
    test_manifest,
    TEST_OUT / "test_manifest.csv"
)

# ================================================================
# 7. RESULT COLUMN DEFINITIONS
# ================================================================

CANDIDATE_COLUMNS = [
    "scan_id", "x", "y", "z",
    "score", "status", "matched_gt",
    "distance_mm"
]

GT_COLUMNS = [
    "scan_id", "gt_index", "x", "y", "z"
]

SCAN_COLUMNS = [
    "scan_id",
    "ground_truth_aneurysms",
    "TP", "FP", "FN"
]

# ================================================================
# 8. VALIDATE SAVED SCAN PROGRESS
# ================================================================

def read_scan_progress(path, row, scan):

    with open(path) as f:
        result = json.load(f)

    assert result["run_id"] == row.run_id

    assert result["scan_id"] == str(scan["id"])

    assert result["checkpoint_sha256"] == row.sha256

    assert float(result["threshold"]) == float(
        row.threshold
    )

    n_gt = int(scan["n_points"])

    assert result["ground_truth_aneurysms"] == n_gt
    assert len(result["ground_truth"]) == n_gt

    selected = [
        c for c in result["candidates"]
        if float(c["score"]) >= float(row.threshold)
    ]

    tp = sum(c["status"] == "TP" for c in selected)
    fp = sum(c["status"] == "FP" for c in selected)

    assert result["TP"] == tp
    assert result["FP"] == fp
    assert result["FN"] == n_gt - tp

    return result

# ================================================================
# 9. SAVE GLOBAL PROGRESS
# ================================================================

def update_global_progress():

    progress_rows = []

    for row in models.itertuples(index=False):

        model_dir = TEST_OUT / row.run_id

        progress_dir = model_dir / "scan_progress"

        completed = len(
            list(progress_dir.glob("scan_*.json"))
        )

        summary_exists = (
            model_dir / "test_summary.json"
        ).is_file()

        progress_rows.append({
            "run_id": row.run_id,
            "method": row.method,
            "sample_size": int(row.sample_size),
            "seed": int(row.seed),
            "completed_scans": completed,
            "total_scans": 592,
            "progress_percent": completed / 592 * 100,
            "status": (
                "completed"
                if completed == 592 and summary_exists
                else "in_progress"
                if completed > 0
                else "pending"
            )
        })

    progress = pd.DataFrame(progress_rows)

    save_csv_atomic(
        progress,
        TEST_OUT / "testing_progress.csv"
    )

    completed_models = int(
        progress["status"].eq("completed").sum()
    )

    completed_evaluations = int(
        progress["completed_scans"].sum()
    )

    report = {
        "completed_models": completed_models,
        "total_models": 19,
        "completed_evaluations": completed_evaluations,
        "total_evaluations": 19 * 592,
        "progress_percent": (
            completed_evaluations / (19 * 592) * 100
        )
    }

    save_json_atomic(
        report,
        TEST_OUT / "global_progress.json"
    )

    return progress, report

# ================================================================
# 10. CREATE RECOVERY BACKUP
# ================================================================

def create_recovery_backup():

    update_global_progress()

    final_zip = (
        BACKUP_OUT
        / "Aneurysm_RQ3_Testing_Latest.zip"
    )

    temp_zip = BACKUP_OUT / "testing_backup.tmp"

    files = sorted(
        p for p in TEST_OUT.rglob("*")
        if p.is_file()
        and p.suffix != ".tmp"
    )

    with zipfile.ZipFile(
        temp_zip,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=3
    ) as zf:

        for path in files:

            zf.write(
                path,
                arcname=str(path.relative_to(ROOT))
            )

    with zipfile.ZipFile(temp_zip, "r") as zf:

        assert zf.testzip() is None

    os.replace(temp_zip, final_zip)

    print(
        "\nRecovery backup saved:",
        round(final_zip.stat().st_size / 1024**2, 2),
        "MB"
    )

    return final_zip

# ================================================================
# 11. FINALIZE ONE COMPLETED MODEL
# ================================================================

def finalize_model(row):

    model_dir = TEST_OUT / row.run_id
    progress_dir = model_dir / "scan_progress"

    scan_rows = []
    candidate_rows = []
    gt_rows = []

    for i, scan in test_manifest.iterrows():

        path = progress_dir / f"scan_{i:04d}.json"

        assert path.is_file()

        result = read_scan_progress(
            path, row, scan
        )

        scan_rows.append({
            key: result[key]
            for key in SCAN_COLUMNS
        })

        candidate_rows.extend(
            result["candidates"]
        )

        gt_rows.extend(
            result["ground_truth"]
        )

    per_scan = pd.DataFrame(
        scan_rows,
        columns=SCAN_COLUMNS
    )

    candidates = pd.DataFrame(
        candidate_rows,
        columns=CANDIDATE_COLUMNS
    )

    ground_truth = pd.DataFrame(
        gt_rows,
        columns=GT_COLUMNS
    )

    assert len(per_scan) == 592
    assert len(ground_truth) == 303

    tp = int(per_scan["TP"].sum())
    fp = int(per_scan["FP"].sum())
    fn = int(per_scan["FN"].sum())

    assert tp + fn == 303

    sensitivity = tp / 303 * 100

    precision = (
        tp / (tp + fp) * 100
        if tp + fp > 0
        else None
    )

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn > 0
        else None
    )

    summary = {
        "run_id": row.run_id,
        "method": row.method,
        "sample_size": int(row.sample_size),
        "seed": int(row.seed),
        "checkpoint_sha256": row.sha256,
        "threshold": float(row.threshold),
        "test_scans": 592,
        "test_aneurysms": 303,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "sensitivity_percent": sensitivity,
        "FP_per_scan": fp / 592,
        "precision_percent": precision,
        "F1_score": f1,
        "candidate_count": len(candidates)
    }

    save_csv_atomic(
        per_scan,
        model_dir / "per_scan_results.csv"
    )

    save_csv_atomic(
        candidates,
        model_dir / "matched_candidates.csv"
    )

    save_csv_atomic(
        ground_truth,
        model_dir / "ground_truth.csv"
    )

    save_csv_atomic(
        pd.DataFrame([summary]),
        model_dir / "test_summary.csv"
    )

    save_json_atomic(
        summary,
        model_dir / "test_summary.json"
    )

    print("\n" + "=" * 65)
    print("MODEL COMPLETED:", row.run_id)
    print("=" * 65)

    print("TP:", tp)
    print("FP:", fp)
    print("FN:", fn)
    print("Sensitivity:", round(sensitivity, 4), "%")
    print("FP per scan:", round(fp / 592, 4))
    print("F1 score:", round(f1, 4))

    return summary

# ================================================================
# 12. INDEPENDENT TESTING LOOP
# ================================================================

completed_this_session = 0
new_evaluations = 0
stop_requested = False

initial_progress, initial_report = (
    update_global_progress()
)

print("\nPreviously completed models:",
      initial_report["completed_models"])

print("Previously completed evaluations:",
      initial_report["completed_evaluations"])

# Part 2 safety guard: require all Part 1 results and no Part 3 results.
assert initial_progress.iloc[:7]["status"].eq("completed").all(), (
    "Part 1 incomplete. Restore the verified backup before continuing."
)
assert initial_progress.iloc[13:]["completed_scans"].eq(0).all(), (
    "Unexpected Part 3 progress. Stop and inspect."
)
assert models.iloc[7:13]["sample_size"].eq(60).all()
assert initial_progress.iloc[:7]["completed_scans"].sum() == 4144
print("Part 1 preserved: 7 models / 4144 evaluations")
print("Part 2 only: six 60-scan models")

try:

    for row in models.iloc[:13].itertuples(index=False):

        if completed_this_session >= MAX_MODELS_THIS_SESSION:
            break

        if (
            time.time() - session_start
        ) / 3600 >= MAX_SESSION_HOURS:
            break

        model_dir = TEST_OUT / row.run_id

        progress_dir = model_dir / "scan_progress"

        progress_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        existing_count = 0

        # Verify previously completed scans

        for i, scan in test_manifest.iterrows():

            path = progress_dir / f"scan_{i:04d}.json"

            if path.exists():

                read_scan_progress(path, row, scan)

                existing_count += 1

        if existing_count == 592:

            if not (
                model_dir / "test_summary.json"
            ).exists():

                finalize_model(row)

            print(
                "\nSkipping completed model:",
                row.run_id
            )

            continue

        print("\n" + "=" * 65)
        print("TESTING MODEL:", row.run_id)
        print("=" * 65)

        print("Frozen validation threshold:",
              repr(float(row.threshold)))

        print("Previously completed scans:",
              existing_count)

        model = rq3_load_model(
            Path(row.checkpoint)
        )

        bar = tqdm(
            total=592,
            initial=existing_count,
            desc=row.run_id
        )

        try:

            for i, scan in test_manifest.iterrows():

                progress_path = (
                    progress_dir / f"scan_{i:04d}.json"
                )

                if progress_path.exists():
                    continue

                elapsed_hours = (
                    time.time() - session_start
                ) / 3600

                if elapsed_hours >= MAX_SESSION_HOURS:

                    stop_requested = True
                    break

                scan_id = str(scan["id"])

                with np.load(scan["path"]) as data:

                    volume = data["vol"]
                    points = np.asarray(
                        data["points"]
                    ).reshape(-1, 3)

                n_gt = len(points)

                assert volume.ndim == 3
                assert volume.dtype == np.uint8
                assert n_gt == int(scan["n_points"])

                # Frozen inference procedure

                heatmap = rq3_predict(
                    model, volume
                )

                coords, scores = rq3_candidates(
                    heatmap
                )

                candidates = rq3_match(
                    scan_id,
                    coords,
                    scores,
                    points
                )

                # Convert non-finite FP distances to JSON null

                for candidate in candidates:

                    if not np.isfinite(
                        candidate["distance_mm"]
                    ):

                        candidate["distance_mm"] = None

                # Apply exact validation-calibrated threshold

                selected = [
                    candidate
                    for candidate in candidates
                    if float(candidate["score"])
                    >= float(row.threshold)
                ]

                tp = int(sum(
                    c["status"] == "TP"
                    for c in selected
                ))

                fp = int(sum(
                    c["status"] == "FP"
                    for c in selected
                ))

                fn = int(n_gt - tp)

                assert fn >= 0

                ground_truth = [
                    {
                        "scan_id": scan_id,
                        "gt_index": int(j),
                        "x": float(point[0]),
                        "y": float(point[1]),
                        "z": float(point[2])
                    }
                    for j, point in enumerate(points)
                ]

                result = {
                    "run_id": row.run_id,
                    "scan_id": scan_id,
                    "checkpoint_sha256": row.sha256,
                    "threshold": float(row.threshold),
                    "ground_truth_aneurysms": int(n_gt),
                    "TP": tp,
                    "FP": fp,
                    "FN": fn,
                    "candidates": candidates,
                    "ground_truth": ground_truth
                }

                save_json_atomic(
                    result,
                    progress_path
                )

                new_evaluations += 1

                bar.update(1)

                del volume, heatmap
                del coords, scores, candidates

                if new_evaluations % BACKUP_EVERY == 0:

                    create_recovery_backup()

        finally:

            bar.close()

            del model

            gc.collect()
            torch.cuda.empty_cache()

        completed_scans = len(
            list(progress_dir.glob("scan_*.json"))
        )

        if completed_scans == 592:

            finalize_model(row)

            completed_this_session += 1

            create_recovery_backup()

        if stop_requested:

            print("\nSession time limit reached")
            break

except KeyboardInterrupt:

    print("\nTesting manually interrupted.")
    print("Completed scans have been saved.")

finally:

    # ============================================================
    # 13. COLLECT COMPLETED MODEL RESULTS
    # ============================================================

    summaries = []

    for row in models.itertuples(index=False):

        summary_path = (
            TEST_OUT / row.run_id
            / "test_summary.json"
        )

        if summary_path.exists():

            with open(summary_path) as f:
                summary = json.load(f)

            assert summary["run_id"] == row.run_id

            assert summary["checkpoint_sha256"] == row.sha256

            assert float(summary["threshold"]) == float(
                row.threshold
            )

            summaries.append(summary)

    if summaries:

        results = pd.DataFrame(summaries)

        save_csv_atomic(
            results,
            TEST_OUT / "all_test_results.csv"
        )

        # Only aggregate groups with all three seeds completed

        aggregate_rows = []

        adapted = results.loc[
            results["method"].isin(
                ["finetune", "scratch"]
            )
        ]

        for (method, size), group in adapted.groupby(
            ["method", "sample_size"]
        ):

            if len(group) != 3:
                continue

            assert set(group["seed"]) == {1, 2, 3}

            aggregate_rows.append({
                "method": method,
                "sample_size": int(size),
                "completed_seeds": 3,
                "mean_sensitivity_percent": (
                    group["sensitivity_percent"].mean()
                ),
                "SD_sensitivity_percent": (
                    group["sensitivity_percent"].std(ddof=1)
                ),
                "mean_FP_per_scan": (
                    group["FP_per_scan"].mean()
                ),
                "SD_FP_per_scan": (
                    group["FP_per_scan"].std(ddof=1)
                ),
                "mean_F1_score": (
                    group["F1_score"].mean()
                )
            })

        if aggregate_rows:

            save_csv_atomic(
                pd.DataFrame(aggregate_rows),
                TEST_OUT / "test_aggregate.csv"
            )

    # ============================================================
    # 14. FINAL SESSION REPORT AND BACKUP
    # ============================================================

    progress, report = update_global_progress()

    backup_path = create_recovery_backup()

    elapsed_minutes = (
        time.time() - session_start
    ) / 60

    print("\n" + "=" * 70)
    print("G32.7 — PART 2 SESSION REPORT")
    print("=" * 70)

    print("New evaluations:", new_evaluations)

    print("Models completed this session:",
          completed_this_session)

    print("Total completed models:",
          report["completed_models"], "/ 19")

    print("Total completed evaluations:",
          report["completed_evaluations"], "/ 11248")

    print("Overall testing progress:",
          round(report["progress_percent"], 2), "%")

    print("Session elapsed minutes:",
          round(elapsed_minutes, 2))

    print("\nAdditional training: No")
    print("Threshold adjustment: No")
    print("Model modification: No")

    print("\nResults directory:", TEST_OUT)
    print("Recovery backup:", backup_path)

    display(progress)

    if summaries:

        print("\nCompleted independent test results:")

        display(
            pd.DataFrame(summaries)[[
                "run_id",
                "sample_size",
                "seed",
                "TP",
                "FP",
                "FN",
                "sensitivity_percent",
                "FP_per_scan",
                "F1_score"
            ]]
        )

    if report["completed_models"] == 19:

        print("\nALL RQ3 INDEPENDENT TESTING COMPLETED")

    else:

        print("\nRemaining models can be resumed")
        print("Download the recovery backup before stopping")