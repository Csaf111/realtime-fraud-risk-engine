"""Train an explainable model: the logistic baseline or gradient-boosted trees.

Examples:
    # Real data (download PaySim first, see docs/dataset-paysim.md)
    python -m fraud_engine.train --data data/raw/PS_20174392719_1491204439457_log.csv

    # Quick run on a sample
    python -m fraud_engine.train --data data/raw/paysim.csv --nrows 500000

    # Pipeline smoke test on synthetic data (what CI does)
    python -m fraud_engine.train --synthetic 5000 --out models/synthetic.json

    # Gradient-boosted trees with exact TreeSHAP explanations (same features, same split)
    python -m fraud_engine.train --data data/raw/paysim.csv --model gbt --n-estimators 200

    # Recommend thresholds for an alert budget: review <= 1% of traffic, block <= 0.2%
    python -m fraud_engine.train --data data/raw/paysim.csv --review-budget 0.01 \
        --block-budget 0.002

    # Retrain a candidate from the engine's own labelled traffic (FRE_FEEDBACK_LOG_PATH),
    # then deploy it as a shadow model with FRE_SHADOW_MODEL_PATH
    python -m fraud_engine.train --feedback data/feedback.jsonl --out models/candidate.json
"""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

from .artifacts import ScoringModel, sha256_file
from .calibration import calibration_report, summary_line
from .drift import ScoreReference
from .evaluation import outcome_report, value_report
from .feature_drift import FeatureReference
from .features import FEATURE_NAMES
from .feedback import dedupe_feedback, read_feedback
from .model import LogisticBaseline
from .preprocessing import (
    LABEL,
    build_feature_frame,
    fit_standardiser,
    leakage_checks,
    load_paysim,
    temporal_split,
)
from .synthetic import write_csv
from .thresholds import blend_risk, evaluate_thresholds, select_thresholds
from .trees import GradientBoostedTrees

MODEL_CHOICES = ("logreg", "gbt")
# Exported trees must reproduce scikit-learn's log-odds to within float rounding.
EXPORT_PARITY_TOL = 1e-9
EXPORT_PARITY_ROWS = 1000


def _metrics(
    y: np.ndarray,
    p: np.ndarray,
    threshold: float,
    amounts: np.ndarray | None = None,
    types: np.ndarray | None = None,
) -> dict[str, Any]:
    """Ranking metrics plus counts and rates at ``threshold``; undefined metrics are ``None``.

    ROC-AUC needs both classes and PR-AUC (average precision) needs at least one fraud.
    scikit-learn answers those cases with ``NaN`` (not valid JSON) and ``0.0``.

    With ``amounts`` the report adds ``value`` (fraud value flagged and legitimate value
    held up, :func:`~fraud_engine.evaluation.value_report`), and with ``types`` it adds
    ``by_transaction_type``: the same metrics inside each type, so the training report
    has the shape the PaySim replay report already has. Evaluation only: both arrays are
    read after scoring, never as features.
    """
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    flagged = p >= threshold
    positives = int(np.sum(y == 1))
    report: dict[str, Any] = {
        "roc_auc": float(roc_auc_score(y, p)) if 0 < positives < len(y) else None,
        "pr_auc": float(average_precision_score(y, p)) if positives else None,
        "threshold": threshold,
        **outcome_report(zip(y.tolist(), flagged.tolist(), strict=True)),
    }
    if amounts is not None:
        amounts = np.asarray(amounts, dtype=float)
        if len(amounts) != len(y):
            raise ValueError("amounts must have one entry per scored transaction")
        report["value"] = value_report(
            zip(y.tolist(), flagged.tolist(), amounts.tolist(), strict=True)
        )
    if types is not None:
        types = np.asarray(types).astype(str)
        if len(types) != len(y):
            raise ValueError("types must have one entry per scored transaction")
        by_type: dict[str, Any] = {}
        for txn_type in sorted(set(types.tolist())):
            mask = types == txn_type
            sliced_amounts = None if amounts is None else amounts[mask]
            by_type[txn_type] = _metrics(y[mask], p[mask], threshold, amounts=sliced_amounts)
        report["by_transaction_type"] = by_type
    return report


def _served_scores(
    model: ScoringModel, frame: Any, model_weight: float, rules_floor: float = 0.0
) -> list[float]:
    """Blended risk scores for a feature frame, computed exactly as the API serves them."""
    feats = frame[list(FEATURE_NAMES)].to_dict(orient="records")
    rules = frame["rules_score"].tolist()
    return [
        blend_risk(model.predict_proba(f), float(r), model_weight, rules_floor)
        for f, r in zip(feats, rules, strict=True)
    ]


def _validation_slice(train_df: Any, validation_frac: float) -> Any:
    """Most recent ``validation_frac`` of the (chronologically sorted) training window."""
    n_val = max(1, round(len(train_df) * validation_frac))
    return train_df.iloc[-n_val:]


def _check_export_parity(model: GradientBoostedTrees, clf: Any, X: np.ndarray) -> None:
    """Fail training if the pure-Python export disagrees with scikit-learn."""
    rows = X[:EXPORT_PARITY_ROWS]
    expected = clf.decision_function(rows)
    for vec, want in zip(rows, expected, strict=True):
        got = model.log_odds(dict(zip(model.feature_names, vec.tolist(), strict=True)))
        if abs(got - float(want)) > EXPORT_PARITY_TOL * max(1.0, abs(float(want))):
            raise RuntimeError(
                f"Exported trees disagree with scikit-learn: {got!r} vs {float(want)!r}"
            )


def _fit_model(
    model_type: str,
    train_features: Any,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    version: str,
    C: float = 1.0,
    n_estimators: int = 100,
    max_depth: int = 3,
    learning_rate: float = 0.1,
    random_state: int = 0,
) -> tuple[ScoringModel, np.ndarray, dict[str, Any]]:
    """Fit the chosen model on TRAINING rows only; return it, test probabilities and the
    hyperparameters. Shared by PaySim training and feedback retraining so both produce
    identical artifacts from identical inputs."""
    feature_cols = list(FEATURE_NAMES)
    model: ScoringModel
    if model_type == "logreg":
        mean, scale = fit_standardiser(train_features)
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
        clf.fit((X_tr - mean) / scale, y_tr)
        p_te = clf.predict_proba((X_te - mean) / scale)[:, 1]
        model = LogisticBaseline(
            feature_names=feature_cols,
            mean=mean.tolist(),
            scale=scale.tolist(),
            coef=clf.coef_[0].tolist(),
            intercept=float(clf.intercept_[0]),
            version=version,
        )
        return model, p_te, {"C": C}
    gbt = GradientBoostingClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
    )
    # Trees take raw features (no standardisation); balance classes like the baseline.
    gbt.fit(X_tr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr))
    p_te = gbt.predict_proba(X_te)[:, 1]
    model = GradientBoostedTrees.from_sklearn(gbt, feature_cols, X_tr, version=version)
    _check_export_parity(model, gbt, X_te if len(X_te) else X_tr)
    return (
        model,
        p_te,
        {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "random_state": random_state,
        },
    )


def reference_path_for(model_path: str | Path) -> Path:
    """Where the score reference for a model artifact is written."""
    return Path(model_path).with_suffix(".score_reference.json")


def _score_reference(
    model: ScoringModel,
    train_df: Any,
    validation_frac: float,
    model_weight: float,
    rules_floor: float = 0.0,
) -> ScoreReference:
    """Served-score distribution on the most recent slice of the training window.

    Label-free and never touches the test window, like threshold selection.
    """
    val_df = _validation_slice(train_df, validation_frac)
    return ScoreReference.from_scores(
        _served_scores(model, val_df, model_weight, rules_floor),
        model_weight=model_weight,
        rules_floor=rules_floor,
        steps=[int(val_df["step"].min()), int(val_df["step"].max())],
        model_version=model.version,
    )


def feature_reference_path_for(model_path: str | Path) -> Path:
    """Where the per-feature drift reference for a model artifact is written."""
    return Path(model_path).with_suffix(".feature_reference.json")


def _feature_reference(
    model: ScoringModel, train_df: Any, validation_frac: float
) -> FeatureReference:
    """Per-feature distributions on the most recent slice of the training window.

    Reads only the served ``FEATURE_NAMES`` columns (point-in-time, label-free) and never
    touches the test window, like the score reference.
    """
    val_df = _validation_slice(train_df, validation_frac)
    rows = val_df[list(FEATURE_NAMES)].to_dict(orient="records")
    return FeatureReference.from_rows(
        rows,
        steps=[int(val_df["step"].min()), int(val_df["step"].max())],
        model_version=model.version,
    )


def _alert_budget(
    model: ScoringModel,
    train_df: Any,
    test_df: Any,
    review_budget: float,
    block_budget: float,
    validation_frac: float,
    model_weight: float,
    rules_floor: float = 0.0,
) -> dict[str, Any]:
    """Pick thresholds on the most recent slice of the training window, report on test.

    Selection is label-free (score quantiles only) and never sees the test window.
    """
    val_df = _validation_slice(train_df, validation_frac)
    selection = select_thresholds(
        _served_scores(model, val_df, model_weight, rules_floor), review_budget, block_budget
    )
    test_scores = _served_scores(model, test_df, model_weight, rules_floor)
    return {
        **selection.as_dict(),
        "model_weight": model_weight,
        "rules_floor": rules_floor,
        "validation_rows": len(val_df),
        "validation_steps": [int(val_df["step"].min()), int(val_df["step"].max())],
        "test": evaluate_thresholds(
            test_scores,
            test_df[LABEL].astype(int).tolist(),
            selection.review_threshold,
            selection.block_threshold,
        ),
    }


def train(
    data_path: str | Path,
    out_path: str | Path,
    nrows: int | None = None,
    test_frac: float = 0.2,
    gap_steps: int = 24,
    window_steps: int = 24,
    C: float = 1.0,
    version: str | None = None,
    review_budget: float | None = None,
    block_budget: float | None = None,
    validation_frac: float = 0.2,
    model_weight: float = 0.6,
    rules_floor: float = 0.0,
    model_type: str = "logreg",
    n_estimators: int = 100,
    max_depth: int = 3,
    learning_rate: float = 0.1,
    random_state: int = 0,
) -> dict[str, Any]:
    if model_type not in MODEL_CHOICES:
        raise ValueError(f"model_type must be one of {MODEL_CHOICES}")
    if (review_budget is None) != (block_budget is None):
        raise ValueError("review_budget and block_budget must be given together")
    if not 0.0 < validation_frac < 1.0:
        raise ValueError("validation_frac must be between 0 and 1")
    if not 0.0 <= rules_floor <= 1.0:  # also rejects NaN
        raise ValueError("rules_floor must be between 0 and 1")
    raw = load_paysim(data_path, nrows=nrows)
    frame = build_feature_frame(raw, window_steps=window_steps)
    train_df, test_df, split = temporal_split(frame, test_frac=test_frac, gap_steps=gap_steps)
    feature_cols = list(FEATURE_NAMES)
    report = leakage_checks(train_df, test_df, feature_cols, gap_steps)

    X_tr = train_df[feature_cols].to_numpy(dtype=float)
    X_te = test_df[feature_cols].to_numpy(dtype=float)
    y_tr = train_df[LABEL].to_numpy()
    y_te = test_df[LABEL].to_numpy()
    # Evaluation-only columns, read after scoring for value and per-type outcomes.
    amounts_te = test_df["amount"].to_numpy(dtype=float)
    types_te = test_df["type"].to_numpy()

    version = version or datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    model, p_te, hyperparams = _fit_model(
        model_type,
        train_df[feature_cols],
        X_tr,
        y_tr,
        X_te,
        version,
        C=C,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
    )

    metrics = {
        "model": _metrics(y_te, p_te, 0.5, amounts_te, types_te),
        "rules_only_baseline": _metrics(
            y_te, test_df["rules_score"].to_numpy(), 0.5, amounts_te, types_te
        ),
        # Rules points and the blend are heuristic scores, not probabilities: calibration is
        # reported for the model's own probabilities only.
        "calibration": calibration_report(y_te.tolist(), p_te.tolist()),
        "split": split.__dict__,
        "leakage_report": report,
        "data": str(data_path),
        "nrows": nrows,
        "window_steps": window_steps,
        "model_type": model_type,
        "hyperparams": hyperparams,
    }
    if review_budget is not None and block_budget is not None:
        metrics["alert_budget"] = _alert_budget(
            model,
            train_df,
            test_df,
            review_budget,
            block_budget,
            validation_frac,
            model_weight,
            rules_floor,
        )
    reference = _score_reference(model, train_df, validation_frac, model_weight, rules_floor)
    ref_path = reference_path_for(out_path)
    metrics["score_reference"] = {
        "path": str(ref_path),
        "rows": reference.n,
        "steps": reference.steps,
        "model_weight": model_weight,
        "rules_floor": rules_floor,
    }
    feature_reference = _feature_reference(model, train_df, validation_frac)
    feat_ref_path = feature_reference_path_for(out_path)
    metrics["feature_reference"] = {
        "path": str(feat_ref_path),
        "rows": feature_reference.n,
        "steps": feature_reference.steps,
    }
    model.metadata = {"trained_at": datetime.now(UTC).isoformat(), "metrics": metrics}
    model.save(out_path)
    reference.save(ref_path)
    feature_reference.save(feat_ref_path)
    Path(out_path).with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


SERVED_SCORE = "served_risk_score"


def feedback_frame(feedback_path: str | Path) -> pd.DataFrame:
    """Load a feedback log as a time-ordered, id-deduped frame.

    Columns: ``FEATURE_NAMES`` (the exact served vectors), ``step`` (ordering only),
    ``LABEL`` and ``served_risk_score`` (the live model's score, kept only as a baseline to
    beat; it is never a feature). Transaction ids, decisions and model versions are dropped.
    """
    records = dedupe_feedback(read_feedback(feedback_path))
    if not records:
        raise ValueError(f"{feedback_path}: feedback log has no records")
    rows = [
        {
            **{name: float(r.features[name]) for name in FEATURE_NAMES},
            "step": r.step,
            LABEL: int(r.is_fraud),
            SERVED_SCORE: r.risk_score,
        }
        for r in records
    ]
    return pd.DataFrame(rows, columns=[*FEATURE_NAMES, "step", LABEL, SERVED_SCORE])


def train_from_feedback(
    feedback_path: str | Path,
    out_path: str | Path,
    test_frac: float = 0.2,
    gap_steps: int = 24,
    C: float = 1.0,
    version: str | None = None,
    validation_frac: float = 0.2,
    model_type: str = "logreg",
    n_estimators: int = 100,
    max_depth: int = 3,
    learning_rate: float = 0.1,
    random_state: int = 0,
) -> dict[str, Any]:
    """Retrain a candidate model from the delayed-label feedback log.

    Same temporal split, embargo gap and leakage checks as PaySim training, but on the
    feature vectors the engine actually served, so online/offline parity holds by
    construction. The test window reports the candidate next to the live model's served
    scores. The result is meant to be deployed as a shadow model first
    (``FRE_SHADOW_MODEL_PATH``), never promoted straight to live.

    The feedback log has no raw transaction, so the rules score (and therefore the blended
    score reference and alert-budget thresholds) cannot be rebuilt here; the per-feature
    drift reference is written from the most recent slice of the training window.
    """
    if model_type not in MODEL_CHOICES:
        raise ValueError(f"model_type must be one of {MODEL_CHOICES}")
    if not 0.0 < validation_frac < 1.0:
        raise ValueError("validation_frac must be between 0 and 1")
    frame = feedback_frame(feedback_path)
    train_df, test_df, split = temporal_split(frame, test_frac=test_frac, gap_steps=gap_steps)
    feature_cols = list(FEATURE_NAMES)
    report = leakage_checks(train_df, test_df, feature_cols, gap_steps)

    X_tr = train_df[feature_cols].to_numpy(dtype=float)
    X_te = test_df[feature_cols].to_numpy(dtype=float)
    y_tr = train_df[LABEL].to_numpy()
    y_te = test_df[LABEL].to_numpy()

    version = version or datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    model, p_te, hyperparams = _fit_model(
        model_type,
        train_df[feature_cols],
        X_tr,
        y_tr,
        X_te,
        version,
        C=C,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
    )
    metrics: dict[str, Any] = {
        "source": "feedback",
        "model": _metrics(y_te, p_te, 0.5),
        "served_baseline": _metrics(y_te, test_df[SERVED_SCORE].to_numpy(dtype=float), 0.5),
        "calibration": calibration_report(y_te.tolist(), p_te.tolist()),
        "split": split.__dict__,
        "leakage_report": report,
        "data": str(feedback_path),
        "feedback_records": len(frame),
        "model_type": model_type,
        "hyperparams": hyperparams,
        "score_reference": None,
    }
    feature_reference = _feature_reference(model, train_df, validation_frac)
    feat_ref_path = feature_reference_path_for(out_path)
    metrics["feature_reference"] = {
        "path": str(feat_ref_path),
        "rows": feature_reference.n,
        "steps": feature_reference.steps,
    }
    model.metadata = {"trained_at": datetime.now(UTC).isoformat(), "metrics": metrics}
    model.save(out_path)
    feature_reference.save(feat_ref_path)
    Path(out_path).with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", help="Path to the PaySim CSV")
    src.add_argument("--synthetic", type=int, metavar="N", help="Generate N synthetic rows instead")
    src.add_argument(
        "--feedback",
        metavar="JSONL",
        help="Retrain from a delayed-label feedback log (FRE_FEEDBACK_LOG_PATH) instead",
    )
    ap.add_argument("--out", default="models/baseline.json")
    ap.add_argument("--nrows", type=int, default=None)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--gap-steps", type=int, default=24)
    ap.add_argument("--window-steps", type=int, default=24)
    ap.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default="logreg",
        help="logreg (default): logistic baseline; gbt: gradient-boosted trees + TreeSHAP",
    )
    ap.add_argument("--C", type=float, default=1.0, help="logreg: inverse regularisation")
    ap.add_argument("--n-estimators", type=int, default=100, help="gbt: number of trees")
    ap.add_argument("--max-depth", type=int, default=3, help="gbt: depth of each tree")
    ap.add_argument("--learning-rate", type=float, default=0.1, help="gbt: shrinkage")
    ap.add_argument("--version", default=None)
    ap.add_argument(
        "--review-budget",
        type=float,
        default=None,
        help="Max share of traffic sent to REVIEW or BLOCK (e.g. 0.01); needs --block-budget",
    )
    ap.add_argument("--block-budget", type=float, default=None, help="Max share of traffic BLOCKed")
    ap.add_argument(
        "--validation-frac",
        type=float,
        default=0.2,
        help="Most recent share of the training window used for thresholds and the drift "
        "score/feature references",
    )
    ap.add_argument(
        "--model-weight", type=float, default=0.6, help="Blend weight, as FRE_MODEL_WEIGHT"
    )
    ap.add_argument(
        "--rules-floor",
        type=float,
        default=0.0,
        help="Rules as a hard score floor (0-1), as FRE_RULES_FLOOR",
    )
    a = ap.parse_args(argv)
    if (a.review_budget is None) != (a.block_budget is None):
        ap.error("--review-budget and --block-budget must be given together")
    if a.feedback:
        if a.review_budget is not None or a.rules_floor:
            ap.error("--feedback has no raw transactions: budgets and --rules-floor need them")
        fm = train_from_feedback(
            a.feedback,
            a.out,
            a.test_frac,
            a.gap_steps,
            a.C,
            a.version,
            validation_frac=a.validation_frac,
            model_type=a.model,
            n_estimators=a.n_estimators,
            max_depth=a.max_depth,
            learning_rate=a.learning_rate,
        )
        fsum = {"model": fm["model"], "served_baseline": fm["served_baseline"]}
        print(json.dumps(fsum, indent=2))
        print(summary_line(fm["calibration"]))
        print(f"Saved candidate model to {a.out}")
        print(f"Saved feature drift reference to {fm['feature_reference']['path']}")
        print(
            f"Deploy as a shadow model first: FRE_SHADOW_MODEL_PATH={a.out} "
            f"FRE_SHADOW_MODEL_SHA256={sha256_file(a.out)}"
        )
        return

    if a.synthetic:
        tmp = Path(tempfile.mkdtemp()) / "synthetic.csv"
        data = write_csv(tmp, n=a.synthetic)
    else:
        data = Path(a.data)

    m = train(
        data,
        a.out,
        a.nrows,
        a.test_frac,
        a.gap_steps,
        a.window_steps,
        a.C,
        a.version,
        review_budget=a.review_budget,
        block_budget=a.block_budget,
        validation_frac=a.validation_frac,
        model_weight=a.model_weight,
        rules_floor=a.rules_floor,
        model_type=a.model,
        n_estimators=a.n_estimators,
        max_depth=a.max_depth,
        learning_rate=a.learning_rate,
    )
    summary = {"model": m["model"], "rules_only_baseline": m["rules_only_baseline"]}
    if "alert_budget" in m:
        summary["alert_budget"] = m["alert_budget"]
    print(json.dumps(summary, indent=2))
    print(summary_line(m["calibration"]))
    if "alert_budget" in m:
        ab = m["alert_budget"]
        if not ab["budget_met"]:
            print("WARNING: alert budget not attainable on the validation window (score ties)")
        print(
            f"Recommended: FRE_REVIEW_THRESHOLD={ab['review_threshold']} "
            f"FRE_BLOCK_THRESHOLD={ab['block_threshold']} FRE_MODEL_WEIGHT={a.model_weight} "
            f"FRE_RULES_FLOOR={a.rules_floor}"
        )
    print(f"Saved model to {a.out}")
    print(f"Pin it: FRE_MODEL_SHA256={sha256_file(a.out)}")
    print(f"Saved drift score reference to {m['score_reference']['path']}")
    print(f"Saved feature drift reference to {m['feature_reference']['path']}")


if __name__ == "__main__":  # pragma: no cover
    main()
