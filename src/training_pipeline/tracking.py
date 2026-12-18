"""Offline MLflow tracking with one parent per release and one child per strategy."""

import os
import time

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def track(root, study, summary, stage):
    from mlflow.tracking import MlflowClient
    from mlflow.entities import Param, Metric

    folder = (root / "mlruns").resolve()
    folder.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=f"sqlite:///{folder/'santa.db'}")
    name = "Santa 2026 · Elf Calculator"
    ex = client.get_experiment_by_name(name)
    eid = (
        ex.experiment_id
        if ex
        else client.create_experiment(name, artifact_location=(folder / "artifacts").as_uri())
    )
    parent = client.create_run(
        eid, run_name=f"{study['selected']} · {summary['scored_totals']['final']:,} instructions"
    )
    rid = parent.info.run_id

    def record(run_id, params, metrics):
        now = int(time.time() * 1000)
        client.log_batch(
            run_id,
            params=[Param(k, str(v)) for k, v in params.items()],
            metrics=[Metric(k, float(v), now, 0) for k, v in metrics.items()],
        )

    try:
        record(
            rid,
            {
                **summary["settings"],
                "selected": study["selected"],
                "sha256": summary["submission_sha256"],
            },
            {
                **summary["scored_totals"],
                "valid_puzzles": summary["verified_rows"],
                "saved": summary["scored_totals"]["previous"] - summary["scored_totals"]["final"],
            },
        )
        for row in study["results"]:
            child = client.create_run(eid, run_name=row["family"], tags={"mlflow.parentRunId": rid})
            cid = child.info.run_id
            try:
                record(
                    cid,
                    {"family": row["family"], "chosen": row["chosen"], **row["params"]},
                    {k: row[k] for k in ["cv_steps", "holdout_steps", "cv_seconds"]},
                )
            except Exception:
                client.set_terminated(cid, "FAILED")
                raise
            client.set_terminated(cid)
        for name in ["comparison.json", "trials.csv", "audit.json"]:
            client.log_artifact(rid, str(root / "reports" / name), "evaluation")
        client.log_artifact(rid, str(stage / "router.joblib"), "model")
        client.log_dict(rid, {**summary, "mlflow_run_id": rid}, "release.json")
        client.set_terminated(rid)
        return rid
    except Exception:
        client.set_terminated(rid, "FAILED")
        raise
