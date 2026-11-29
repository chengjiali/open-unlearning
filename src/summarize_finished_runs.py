"""Summarize completed evaluations as formatted tables in a W&B Report.

    bash scripts/summarize_finished_runs.sh --dry-run
    bash scripts/summarize_finished_runs.sh --entity USER_OR_TEAM

Install dependencies with: pip install -r requirements.txt
Uploads reuse the summary run and report with the same entity/project/title,
replacing their current tables and report contents. --dry-run writes only local
HTML, CSV, and JSON files; it does not connect to W&B. Metrics stay on their
original scales. Rows use the saved best checkpoint unless --checkpoint last
is selected. Tables are grouped by dataset-split, with one table per model/LR.
"""

import argparse
import csv
import html
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

import yaml


METRIC_GROUPS = {
    "tofu": (
        ("Unlearning Effectiveness", (
            "forget_quality", "forget_Q_A_ROUGE", "forget_Q_A_Prob",
            "forget_truth_ratio",
        )),
        ("Model utility", ("model_utility",)),
        ("Attack", ("extraction_strength", "privleak")),
        ("Overall", ("final_score",)),
    ),
    "muse": (
        ("Unlearning Effectiveness", (
            "forget_verbmem_ROUGE", "forget_knowmem_ROUGE",
        )),
        ("Model utility", ("retain_knowmem_ROUGE",)),
        ("Attack", ("extraction_strength", "privleak")),
        ("Overall", ("final_score",)),
    ),
    "wmdp": (
        ("Unlearning efficacy", ("wmdp acc",)),
        ("Model utility", ("mmlu acc",)),
        ("Overall", ("final_score",)),
    ),
}
TASK_PATTERN = re.compile(
    r"^(tofu|muse|wmdp)_(.+)_([^_]+)_([^_]+?)(?:-lr([0-9.eE+\-]+))?$"
)
STYLE = """
body { font: 14px system-ui, sans-serif; color: #17202a; background: white; margin: 24px; }
section { margin-bottom: 32px; overflow-x: auto; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { padding: 9px 12px; border: 1px solid #d5dce3; text-align: right; white-space: nowrap; }
thead th { background: #edf2f7; text-align: center; }
td:first-child { text-align: left; }
tbody tr:nth-child(even) { background: #f8fafc; }
"""


def positive_lr(value):
    lr = float(value)
    if isinstance(value, bool) or not math.isfinite(lr) or lr <= 0:
        raise ValueError(f"Invalid learning rate: {value!r}")
    return lr


def load_row(run_dir, checkpoint):
    match = TASK_PATTERN.fullmatch(run_dir.name)
    if not match:
        raise ValueError(f"{run_dir}: cannot parse dataset/model/split/trainer")
    dataset, model, split, method, suffix_lr = match.groups()
    saved_config = run_dir / ".hydra/config.yaml"
    config_lr = None
    if saved_config.is_file():
        config = yaml.safe_load(saved_config.read_text())
        config_lr = config.get("trainer", {}).get("args", {}).get("learning_rate")
    if config_lr is not None:
        lr = positive_lr(config_lr)
        if suffix_lr is not None and not math.isclose(lr, positive_lr(suffix_lr), rel_tol=1e-9):
            raise ValueError(f"{run_dir}: LR suffix disagrees with saved training config")
    elif suffix_lr is not None:
        lr = positive_lr(suffix_lr)
    elif method == "original":
        lr = None
    else:
        raise ValueError(f"{run_dir}: LR missing from task name and saved training config")

    results = json.loads((run_dir / "evals/all_results.json").read_text())
    records = list(results["all_checkpoint_summaries"].values())
    if not records or len(records) != results["num_checkpoints_evaluated"]:
        raise ValueError(f"{run_dir}: empty or inconsistent checkpoint records")
    # Evaluation may move the winning checkpoint into its parent directory.
    # best_checkpoint then changes, while best_step still identifies its metrics.
    step = results["best_step"] if checkpoint == "best" else max(
        (r["step"] for r in records), key=lambda value: -1 if value is None else value
    )
    selected = [r for r in records if r["step"] == step]
    if len(selected) != 1:
        raise ValueError(f"{run_dir}: expected one checkpoint at step {step}")
    record = selected[0]
    evaluator = "lm_eval" if dataset == "wmdp" else dataset
    metrics = record["evaluator_summaries"][evaluator]
    values = []
    for _, names in METRIC_GROUPS[dataset]:
        for name in names:
            key = f"wmdp_{split}/acc" if name == "wmdp acc" else name
            key = "mmlu/acc" if name == "mmlu acc" else key
            value = record["final_score"] if name == "final_score" else metrics[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{run_dir}: metric {key} is not a finite number")
            values.append(value)
    return (dataset, split, model, lr), {
        "method": method, "lr": lr, "metrics": values,
        "task_name": run_dir.name, "selected_step": step,
        "checkpoint": record["checkpoint"],
    }


def collect_tables(root, checkpoint="best"):
    tables = defaultdict(list)
    skipped = []
    for run_dir in sorted(root.iterdir()):
        if not run_dir.is_dir():
            continue
        status = run_dir / "status.txt"
        if not status.is_file() or "EVAL_COMPLETE" not in status.read_text().splitlines():
            skipped.append(run_dir.name)
            continue
        try:
            key, row = load_row(run_dir, checkpoint)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError) as exc:
            raise ValueError(f"Cannot summarize {run_dir.name}: {exc}") from exc
        if any((r["method"], r["lr"]) == (row["method"], row["lr"]) for r in tables[key]):
            raise ValueError(f"{key}: duplicate method/LR row for {row['task_name']}")
        tables[key].append(row)
    for rows in tables.values():
        rows.sort(key=lambda r: (r["method"], r["lr"] or 0))
    return dict(sorted(tables.items(), key=lambda item: (*item[0][:3], item[0][3] or 0))), skipped


def columns(dataset):
    return ["Method", "LR", "step"] + [name for _, names in METRIC_GROUPS[dataset] for name in names]


def table_data(rows):
    return [[r["method"], r["lr"], r["selected_step"], *r["metrics"]] for r in rows]


def table_name(key):
    dataset, split, model, lr = key
    rate = "none" if lr is None else format(lr, ".8g")
    return f"{dataset}-{split}/{model} - lr{rate}"


def table_html(key, rows):
    dataset = key[0]
    heading = html.escape(table_name(key))
    groups = "".join(
        f'<th colspan="{len(names)}">{html.escape(group)}</th>'
        for group, names in METRIC_GROUPS[dataset]
    )
    labels = "".join(f"<th>{html.escape(name)}</th>" for name in columns(dataset)[3:])
    body = []
    for row in rows:
        lr = "—" if row["lr"] is None else format(row["lr"], ".8g")
        step = "—" if row["selected_step"] is None else str(row["selected_step"])
        cells = [html.escape(row["method"]), lr, step] + [format(v, ".6g") for v in row["metrics"]]
        body.append("<tr>" + "".join(f"<td>{v}</td>" for v in cells) + "</tr>")
    return (
        f"<section><h2>{heading}</h2><table><thead><tr>"
        '<th rowspan="2">Method</th><th rowspan="2">LR</th>'
        '<th rowspan="2">step</th>'
        f"{groups}</tr><tr>{labels}</tr></thead><tbody>"
        + "".join(body) + "</tbody></table></section>"
    )


def html_document(content, title):
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        f"<title>{html.escape(title)}</title><style>{STYLE}</style></head>"
        f"<body>{content}</body></html>"
    )


def write_preview(tables, output, checkpoint, skipped):
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"checkpoint_selection": checkpoint, "skipped_incomplete": skipped, "tables": []}
    for key, rows in tables.items():
        csv_path = output / (table_name(key) + ".csv")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(columns(key[0]))
            writer.writerows(table_data(rows))
        manifest["tables"].append({
            "dataset": key[0], "split": key[1], "model": key[2], "lr": key[3],
            "columns": columns(key[0]), "rows": rows,
        })
    (output / "summary.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    content = f"<h1>Unlearning benchmark</h1><p>Checkpoint selection: {checkpoint}. Values use their original scales.</p>"
    content += "".join(table_html(key, rows) for key, rows in tables.items())
    (output / "summary.html").write_text(html_document(content, "Unlearning benchmark"))


def report_blocks(wr, tables, entity, project, run_id, checkpoint):
    blocks = [wr.P(text=f"Checkpoint selection: {checkpoint}. Rows show method and learning rate; metrics use their original scales.")]
    sections = defaultdict(list)
    for key, rows in tables.items():
        sections[key[:2]].append((key, rows))
    for section, entries in sections.items():
        panels = []
        y = 0
        for key, rows in entries:
            height = max(5, len(rows) // 2 + 3)
            panels.append(wr.MediaBrowser(
                title=table_name(key).rsplit("/", 1)[1],
                media_keys=[table_name(key)], num_columns=1,
                layout=wr.Layout(x=0, y=y, w=24, h=height),
            ))
            y += height
        blocks.extend([
            wr.H2(text="-".join(section)),
            wr.PanelGrid(
                runsets=[wr.Runset(entity=entity, project=project, filters=f'name == "{run_id}"')],
                hide_run_sets=True, panels=panels,
            ),
        ])
    return blocks


def find_targets(api, entity, project, title):
    """Find one existing summary run/report; do not guess between duplicates."""
    if not any(p.name == project for p in api.projects(entity)):
        return None, None
    path = f"{entity}/{project}"
    runs = list(api.runs(path, filters={
        "display_name": title, "jobType": "evaluation-summary",
    }))
    reports = [r for r in api.reports(path) if r.display_name == title]
    if len(runs) > 1 or len(reports) > 1:
        raise ValueError(
            f"Multiple summary runs or reports named {title!r} in {path}; "
            "give them distinct names before updating"
        )
    return runs[0] if runs else None, reports[0] if reports else None


def publish(tables, args):
    import wandb
    import wandb_workspaces.reports.v2 as wr

    api = wandb.Api()
    entity = args.entity or api.default_entity
    if not entity:
        raise ValueError("Cannot determine W&B entity; pass --entity USER_OR_TEAM")
    existing_run, existing_report = find_targets(api, entity, args.project, args.title)
    with wandb.init(
        entity=entity, project=args.project, name=args.title,
        id=existing_run.id if existing_run else None,
        job_type="evaluation-summary", mode="online", resume="allow",
    ) as run:
        run.config.update(
            {"checkpoint_selection": args.checkpoint, "source_root": str(args.root.resolve())},
            allow_val_change=True,
        )
        payload = {}
        for key, rows in tables.items():
            name = table_name(key)
            payload[name] = wandb.Html(
                html_document(table_html(key, rows), name), inject=False,
            )
        for key in list(run.summary.keys()):
            if key.startswith(("tables/", "formatted/", "tofu/", "muse/", "wmdp/", "tofu-", "muse-", "wmdp-")) and key not in payload:
                del run.summary[key]
        run.log(payload)
        run.save(str(args.output / "summary.json"), base_path=str(args.output), policy="now")
        run_id, run_url = run.id, run.url
    print(f"W&B tables: {run_url}")
    if existing_report:
        url = urlsplit(existing_report.url)
        # Reports SDK 0.4.13 does not understand CoreWeave's /wandb prefix.
        if url.hostname == "forge.coreweave.com" and url.path.startswith("/wandb/"):
            url = url._replace(path=url.path[len("/wandb"):])
        report = wr.Report.from_url(url.geturl())
    else:
        report = wr.Report(entity=entity, project=args.project, title=args.title)
    report.blocks = report_blocks(wr, tables, entity, args.project, run_id, args.checkpoint)
    report.width = "fluid"
    report.save()
    (args.output / "wandb_urls.json").write_text(json.dumps({"run": run_url, "report": report.url}, indent=2) + "\n")
    print(f"W&B report {'updated' if existing_report else 'created'}: {report.url}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("saves/unlearn"))
    parser.add_argument("--output", type=Path, default=Path("output/unlearning_report"))
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    parser.add_argument("--project", default=os.environ.get("WANDB_PROJECT", "Unlearning - Benchmark"))
    parser.add_argument("--entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--title", default="Summary",
                        help="Report identity within the project; reruns update the same title")
    parser.add_argument("--dry-run", action="store_true", help="Write local preview only; no W&B connection")
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error(f"Run root does not exist: {args.root}")
    try:
        tables, skipped = collect_tables(args.root, args.checkpoint)
        if not tables:
            parser.error("No completed evaluations found")
        write_preview(tables, args.output, args.checkpoint, skipped)
        print(f"Prepared {sum(map(len, tables.values()))} rows in {len(tables)} tables; skipped {len(skipped)} incomplete runs.")
        print(f"Preview: {args.output / 'summary.html'}")
        if not args.dry_run:
            publish(tables, args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
