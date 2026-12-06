"""Score exported original, teacher and student clips with the Jamendo metrics."""

import argparse
import csv
import os
from pathlib import Path
from statistics import mean

import soundfile as sf
import torch
from tqdm import tqdm

from .score_jamendo import (
    DEFAULT_CLAP, METRICS, SAMPLE_RATE, Metrics, atomic_output, digest, fad_against,
    read_json, record_lock, write_json,
)


COLUMNS = ("clip_id", "original_wav", "teacher_wav", "student_wav")
METHODS = ("teacher", "student")


def load_manifest(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        id_column = "clip_id" if "clip_id" in fields else "id"
        if id_column not in fields or not set(COLUMNS[1:]).issubset(fields):
            raise ValueError(f"Expected clip_id (or id), {', '.join(COLUMNS[1:])} in {path}")
        rows = []
        seen = set()
        for row in reader:
            values = {key: (row[key] or "").strip() for key in COLUMNS[1:]}
            values["clip_id"] = (row[id_column] or "").strip()
            if not all(values.values()):
                raise ValueError(f"Missing clip ID or audio path in {path}, line {reader.line_num}")
            clip_id = values["clip_id"]
            if clip_id in seen:
                raise ValueError(f"Duplicate clip ID {clip_id!r} in {path}, line {reader.line_num}")
            seen.add(clip_id)
            rows.append(values)
    if len(rows) < 2:
        raise ValueError("FAD requires at least two distinct clips")
    return rows


def load_clip(path):
    waveform, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE or waveform.shape != (10 * SAMPLE_RATE, 1):
        raise ValueError(f"Expected exactly ten seconds of 48 kHz mono audio: {path}")
    waveform = torch.from_numpy(waveform.T).unsqueeze(0)
    if not torch.isfinite(waveform).all():
        raise ValueError(f"Non-finite audio: {path}")
    return waveform


def file_identity(path):
    stat = path.stat()
    return (str(path.resolve()), stat.st_ino, stat.st_size, stat.st_mtime_ns)


def record_path(directory, clip_id, paths):
    return directory / f"{digest([clip_id, *(file_identity(path) for path in paths)])}.json"


def score_shard(jobs, clap_weights, shard, shards):
    pending = [job for job in jobs if not job[2].is_file()]
    metrics = None
    with torch.inference_mode():
        for clip_id, paths, record in tqdm(pending, total=len(jobs), initial=len(jobs) - len(pending),
                                          desc=f"Shard {shard}/{shards - 1}", unit="clip"):
            with record_lock(record) as locked:
                if not locked or record.is_file():
                    continue
                if metrics is None:
                    metrics = Metrics(clap_weights, torch.device("cpu"))
                clean = load_clip(paths[0])
                result = dict(clip_id=clip_id, clean_embedding=metrics.embed(clean))
                for method, path in zip(METHODS, paths[1:]):
                    result[method] = metrics.paired(clean, load_clip(path))
                if record_path(record.parent, clip_id, paths) != record:
                    raise RuntimeError(f"Audio files changed while scoring clip {clip_id!r}")
                write_json(record, result)


def report(jobs, output):
    records = [read_json(path) for _, _, path in jobs]
    fad = fad_against([record["clean_embedding"] for record in records])
    summary = []
    details = []
    for method in METHODS:
        clips = [record[method] for record in records]
        row = dict(method=method, clips=len(clips), fad_x100=100 * fad([clip["embedding"] for clip in clips]))
        for metric in METRICS:
            values = [clip[metric] for clip in clips if clip[metric] is not None]
            row[metric] = mean(values) if values else None
            row[f"{metric}_clips"] = len(values)
        summary.append(row)
        details.extend(dict(clip_id=record["clip_id"], method=method, **{key: clip[key] for key in METRICS})
                       for record, clip in zip(records, clips))

    for name, rows in (("summary.csv", summary), ("per_clip.csv", details)):
        with atomic_output(output / name) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Scores saved in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help=f"CSV with clip_id (or id), {', '.join(COLUMNS[1:])}")
    parser.add_argument("--output", type=Path, required=True, help="Shared directory for clip records and reports")
    parser.add_argument("--clap-weights", type=Path, default=DEFAULT_CLAP)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--status", action="store_true", help="Count complete clips across all shards")
    actions.add_argument("--report", action="store_true", help="Aggregate all complete clip records without running CLAP")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Expected 0 <= --shard < --shards")

    rows = load_manifest(args.manifest)
    plan = dict(version=1, manifest=str(args.manifest.resolve()), clips=digest(rows),
                clap=list(file_identity(args.clap_weights)))
    plan_path = args.output / "plan.json"
    if not plan_path.is_file() and not (args.status or args.report):
        try:
            write_json(plan_path, plan, immutable=True)
        except FileExistsError:
            pass  # Another array task initialized the plan.
    if plan_path.is_file() and read_json(plan_path) != plan:
        parser.error("This output directory belongs to a different manifest or CLAP checkpoint")

    jobs = []
    selected = rows if args.status or args.report else rows[args.shard::args.shards]
    for row in selected:
        clip_id = row["clip_id"]
        paths = [args.manifest.parent / Path(row[key]).expanduser() for key in COLUMNS[1:]]
        jobs.append((clip_id, paths, record_path(args.output / "records", clip_id, paths)))

    if not (args.status or args.report):
        score_shard(jobs, args.clap_weights, args.shard, args.shards)
    complete = sum(path.is_file() for _, _, path in jobs)
    print(f"{complete}/{len(jobs)} clips scored")
    if args.status:
        return
    if complete != len(jobs):
        raise SystemExit("Scoring is incomplete. Resubmit the score array using the same output directory.")
    if args.report or args.shards == 1:
        report(jobs, args.output)


if __name__ == "__main__":
    main()
