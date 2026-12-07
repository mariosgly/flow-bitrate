"""Export matched listening examples for the Jamendo results table."""

import argparse
import csv
from itertools import groupby
import os
from pathlib import Path
import random
from shutil import copyfileobj

import soundfile as sf
import torch
from tqdm import tqdm

from .codec import SAMPLE_RATE, FlowCodec, file_hash
from .data import matched_seed
from .postfilter import Postfilter
from .score_audio import file_identity, load_clip, load_manifest
from .score_jamendo import DEFAULT_ROOT, atomic_output, read_json, record_lock, write_json


SCORED_MODELS = {
    "flowdec-75m": ("jamendo-test-flowdec75m-vs-a12-nfe6", "604116caf2cb"),
    "cartesian": ("jamendo-all10-nfe6-v1", "73740ab6f338"),
    "cylindrical": ("jamendo-all10-nfe6-v1", "30f153d226e3"),
    "disk-large": ("jamendo-all10-nfe6-v1", "d5969c127a72"),
    "disk-small": ("jamendo-all10-nfe6-v1", "9892b38dbc54"),
}


def frozen_models(root):
    plans = {name: read_json(root / "plans" / name / "plan.json")
             for name in dict.fromkeys(name for name, _ in SCORED_MODELS.values())}
    baseline = plans["jamendo-all10-nfe6-v1"]
    test_ids = set.intersection(*({str(row["source_id"]) for row in plan["tracks"]} for plan in plans.values()))
    for plan in plans.values():
        if (plan.get("split", "test") != "test" or plan["nfe"] != 6 or plan["solver"] != "midpoint"
                or plan["protocol"]["codebooks"] != 6 or plan["protocol"]["seconds"] != 10
                or plan["manifest_sha256"] != baseline["manifest_sha256"]
                or plan["codec"]["ndac"] != baseline["codec"]["ndac"] or plan["seeds"] != baseline["seeds"]):
            raise ValueError("Expected the original 4.5 kbps, NFE-6 Jamendo test plans with matched noise seeds")
    models = {}
    for label, (plan_name, prefix) in SCORED_MODELS.items():
        matches = [model for model in plans[plan_name]["models"] if model["sha256"].startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {label} checkpoint matching {prefix} in {plan_name}")
        models[label] = matches[0]
    return baseline, test_ids, models


def write_wave(path, waveform):
    with atomic_output(path, mode="w+b") as handle:
        sf.write(handle.name, waveform[0, 0].numpy(), SAMPLE_RATE, format="WAV", subtype="FLOAT")


def prepare_clip(out, row, sources, codec, codebooks):
    original, student = sources
    ndac = out / row["ndac"]
    with record_lock(ndac, blocking=True):
        for source, label in ((original, "original"), (student, "distilled")):
            destination = out / row[label]
            if not destination.is_file():
                load_clip(source)
                with source.open("rb") as audio, atomic_output(destination, mode="w+b") as handle:
                    copyfileobj(audio, handle)
        if not ndac.is_file():
            clean = load_clip(out / row["original"])
            samples = clean.shape[-1]
            _, codes = codec.encode(clean, samples)
            coarse, _ = codec.coarse(codes, codebooks, samples)
            write_wave(ndac, coarse)
    return load_clip(ndac)


def load_decoder(root, baseline, method):
    checkpoint = root / "snapshots" / method["snapshot"]
    if file_hash(checkpoint) != method["sha256"]:
        raise ValueError(f"Checkpoint differs from the scored snapshot: {checkpoint}")
    if method.get("released_flowdec"):
        model = codec = FlowCodec(baseline["codec_dir"], flow_checkpoint=checkpoint).eval()
    else:
        model = Postfilter.load_from_checkpoint(checkpoint, map_location="cpu").eval()
        codec = model.codec
    if (codec.identity["ndac"] != baseline["codec"]["ndac"]
            or (codec is not model and codec.identity != baseline["codec"])):
        raise ValueError(f"Codec assets differ from the scoring plan for {checkpoint}")
    return model, codec


@torch.inference_mode()
def export(args, baseline, models, clips, rows):
    out = args.output
    sources = {track: (original, student) for track, original, student in clips}
    jobs = [(label, row) for label in models for row in rows]
    start = len(jobs) * args.shard // args.shards
    stop = len(jobs) * (args.shard + 1) // args.shards
    assigned = jobs[start:stop]
    required = ("original", "ndac", "distilled")
    pending = [(label, row) for label, row in assigned
               if not all((out / row[key]).is_file() for key in (*required, label))]
    with tqdm(total=len(assigned), initial=len(assigned) - len(pending),
              desc=f"Shard {args.shard + 1}/{args.shards}", unit="clip/model") as progress:
        for label, group in groupby(pending, key=lambda job: job[0]):
            model, codec = load_decoder(args.score_root, baseline, models[label])
            for _, row in group:
                track = row["track_id"]
                progress.set_postfix_str(f"{label} / track {track}")
                coarse = prepare_clip(out, row, sources[track], codec, baseline["protocol"]["codebooks"])
                destination = out / row[label]
                with record_lock(destination, blocking=True):
                    if not destination.is_file():
                        seed = matched_seed("evaluation", track, baseline["seeds"][0])
                        if models[label].get("released_flowdec"):
                            waveform = model.enhance(coarse, seed=seed, steps=3, solver="midpoint", matched_noise=True)
                        else:
                            waveform = model.enhance(coarse, 6, seed, "midpoint")
                        write_wave(destination, waveform)
                progress.update()
            del model, codec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("student_manifest", type=Path, help="CSV with the original and distilled WAVs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0, help="Seed for selecting tracks")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--status", action="store_true", help="Count saved WAVs across all shards")
    actions.add_argument("--report", action="store_true", help="Write clips.csv once all WAVs are present")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    if not 0 <= args.shard < args.shards:
        parser.error("Expected 0 <= --shard < --shards")
    baseline, test_ids, models = frozen_models(args.score_root)
    exports = {row["clip_id"]: row for row in load_manifest(args.student_manifest)}
    eligible = sorted(test_ids.intersection(exports))
    if len(eligible) < args.count:
        parser.error(f"Only {len(eligible)} student clips have track IDs in both test plans")
    selected = random.Random(args.seed).sample(eligible, args.count)

    base = args.student_manifest.parent
    clips = [(track, base / Path(exports[track]["original_wav"]).expanduser(),
              base / Path(exports[track]["student_wav"]).expanduser()) for track in selected]
    labels = ("original", "ndac", *models, "distilled")
    rows = [dict(track_id=track, **{label: f"{index:02d}/{label}.wav" for label in labels})
            for index, track in enumerate(selected, start=1)]
    provenance = dict(
        seed=args.seed, noise_seed=baseline["seeds"][0], nfe=6, codebooks=6,
        manifest_sha256=baseline["manifest_sha256"], ndac=baseline["codec"]["ndac"],
        checkpoints={label: method["sha256"] for label, method in models.items()},
        sources=[[track, list(file_identity(original)), list(file_identity(student))]
                 for track, original, student in clips],
    )
    selection = args.output / "selection.json"
    if not (args.status or args.report) and not selection.exists():
        try:
            write_json(selection, provenance, immutable=True)
        except FileExistsError:
            pass  # Another array task published the selection.
    if selection.exists() and read_json(selection) != provenance:
        parser.error("This output directory contains a different selection or different source files")

    if not (args.status or args.report):
        export(args, baseline, models, clips, rows)

    saved = [sum((args.output / row[label]).is_file() for label in labels) for row in rows]
    complete = saved.count(len(labels))
    print(f"{complete}/{len(rows)} complete tracks, {sum(saved)}/{len(rows) * len(labels)} WAVs saved")
    if args.status:
        return
    if complete != len(rows):
        if args.report or args.shards == 1:
            raise SystemExit("The listening set is incomplete. Resubmit the export using the same output directory.")
        return
    with atomic_output(args.output / "clips.csv") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Exported {len(rows)} matched listening examples to {args.output}")


if __name__ == "__main__":
    main()
