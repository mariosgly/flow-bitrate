"""Score exported original, teacher and student clips with the Jamendo metrics."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import soundfile as sf
import torch
from tqdm import tqdm

from .score_jamendo import DEFAULT_CLAP, METRICS, SAMPLE_RATE, Metrics, atomic_output, fad_against


COLUMNS = ("clip_id", "original_wav", "teacher_wav", "student_wav")
METHODS = ("teacher", "student")


def load_manifest(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not set(COLUMNS).issubset(reader.fieldnames or ()):
            raise ValueError(f"Expected columns {', '.join(COLUMNS)} in {path}")
        rows = []
        seen = set()
        for row in reader:
            values = {key: (row[key] or "").strip() for key in COLUMNS}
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help=f"CSV with columns {', '.join(COLUMNS)}")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for summary.csv and per_clip.csv")
    parser.add_argument("--clap-weights", type=Path, default=DEFAULT_CLAP)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    metrics = Metrics(args.clap_weights, torch.device(args.device))
    clean_embeddings = []
    embeddings = {method: [] for method in METHODS}
    details = {method: [] for method in METHODS}
    base = args.manifest.parent
    with torch.inference_mode():
        for row in tqdm(rows, unit="clip"):
            clean = load_clip(base / Path(row["original_wav"]).expanduser())
            clean_embeddings.append(metrics.embed(clean))
            for method in METHODS:
                output = load_clip(base / Path(row[f"{method}_wav"]).expanduser())
                result = metrics.paired(clean, output)
                embeddings[method].append(result.pop("embedding"))
                details[method].append(dict(clip_id=row["clip_id"], method=method, **result))

    fad = fad_against(clean_embeddings)
    summary = []
    for method in METHODS:
        row = dict(method=method, clips=len(rows), fad_x100=100 * fad(embeddings[method]))
        for metric in METRICS:
            values = [clip[metric] for clip in details[method] if clip[metric] is not None]
            row[metric] = mean(values) if values else None
            row[f"{metric}_clips"] = len(values)
        summary.append(row)

    for name, records in (("summary.csv", summary), ("per_clip.csv", details["teacher"] + details["student"])):
        with atomic_output(args.output / name) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(f"Scores saved in {args.output}")


if __name__ == "__main__":
    main()
