"""Test Super LiDAR Intensity on Shimizu FRONT images with measured geometry."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
import torch

from evaluate_retrieval_topk_pipeline import candidate_manifest

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("nearest", "super")
QUERY_ID = ["pair_id", "q_seg", "q_frame_index"]
FIXED_METRICS = ("strict_hit@10", "soft_t2m_hit@10", "soft_t5m_hit@10")


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def pixel_support(valid, depth):
    distance, (yy, xx) = distance_transform_edt(~valid, return_indices=True)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    count = cv2.filter2D(valid.astype(np.float32), -1, kernel.astype(np.float32))
    near = cv2.erode(np.where(valid, depth, 1.e6).astype(np.float32), kernel)
    far = cv2.dilate(np.where(valid, depth, 0).astype(np.float32), kernel)
    mask = ~valid & (distance <= 6) & (count >= 2) & (far - near <= .25 + .01 * near)
    return mask, yy, xx


def unit_scale(image):
    return cv2.normalize(image, None, 0., 1., cv2.NORM_MINMAX, cv2.CV_32F)


def predict(model, intensity, depth, valid):
    size = (480, 240)
    weight = cv2.resize(valid.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    channels = []
    for values in (intensity, depth):
        sums = cv2.resize(np.where(valid, values, 0.).astype(np.float32), size,
                          interpolation=cv2.INTER_AREA)
        pooled = np.divide(sums, weight, out=np.zeros_like(sums), where=weight > 0)
        channels.append(unit_scale(pooled))
    with torch.inference_mode():
        output, _ = model(torch.from_numpy(np.stack(channels)[None]).cuda())
    if tuple(output.shape) != (1, 2, 240, 480):
        raise ValueError(f"Unexpected virtual-camera output shape {tuple(output.shape)}")
    prediction = cv2.resize(output[0, 0].cpu().numpy(), intensity.shape[::-1],
                            interpolation=cv2.INTER_LINEAR)
    if not np.isfinite(prediction).all():
        raise ValueError("Super returned nonfinite intensities")
    return prediction


def map_to_display(prediction, image, valid):
    quantiles = np.linspace(0, 1, 101)
    source = np.quantile(prediction[valid], quantiles)
    target = np.quantile(image[valid], quantiles)
    distinct = np.r_[True, np.diff(source) > 0]
    return np.rint(np.interp(prediction, source[distinct], target[distinct])).astype(np.uint8)


def run_config(args):
    return dict(source=str(args.source), maps=str(args.maps), queries=args.queries,
                weights=str(args.weights), weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                renderer="published virtual-camera TorchScript; dense intensity before compensation",
                support_radius_px=6, min_support_pixels=2, depth_limits=[.25, .01],
                maximum_anchors=args.limit, retrieval_template=str(args.retrieval_template))


def prepare(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to load the published virtual-camera checkpoint")
    prefix = "" if args.queries == 374 else "A_"
    db = pd.read_parquet(args.source / f"{prefix}db.parquet")
    pairs = pd.read_parquet(args.source / f"{prefix}pairs.parquet")
    if len(pairs) != args.queries or not db.anchor_png.is_unique:
        raise ValueError("Unexpected validation/evaluation identities")
    args.out.mkdir(parents=True, exist_ok=True)
    protocol = args.out / "protocol.json"
    config = run_config(args)
    if protocol.exists() and read_json(protocol) != config:
        raise ValueError("Use a fresh output path when the protocol changes")
    write_json(protocol, config)
    model = torch.jit.load(str(args.weights), map_location="cuda").eval()
    results = []
    for (_, _), group in db.groupby(["db_subset", "db_seg"], sort=False):
        example = group.iloc[0]
        with np.load(args.maps / example.db_subset / example.db_seg / "map_static.npz", allow_pickle=False) as archive:
            intensities = archive["intensity"].reshape(-1)
        for index, row in group.iterrows():
            if args.limit and len(results) >= args.limit:
                break
            ps = Path(row.anchor_png)
            dests = {name: args.out / name / "anchors" / f"{index:04d}.png" for name in METHODS}
            done = args.out / "stats" / f"{index:04d}.json"
            if done.is_file() and all(path.is_file() for path in dests.values()):
                results.append(read_json(done))
                continue
            image = cv2.imread(str(ps), cv2.IMREAD_GRAYSCALE)
            with np.load(ps.with_name("anchor_index.npz"), allow_pickle=False) as archive:
                ids, depths = archive["point_index"], archive["depth"]
            valid = (ids >= 0) & np.isfinite(depths) & (depths > 0)
            if image is None or image.shape != valid.shape or not valid.any() or ids[valid].max() >= len(intensities):
                raise ValueError(f"Image/index/map mismatch for {ps}")
            profile = read_json(ps.with_name("anchor.json"))["render_profile"]
            raw = np.zeros_like(depths, dtype=np.float32)
            raw[valid] = np.clip(intensities[ids[valid]] / (profile["intensity_up_val"] + 1e-6), 0., 1.)
            fill, yy, xx = pixel_support(valid, depths)
            super_image = map_to_display(predict(model, raw, depths, valid), image, valid)
            result = dict(db_index=int(index), anchor_png=str(ps), selected_pixels=int(fill.sum()))
            for name, values in (("nearest", image[yy, xx]), ("super", super_image)):
                dest = dests[name]
                dest.parent.mkdir(parents=True, exist_ok=True)
                final = np.where(fill, values, image)
                np.testing.assert_array_equal(final[valid], image[valid])
                if not cv2.imwrite(str(dest), final):
                    raise OSError(dest)
                result[name] = str(dest)
                result[f"{name}_changed_pixels"] = int((final != image).sum())
            done.parent.mkdir(exist_ok=True)
            write_json(done, result)
            results.append(result)
            if len(results) % 25 == 0 or args.limit:
                print(f"Prepared {len(results)}/{args.limit or len(db)} anchors", flush=True)

    report = pd.DataFrame(results)
    report.to_csv(args.out / "pixel_counts.csv", index=False)
    if len(report) != len(db):
        return
    paths = report.set_index("anchor_png", verify_integrity=True)
    for name in METHODS:
        for table, stem in ((db, "db"), (pairs, "pairs")):
            updated = table.anchor_png.map(paths[name])
            if updated.isna().any():
                raise ValueError(f"Unknown anchor in {stem}")
            table.assign(anchor_png=updated).to_parquet(args.out / name / f"{stem}.parquet", index=False)


def retrieve(args):
    data = read_json(args.out / "protocol.json")
    for name in METHODS:
        dest = args.out / name
        stage = dest / "retrieval"
        stage.mkdir(exist_ok=True)
        template = read_json(Path(data["retrieval_template"]))
        for flag, value in (("--db", dest / "db.parquet"), ("--pairs", dest / "pairs.parquet"),
                            ("--out_dir", stage), ("--name", name)):
            template[template.index(flag) + 1] = str(value)
        write_json(stage / "command.json", template)
        if not all((stage / f"{name}_{suffix}").is_file()
                   for suffix in ("topk_top50.jsonl", "per_query.csv", "metrics.json")):
            subprocess.run(template, check=True)
    datafiles = dict(observed16=args.baseline_retrieval,
                     **{name: args.out / name / "retrieval" / f"{name}_per_query.csv" for name in METHODS})
    records = []
    baseline = None
    for name, path in datafiles.items():
        table = pd.read_csv(path)
        identity = table[["pair_id", "q_cam_png", "gt_index_db"]]
        if len(table) != data["queries"] or (baseline is not None and not baseline.equals(identity)):
            raise ValueError(f"Retrieval query identity mismatch: {name}")
        baseline = identity
        for metric in FIXED_METRICS:
            hits = table[metric].astype(str).str.lower().isin(("true", "1")).sum()
            records.append(dict(condition=name, metric=metric, hits=hits, queries=len(table)))
    pd.DataFrame(records).to_csv(args.out / "retrieval_comparison.csv", index=False)


def dense(args):
    config = read_json(args.out / "protocol.json")
    paths = pd.read_csv(args.out / "pixel_counts.csv").set_index("anchor_png", verify_integrity=True)
    if args.mode == "fixed":
        baseline = pd.read_csv(args.baseline_top10)
    for name in METHODS:
        output = args.out / name / args.mode
        output.mkdir(exist_ok=True)
        if args.mode == "fixed":
            images = baseline.anchor_png.map(paths[name])
            if images.isna().any():
                raise ValueError("Saved Top-10 contains an unknown anchor")
            table = baseline.assign(anchor_png=images)
        else:
            ranks = args.out / name / "retrieval" / f"{name}_topk_top50.jsonl"
            original_paths = {new: old for old, new in paths[name].items()}
            records = [json.loads(line) for line in ranks.read_text().splitlines() if line.strip()]
            for query in records:
                for candidate in query["topk"][:10]:
                    candidate["anchor_png"] = original_paths[candidate["anchor_png"]]
            resolved = output / "ranks_with_measured_geometry.jsonl"
            resolved.write_text("".join(json.dumps(record) + "\n" for record in records))
            _, _, rows = candidate_manifest(resolved, 10, config["queries"])
            table = pd.DataFrame(rows)
            table["anchor_png"] = table.anchor_png.map(paths[name])
        manifest = output / "top10.csv"
        if manifest.is_file() and manifest.read_text() != table.to_csv(index=False):
            raise ValueError(f"Existing manifest differs: {manifest}")
        table.to_csv(manifest, index=False)
        if args.prepare_only:
            continue
        evaluated = output / "all507" / "all"
        per_query = evaluated / "all507_pnp" / "integrated_per_query.csv"
        if not per_query.is_file():
            subprocess.run([str(ROOT / ".venv_tulip/bin/python"), "-u",
                            str(Path(__file__).with_name("audit_priority_pnp_sources.py")),
                            "--manifest", str(manifest), "--output", str(output),
                            "--scope", "all507", "--all-only", "--expected-queries", str(config["queries"])],
                           check=True)
        if config["queries"] == 507:
            subprocess.run([str(ROOT / ".venv_waymo/bin/python"),
                            str(Path(__file__).with_name("audit_near_tie_pose_selection.py")),
                            "--root", str(evaluated), "--margin", ".15", "--radius-m", "1",
                            "--output", str(output / "near_tie.csv")], check=True)


def summarize(args):
    folder = Path("all507/all/all507_pnp/integrated_per_query.csv")
    reference = pd.read_csv(args.baseline_dense).set_index(QUERY_ID, verify_integrity=True)
    rows = []
    for name in ("observed16", *METHODS):
        table = reference if name == "observed16" else pd.read_csv(
            args.out / name / args.mode / folder).set_index(QUERY_ID, verify_integrity=True)
        if set(table.index) != set(reference.index):
            raise ValueError(f"XY evaluation query identities differ: {name}")
        table = table.reindex(reference.index)
        for threshold in (1, 2):
            field = f"success_xy_{threshold}m"
            hit = table[field].astype(str).str.lower().isin(("true", "1"))
            prior = reference[field].astype(str).str.lower().isin(("true", "1"))
            rows.append(dict(condition=name, threshold_m=threshold, queries=len(table),
                             hits=int(hit.sum()), gained=int((hit & ~prior).sum()),
                             lost=int((~hit & prior).sum())))
    pd.DataFrame(rows).to_csv(args.out / f"xy_{args.mode}_comparison.csv", index=False)
    if len(reference) == 507:
        report_507(args, rows)


def report_507(args, main_rows):
    if not args.reference_507:
        raise ValueError("507-query reporting requires the saved fixed selection references")
    sources = pd.read_csv(args.reference_507 / "vote_comparison.csv")
    sources = sources.loc[sources.scope == "all"].set_index("condition")
    original = pd.read_csv(args.reference_507 / "comparison.csv").set_index("condition")
    rows = []
    for name in ("observed16", "plane_depth_only"):
        for selector, table in (("inlier_count", original), ("near_tie", sources)):
            for threshold in (1, 2):
                rows.append(dict(condition=name, selector=selector, threshold_m=threshold,
                                 queries=507, hits=int(table.loc[name, f"xy_{threshold}m"])))
    for row in main_rows:
        if row["condition"] != "observed16":
            rows.append({key: row[key] for key in ("condition", "threshold_m", "queries", "hits")}
                         | {"selector": "inlier_count"})
    for name in METHODS:
        vote = pd.read_csv(args.out / name / args.mode / "near_tie.csv")
        if len(vote) != 507 or not vote.query_index.is_unique:
            raise ValueError(f"Invalid 507-query voting result: {name}")
        for threshold in (1, 2):
            hit = vote[f"vote_hit_{threshold}m"].astype(str).str.lower().isin(("true", "1"))
            rows.append(dict(condition=name, selector="near_tie", threshold_m=threshold,
                             queries=len(vote), hits=int(hit.sum())))
    pd.DataFrame(rows).to_csv(args.out / f"xy_{args.mode}_507_with_references.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "retrieve", "dense", "summarize"))
    parser.add_argument("--out", required=True, type=lambda p: Path(p).resolve())
    for flag in ("source", "maps", "weights", "retrieval-template", "baseline-retrieval", "baseline-top10",
                 "baseline-dense", "reference-507"):
        parser.add_argument(f"--{flag}", type=lambda p: Path(p).resolve())
    parser.add_argument("--queries", type=int, choices=(374, 507))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--mode", choices=("fixed", "retrieved"), default="fixed")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    required = {"prepare": ("source", "maps", "weights", "queries", "retrieval_template"),
                "retrieve": ("baseline_retrieval",),
                "dense": ("baseline_top10",) if args.mode == "fixed" else (),
                "summarize": ("baseline_dense",)}[args.stage]
    for flag in required:
        if not getattr(args, flag):
            parser.error(f"{args.stage} requires --{flag.replace('_', '-')}")
    cv2.setNumThreads(1)
    {"prepare": prepare, "retrieve": retrieve, "dense": dense, "summarize": summarize}[args.stage](args)


if __name__ == "__main__":
    main()
