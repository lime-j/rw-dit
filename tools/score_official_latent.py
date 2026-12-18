#!/usr/bin/env python3
"""ADM metrics with deterministic IS split shuffling in an isolated runtime."""
import argparse
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
import tensorflow.compat.v1 as tf

# ADM predates NumPy 1.24: this removed alias is exactly the builtin bool.
# Keep upstream untouched and adapt only the isolated evaluator runtime.
if "bool" not in np.__dict__:
    np.bool = np.bool_
tf.disable_eager_execution()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tensorboard", type=Path, required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("official_adm", root / "external/guided-diffusion-official/evaluations/evaluator.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.INCEPTION_V3_PATH = str(args.reference.parent / "classify_image_graph_def.pb")
    config = tf.ConfigProto(allow_soft_placement=True, intra_op_parallelism_threads=24, inter_op_parallelism_threads=2)
    started = time.time()
    with tf.Session(config=config) as session:
        evaluator = module.Evaluator(session)
        evaluator.warmup()
        reference_cache = args.reference.parent / "adm_reference_activations.npz"
        if reference_cache.exists():
            with np.load(reference_cache) as data:
                ref_acts = (data["pool"], data["spatial"])
        else:
            ref_acts = evaluator.read_activations(str(args.reference))
            with reference_cache.with_suffix(".partial").open("wb") as stream:
                np.savez(stream, pool=ref_acts[0], spatial=ref_acts[1])
            reference_cache.with_suffix(".partial").replace(reference_cache)
        ref_stats, ref_spatial = evaluator.read_statistics(str(args.reference), ref_acts)
        sample_acts = evaluator.read_activations(str(args.samples))
        stats, spatial = evaluator.read_statistics(str(args.samples), sample_acts)
        precision, recall = evaluator.compute_prec_recall(ref_acts[0], sample_acts[0])
        # Generated samples can be class-sorted. Shuffle only the IS input so
        # each 5k split spans the full label distribution; keep training RNG intact.
        is_order = np.random.default_rng(0).permutation(len(sample_acts[0]))
        result = dict(fid=float(stats.frechet_distance(ref_stats)), sfid=float(spatial.frechet_distance(ref_spatial)),
                      inception_score=float(evaluator.compute_inception_score(sample_acts[0][is_order])),
                      precision=float(precision), recall=float(recall), elapsed_seconds=time.time() - started)
    metadata = json.loads((args.output / "metadata.json").read_text())
    result.update(metadata)
    result.update(inception_score_protocol="adm-shuffled-splits-v1", inception_score_shuffle_seed=0,
                  inception_score_split_size=5000)
    if not all(np.isfinite(result[key]) for key in ("fid", "sfid", "inception_score", "precision", "recall")):
        raise FloatingPointError("Nonfinite official ADM metric")
    temporary = args.output / "score.partial"
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(args.output / "score.json")
    from tensorboard.summary.writer.event_file_writer import EventFileWriter
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    writer = EventFileWriter(str(args.tensorboard), filename_suffix=".official-adm")
    values = [Summary.Value(tag="EMA/" + key, simple_value=result[key])
              for key in ("fid", "sfid", "inception_score", "precision", "recall")]
    writer.add_event(Event(wall_time=time.time(), step=result["step"], summary=Summary(value=values)))
    writer.flush()
    writer.close()
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
