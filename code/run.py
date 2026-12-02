"""Build the A bank, predict with native coarse scoring, or compare predictions."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision.ops import box_convert, box_iou, nms

from metrics import METRICS, evaluate, precision10
from upn_adapter import SharedUPN, load_upn


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encode(wrapper, image_path):
    with Image.open(image_path) as raw:
        size = raw.size
        tensors, _ = wrapper.construct_input([raw.convert("RGB")])
    return SharedUPN(wrapper.model, tensors), size


def valid_query(shared):
    return shared.anchors[0].isfinite().all(-1) & ~shared.mask[0]


def support_feature(shared, box, iou):
    values, indices = iou.topk(3)
    if values[0] < .3:
        shapes = shared.shapes.tolist()
        gridwh = box.new_tensor([(w, h) for h, w in shapes])
        side = (box[2:] * gridwh).prod(1).sqrt()
        level = int((side.clamp_min(1e-6) / 4).log2().abs().argmin())
        h, w = shapes[level]
        y, x = torch.meshgrid((torch.arange(h, device=box.device) + .5) / h,
                              (torch.arange(w, device=box.device) + .5) / w, indexing="ij")
        delta = (torch.stack((x, y), -1).reshape(-1, 2) - box[:2]).abs()
        indices = (delta <= box[2:] / 4).all(1).nonzero().flatten()
        if not len(indices):
            indices = delta.square().sum(1).argmin().view(1)
        indices = indices + shared.starts[level]
    return shared.output_memory[0, indices].mean(0).cpu()


def whiten(proto, backgrounds):
    # Match the reference FP32, 8192-token covariance accumulation order.
    chunks = [chunk for batch in backgrounds for chunk in batch.split(8192)]
    similarity = torch.cat([(F.normalize(chunk, dim=-1) @ F.normalize(proto, dim=-1).T).amax(1)
                            for chunk in chunks])
    keep = torch.ones(len(similarity), dtype=torch.bool)
    keep[similarity.topk(int(.1 * len(similarity))).indices] = False
    mean = torch.zeros(proto.shape[1])
    m2 = torch.zeros((len(mean), len(mean)))
    count = offset = 0
    for chunk in chunks:
        values = chunk[keep[offset:offset + len(chunk)]]
        offset += len(chunk)
        size = len(values)
        if size:
            chunk_mean = values.mean(0)
            centered = values - chunk_mean
            delta = chunk_mean - mean
            m2 += centered.T @ centered + torch.outer(delta, delta) * (count * size / (count + size))
            mean += delta * (size / (count + size))
            count += size
    if count < 2:
        raise ValueError("At least two retained background tokens are required")
    cov = m2 / (count - 1)
    cov += .3 * cov.diag().mean() * torch.eye(len(mean))
    return torch.linalg.solve(cov, (proto - mean).T).T


def build_bank(args, wrapper):
    support = read_json(args.support_json)
    by_image = defaultdict(list)
    for index, group in enumerate(support.values()):
        if not group:
            raise ValueError("Every support category must contain a labeled instance")
        for item in group:
            by_image[Path(item["image"]).name].append((index, item["bbox"]))
    features = [[] for _ in support]
    backgrounds = []
    for name, rows in by_image.items():
        shared, size = encode(wrapper, args.support_images / name)
        boxes = torch.tensor([box for _, box in rows], device="cuda") / torch.tensor([*size, *size], device="cuda")
        gt = box_convert(boxes, "xywh", "cxcywh")
        iou = box_iou(box_convert(shared.anchors[0].sigmoid(), "cxcywh", "xyxy"),
                      box_convert(gt, "cxcywh", "xyxy"))
        valid = valid_query(shared)
        iou[~valid] = -1
        backgrounds.append(shared.output_memory[0, valid & (iou.amax(1) < .05)].cpu())
        for i, (label, _) in enumerate(rows):
            features[label].append(support_feature(shared, gt[i], iou[:, i]))
        del shared
        torch.cuda.empty_cache()
    proto = torch.stack([torch.stack(category).mean(0) for category in features])
    weights = whiten(proto, backgrounds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, A=weights.numpy(), categories=np.asarray(list(support)))


def read_predictions(path):
    if not path.exists():
        return {}
    opener = gzip.open if path.suffix == ".gz" else open
    rows = {}
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["image_id"] in rows:
                raise ValueError(f"Duplicate image ID: {row['image_id']}")
            rows[row["image_id"]] = row
    return rows


def predict(args, wrapper):
    data = read_json(args.test_json)
    gt = defaultdict(list)
    for ann in data["annotations"]:
        if not ann.get("iscrowd") and not ann.get("ignore"):
            gt[ann["image_id"]].append(ann["bbox"])
    prompt = None
    if args.mode == "fused":
        with np.load(args.bank, allow_pickle=False) as bank:
            a = torch.from_numpy(bank["A"]).float().cuda()
        coarse = wrapper.model.transformer.coarse_grained_prompt.weight
        if a.ndim != 2 or a.shape[1] != coarse.shape[1] or not a.isfinite().all():
            raise ValueError("Expected a finite [classes, prompt_dim] bank")
        prompt = F.normalize((1 - args.alpha) * F.normalize(coarse, dim=-1)
                             + args.alpha * F.normalize(a, dim=-1), dim=-1)
    done = read_predictions(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    remaining = [row for row in data["images"] if row["id"] not in done]
    with args.output.open("a", encoding="utf-8", newline="\n") as stream:
        for item in remaining[:args.limit]:
            shared, size = encode(wrapper, args.test_images / item["file_name"])
            refs, logits = shared.prompt("coarse")
            if prompt is not None:
                logits = (shared.output_memory @ prompt.T).amax(-1).masked_fill(~valid_query(shared), -torch.inf)
            indices = logits.topk(900, dim=1).indices
            output, _ = shared.decode(refs, indices)
            boxes = box_convert(output["pred_boxes"][0], "cxcywh", "xyxy").cpu()
            boxes *= torch.tensor([*size, *size])
            scores = output["pred_logits"][0, :, 0].sigmoid().cpu()
            target = box_convert(torch.tensor(gt[item["id"]], dtype=torch.float32).reshape(-1, 4), "xywh", "xyxy")
            iou = box_iou(boxes, target)
            keep = nms(boxes, scores, .8)[:100]
            row = dict(image_id=item["id"], raw_hits=int((iou.amax(0) >= .5).sum()),
                       precision10=precision10(iou, keep),
                       boxes=box_convert(boxes[keep], "xyxy", "xywh").tolist(), scores=scores[keep].tolist())
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            stream.flush()
            del shared, output, _
            torch.cuda.empty_cache()


def compare(args):
    source = read_json(args.test_json)
    ids = sorted(row["id"] for row in source["images"])
    matched = defaultdict(int)
    for ann in source["annotations"]:
        if not ann.get("iscrowd") and not ann.get("ignore"):
            matched[ann["image_id"]] += 1
    counts = np.array([matched[i] for i in ids])
    rng = np.random.default_rng(20261123)
    samples = np.vstack([np.arange(len(ids)), rng.integers(len(ids), size=(args.bootstrap, len(ids)))])
    points, runs = [], []
    for path in (args.native, args.fused):
        by_id = read_predictions(path)
        if by_id.keys() != set(ids):
            raise ValueError(f"{path}: prediction IDs differ from the test split")
        point, boot = evaluate(source, by_id, samples, ids, counts)
        points.append(dict(zip(METRICS, point.tolist())))
        runs.append(boot)
    result = {"images": len(ids), "gt_instances": int(counts.sum()), "G0_coarse": points[0],
              "fused_selection_native_score": points[1], "bootstrap_repetitions": args.bootstrap}
    if args.bootstrap:
        diff = 100 * (runs[1] - runs[0])
        ci = np.percentile(diff[1:], [2.5, 97.5], axis=0).T
        result["paired_difference_pp"] = {
            k: {"delta_pp": float(d), "ci95_pp": c.tolist()} for k, d, c in zip(METRICS, diff[0], ci)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build, run, ev = [sub.add_parser(k) for k in ("build-bank", "predict", "compare")]
    for command in (build, run):
        command.add_argument("--upstream", type=Path, required=True)
        command.add_argument("--checkpoint", type=Path, required=True)
    for command in (build, run, ev):
        command.add_argument("--output", type=Path, required=True)
    build.add_argument("--support-json", type=Path, required=True)
    build.add_argument("--support-images", type=Path, required=True)
    for command in (run, ev):
        command.add_argument("--test-json", type=Path, required=True)
    run.add_argument("--test-images", type=Path, required=True)
    run.add_argument("--mode", choices=("native", "fused"), required=True)
    run.add_argument("--bank", type=Path)
    run.add_argument("--alpha", type=float, default=.2)
    run.add_argument("--limit", type=int, help="Maximum new images in this invocation")
    ev.add_argument("--native", type=Path, required=True)
    ev.add_argument("--fused", type=Path, required=True)
    ev.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if args.command == "compare":
        compare(args)
        return
    if args.command == "build-bank" and args.output.suffix != ".npz":
        parser.error("build-bank output must end with .npz")
    if args.command == "predict":
        if args.mode == "fused" and args.bank is None:
            parser.error("fused mode requires --bank")
        if not 0 <= args.alpha <= 1 or (args.limit is not None and args.limit < 1):
            parser.error("expected alpha in [0,1] and a positive limit")
        if args.output.suffix != ".jsonl":
            parser.error("predict output must end with .jsonl")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.inference_mode():
        _, wrapper = load_upn(args.upstream.resolve(), args.checkpoint)
        (build_bank if args.command == "build-bank" else predict)(args, wrapper)


if __name__ == "__main__":
    main()
