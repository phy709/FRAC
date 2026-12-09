import argparse, hashlib, json
from pathlib import Path
from collections import Counter
from frac.stage1.data import COUNTS, atomic_json


def link_to(source, dest):
    source = source.resolve(strict=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink():
        if dest.resolve() != source:
            raise ValueError(f"Wrong link: {dest}")
    elif dest.exists():
        raise FileExistsError(dest)
    else:
        dest.symlink_to(source)


def drseg(root, out):
    for split, count in COUNTS["DRSeg"].items():
        suffix = "val" if split == "validation" else split
        entries = json.loads((root / "label" / f"DRSeg_{suffix}.json").read_text())
        rows = []; sft = []
        for x in entries:
            questions = x["questions"]; anns = x["ann_list"]; answers = x.get("answers", []); types = x["reasoning_types"]
            assert len(questions) == len(anns) == len(types)
            image = (root / ("DR" + suffix) / (str(x["id"]) + ".jpg")).resolve(strict=True)
            for ix, (q, ann) in enumerate(zip(questions, anns)):
                rid = f'{x["id"]}_{ix}'
                polys = [[float(v) for v in raw] for raw in ann["segmentation"] if len(raw) >= 6]
                assert polys
                q = str(q).strip(); reasoning = str(types[ix]).lower()
                rows.append(dict(dataset="DRSeg", split=split, id=rid, image=str(image), width=int(x["width"]), height=int(x["height"]), query=q, label=ann.get("category_name", ""), reasoning_type=reasoning, polygons=[list(zip(poly[::2], poly[1::2])) for poly in polys]))
                if split == "train":
                    assert len(questions) == 1 and len(answers) == 1
                    link = hashlib.sha1(str(image).encode()).hexdigest()[:12] + "_" + image.name
                    link_to(image, out / "sft/images" / link)
                    sft.append(dict(image=link, mask=[polys], text=[q], answer=[answers[ix]], record_id=rid, reasoning_type=reasoning))
        assert len(rows) == count == len({r["id"] for r in rows})
        atomic_json(out / (split + ".json"), rows)
        if split == "train":
            atomic_json(out / "sft/annotations.json", sft)
        print("PREPARED", "DRSeg", split, count)


def rislad(root, rle_root, out):
    samples = json.loads((root / "samples.json").read_text())["samples"]
    refs = {}; counts = Counter(); image_splits = {}
    for x in samples:
        assert len(x["tags"]) == 1
        split = x["tags"][0]; split = "validation" if split == "val" else split
        image = (root / x["filepath"]).resolve(strict=True)
        assert image_splits.setdefault(image.name, split) == split
        for det in x["ground_truth"]["detections"]:
            rid = str(det["ref_id"]); assert rid not in refs
            refs[rid] = (split, image, str(det["referring_expression"]).strip(), str(det["label"]))
            counts[split] += 1
    assert dict(counts) == COUNTS["RIS-LAD"]
    from pycocotools import mask as mask_utils
    for split, count in COUNTS["RIS-LAD"].items():
        suffix = "val" if split == "validation" else split
        coco = json.loads((rle_root / f"sam3i_{suffix}.json").read_text())
        images = {str(x["id"]): x for x in coco["images"]}; rows = []; sft = []
        for a in coco["annotations"]:
            rid = str(a["ref_id"]); sp, image, q, label = refs[rid]
            im = images[str(a["image_id"])]
            assert sp == split and Path(im["file_name"]).name == image.name
            assert q == str(a["referring_expression"]).strip() and label == str(a["label"])
            rle = a["segmentation"]; assert isinstance(rle["counts"], str) and rle["size"] == [int(im["height"]), int(im["width"])]
            rows.append(dict(dataset="RIS-LAD", split=split, id=rid, image=str(image), width=int(im["width"]), height=int(im["height"]), query=q, label=label, rle=rle))
            if split == "train":
                link_to(image, out / "sft/images" / image.name)
                area = float(mask_utils.area({"size": rle["size"], "counts": rle["counts"].encode("ascii")}))
                sft.append(dict(image=image.name, mask=[rle], text=[q], ref_id=int(rid), label=label, area=area))
        if split != "train":
            rows.sort(key=lambda x: int(x["id"]))
        assert len(rows) == count == len({r["id"] for r in rows})
        atomic_json(out / (split + ".json"), rows)
        if split == "train":
            atomic_json(out / "sft/annotations.json", sft)
        print("PREPARED", "RIS-LAD", split, count)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=tuple(COUNTS), required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--rle-root", type=Path)
    p.add_argument("--output", type=Path, default=Path("data"))
    a = p.parse_args(); out = a.output.resolve() / a.dataset
    if a.dataset == "DRSeg":
        drseg(a.root.resolve(), out)
    else:
        if a.rle_root is None:
            p.error("--rle-root required for RIS-LAD")
        rislad(a.root.resolve(), a.rle_root.resolve(), out)


if __name__ == "__main__":
    main()
