"""Fetch the Phase 1 pilot subset with ranged reads (only the row groups needed).

Outputs under OUT (default /tmp/pilot/data):
  splits/flickr8k_split.json   image id -> train/val/test (Karpathy split = standard 6000/1000/1000)
  splits/clotho_split.json     dev clip -> train/val/unused (2000/400/1439, seed 0); official eval untouched
  manifest.jsonl               one row per item: id, modality, group, split, source, licence
  images/<id>.jpg, speech/<id>.wav-bytes(.flac/.wav as given), sound/<clip>.<ext>
  captions.jsonl               written captions (Flickr8k + Clotho)
  categories.json              caption noun counts (for hard negatives / held-out categories)
"""
import argparse, collections, csv, hashlib, io, json, os, random, re, sys
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, HfApi

FLICKR = "deep9539/flickr-audio-image"
CAPS = "shivangibithel/Flickr8k"
KARPATHY = "gpantaz/karpathy_split"
CLOTHO = "gijs/clotho"
LIC = {
    "flickr_image": "Flickr8k research-use terms (UIUC); mirror deep9539/flickr-audio-image states none",
    "flickr_caption": "Flickr8k terms (UIUC); mirror shivangibithel/Flickr8k labels apache-2.0 (uploader label, not authoritative)",
    "flickr_speech": "CC BY-SA 4.0 (Flickr Audio Caption Corpus, MIT SLS)",
    "clotho_audio": "per-clip Freesound licence (see Clotho metadata on Zenodo)",
    "clotho_caption": "Tampere University licence (mainly non-commercial, attribution), per Zenodo record",
}
NOUNS = ["dog", "dogs", "man", "woman", "boy", "girl", "child", "children", "people", "person", "water", "snow",
         "ball", "grass", "beach", "bike", "bicycle", "horse", "street", "car", "rain", "bird", "birds", "wind",
         "door", "train", "music", "crowd", "river", "ocean", "waves", "engine", "machine", "rock", "mountain",
         "surfer", "surfboard", "skateboard", "pool", "field", "road", "footsteps", "traffic", "bell", "thunder"]


def revision(repo):
    return HfApi().dataset_info(repo).sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/pilot/data")
    ap.add_argument("--raw", default="/tmp/pilot/raw")  # karpathy json + captions.txt already fetched here
    ap.add_argument("--n_images", type=int, default=100)
    ap.add_argument("--n_clips", type=int, default=100)
    a = ap.parse_args()
    fs = HfFileSystem()
    os.makedirs(a.out + "/splits", exist_ok=True)
    for d in ("images", "speech", "sound"):
        os.makedirs(f"{a.out}/{d}", exist_ok=True)
    revs = {r: revision(r) for r in (FLICKR, CAPS, KARPATHY, CLOTHO)}
    os.makedirs(a.raw, exist_ok=True)
    if not os.path.exists(f"{a.raw}/dataset_flickr8k.json"):
        import zipfile
        from huggingface_hub import hf_hub_download
        z = hf_hub_download(KARPATHY, "caption_datasets.zip", repo_type="dataset", revision=revs[KARPATHY])
        zipfile.ZipFile(z).extract("dataset_flickr8k.json", a.raw)
    if not os.path.exists(f"{a.raw}/captions.txt"):
        from huggingface_hub import hf_hub_download
        import shutil
        shutil.copy(hf_hub_download(CAPS, "captions.txt", repo_type="dataset", revision=revs[CAPS]), f"{a.raw}/captions.txt")

    # ---- Flickr8k split + captions
    kj = json.load(open(f"{a.raw}/dataset_flickr8k.json"))
    fsplit = {i["filename"][:-4]: i["split"] for i in kj["images"]}
    json.dump(fsplit, open(f"{a.out}/splits/flickr8k_split.json", "w"))
    caps = collections.defaultdict(list)
    with open(f"{a.raw}/captions.txt", newline="") as fh:
        rows = csv.reader(fh)
        next(rows)
        for img, cap in rows:
            caps[img[:-4]].append(cap.strip())
    # consistency check vs Karpathy sentences (same 5 captions, same order?)
    same = sum(1 for i in kj["images"][:500] if [s["raw"].strip() for s in i["sentences"]] == caps[i["filename"][:-4]])

    # ---- locate audio rows (id column only)
    afiles = sorted(fs.glob(f"datasets/{FLICKR}/audio/*.parquet"))
    loc = {}
    for f in afiles:
        pf = pq.ParquetFile(fs.open(f))
        for rg in range(pf.metadata.num_row_groups):
            for uid in pf.read_row_group(rg, columns=["id"]).column("id").to_pylist():
                loc[uid] = (f, rg)
    ifiles = sorted(fs.glob(f"datasets/{FLICKR}/images/*.parquet"))
    iloc = {}
    for f in ifiles:
        pf = pq.ParquetFile(fs.open(f))
        for rg in range(pf.metadata.num_row_groups):
            for uid in pf.read_row_group(rg, columns=["id"]).column("id").to_pylist():
                iloc[uid] = (f, rg)
    # candidate train images: all 5 utterances in one audio row group
    cand = collections.defaultdict(list)
    for img, s in fsplit.items():
        if s != "train" or img not in iloc or len(caps[img]) != 5:
            continue
        lo = {loc.get(f"{img}_{n}") for n in range(5)}
        if None in lo or len(lo) != 1:
            continue
        cand[(lo.pop(), iloc[img])].append(img)
    # take the (audio rg, image rg) cells with most candidates until n_images
    chosen = []
    for key, imgs in sorted(cand.items(), key=lambda kv: -len(kv[1])):
        chosen += [(key, i) for i in sorted(imgs)]
        if len(chosen) >= a.n_images:
            break
    chosen = chosen[: a.n_images]
    need_a = collections.defaultdict(set); need_i = collections.defaultdict(set)
    for (arg, irg), img in chosen:
        need_a[arg].update(f"{img}_{n}" for n in range(5)); need_i[irg].add(img)
    man = []; capout = []
    nbytes = 0
    for (f, rg), ids in need_a.items():
        t = pq.ParquetFile(fs.open(f)).read_row_group(rg)
        for uid, au in zip(t.column("id").to_pylist(), t.column("audio").to_pylist()):
            if uid in ids:
                ext = os.path.splitext(au.get("path") or "x.wav")[1] or ".wav"
                open(f"{a.out}/speech/{uid}{ext}", "wb").write(au["bytes"]); nbytes += len(au["bytes"])
                man.append(dict(id=uid, modality="speech", group=uid.rsplit("_", 1)[0], split="train",
                                file=f"speech/{uid}{ext}", caption_index=int(uid.rsplit("_", 1)[1]),
                                source=f"{FLICKR}@{revs[FLICKR]}", licence=LIC["flickr_speech"]))
    for (f, rg), ids in need_i.items():
        t = pq.ParquetFile(fs.open(f)).read_row_group(rg, columns=["id", "image"])
        for uid, im in zip(t.column("id").to_pylist(), t.column("image").to_pylist()):
            if uid in ids:
                open(f"{a.out}/images/{uid}.jpg", "wb").write(im["bytes"]); nbytes += len(im["bytes"])
                man.append(dict(id=uid, modality="image", group=uid, split="train", file=f"images/{uid}.jpg",
                                source=f"{FLICKR}@{revs[FLICKR]}", licence=LIC["flickr_image"]))
                for n, c in enumerate(caps[uid]):
                    capout.append(dict(id=f"{uid}#{n}", text=c))
                    man.append(dict(id=f"{uid}#{n}", modality="text", group=uid, split="train", caption_index=n,
                                    source=f"{CAPS}@{revs[CAPS]}", licence=LIC["flickr_caption"]))

    # ---- Clotho: dev split + pilot clips
    cfiles = sorted(fs.glob(f"datasets/{CLOTHO}/data/train-*.parquet"))
    crow = {}; ccaps = {}
    for f in cfiles:
        pf = pq.ParquetFile(fs.open(f))
        for rg in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(rg, columns=["file_name"] + [f"caption_{k}" for k in range(1, 6)])
            for i, fn in enumerate(t.column("file_name").to_pylist()):
                crow[fn] = (f, rg); ccaps[fn] = [t.column(f"caption_{k}")[i].as_py() for k in range(1, 6)]
    dev = sorted(crow)
    rnd = random.Random(0); order = dev[:]; rnd.shuffle(order)
    csplit = {fn: ("train" if i < 2000 else "val" if i < 2400 else "unused") for i, fn in enumerate(order)}
    json.dump(dict(seed=0, n_dev=len(dev), split=csplit, note="official Clotho eval split untouched"),
              open(f"{a.out}/splits/clotho_split.json", "w"))
    by_rg = collections.defaultdict(list)
    for fn in dev:
        if csplit[fn] == "train":
            by_rg[crow[fn]].append(fn)
    pick = []
    for key, fns in sorted(by_rg.items(), key=lambda kv: -len(kv[1])):
        pick += fns
        if len(pick) >= a.n_clips:
            break
    pick = set(pick[: a.n_clips])
    need_c = collections.defaultdict(set)
    for fn in pick:
        need_c[crow[fn]].add(fn)
    for (f, rg), ids in need_c.items():
        t = pq.ParquetFile(fs.open(f)).read_row_group(rg, columns=["file_name", "audio"])
        for fn, au in zip(t.column("file_name").to_pylist(), t.column("audio").to_pylist()):
            if fn in ids:
                ext = os.path.splitext(au.get("path") or fn)[1] or ".wav"
                cid = os.path.splitext(fn)[0]
                open(f"{a.out}/sound/{cid}{ext}", "wb").write(au["bytes"]); nbytes += len(au["bytes"])
                man.append(dict(id="clotho:" + cid, modality="sound", group="clotho:" + cid, split="train",
                                file=f"sound/{cid}{ext}", source=f"{CLOTHO}@{revs[CLOTHO]}", licence=LIC["clotho_audio"]))
                for n, c in enumerate(ccaps[fn]):
                    capout.append(dict(id=f"clotho:{cid}#{n}", text=c))
                    man.append(dict(id=f"clotho:{cid}#{n}", modality="text", group="clotho:" + cid, split="train",
                                    caption_index=n, source=f"{CLOTHO}@{revs[CLOTHO]}", licence=LIC["clotho_caption"]))

    # ---- caption noun counts over ALL captions (text only, for category choice)
    cnt = {"flickr": collections.Counter(), "clotho": collections.Counter()}
    for img, cs in caps.items():
        words = set(re.findall(r"[a-z]+", " ".join(cs).lower()))
        cnt["flickr"].update(w for w in NOUNS if w in words)
    for fn, cs in ccaps.items():
        words = set(re.findall(r"[a-z]+", " ".join(cs).lower()))
        cnt["clotho"].update(w for w in NOUNS if w in words)
    json.dump({k: dict(v.most_common()) for k, v in cnt.items()}, open(f"{a.out}/categories.json", "w"), indent=1)

    with open(f"{a.out}/manifest.jsonl", "w") as fo:
        for r in man:
            fo.write(json.dumps(r) + "\n")
    with open(f"{a.out}/captions.jsonl", "w") as fo:
        for r in capout:
            fo.write(json.dumps(r) + "\n")
    stats = dict(revisions=revs, n_items=collections.Counter(r["modality"] for r in man),
                 media_bytes=nbytes, captions_txt_matches_karpathy_first500=same,
                 flickr_images_with_all5_audio=sum(1 for img in fsplit if all(f"{img}_{n}" in loc for n in range(5))),
                 audio_rowgroups=len(need_a), image_rowgroups=len(need_i), clotho_rowgroups=len(need_c),
                 n_clotho_dev=len(dev))
    json.dump(stats, open(f"{a.out}/fetch_stats.json", "w"), indent=1, default=str)
    print(json.dumps(stats, indent=1, default=str))


if __name__ == "__main__":
    main()
