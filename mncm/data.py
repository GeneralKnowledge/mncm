"""Phase 1a data: fetch media from the HF parquet mirrors, build splits and the manifest (spec v2.2 §4.4).

--mode full   : every Flickr8k image with audio, all captions and recordings; Clotho 2,000 dev (train),
                official validation (model selection), official evaluation (final test).
--mode smoke  : a tiny subset drawn ONLY from training groups, with pseudo val/test roles, for end-to-end
                pipeline tests. It never reads the official validation or evaluation sets.

Outputs under OUT:
  manifest.jsonl  one row per item: id, modality, group, split, ood, held_out, categories, primary, file,
                  caption_index, source (repo@revision), licence
  captions.jsonl  id, text
  groups.json     group -> split, ood, held_out, categories
  images/ speech/ sound/   media files as stored in the mirrors
  data_report.json         counts, revisions, integrity checks
"""
import argparse, collections, csv, json, os, random, sys, zipfile

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from categories import held_out, semantic  # noqa: E402

FLICKR = "deep9539/flickr-audio-image"
CAPS = "shivangibithel/Flickr8k"
KARPATHY = "gpantaz/karpathy_split"
CLOTHO = "gijs/clotho"
# mirror split name -> official Clotho split name
CLOTHO_SPLITS = {"train": "development", "validation": "validation", "test": "evaluation"}


def clotho_gid(msplit, fn):
    return f"clotho:{CLOTHO_SPLITS[msplit]}/{os.path.splitext(fn)[0]}"
LIC = {
    "flickr_image": "Flickr8k research-use terms (UIUC); mirror states none",
    "flickr_caption": "Flickr8k terms (UIUC); mirror label apache-2.0 is the uploader's, not authoritative",
    "flickr_speech": "CC BY-SA 4.0 (Flickr Audio Caption Corpus, MIT SLS)",
    "clotho_audio": "per-recording Freesound licence (Clotho metadata, Zenodo record 4783391)",
    "clotho_caption": "Tampere University licence (mainly non-commercial, attribution), Zenodo record 4783391",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["full", "smoke"], default="smoke")
    ap.add_argument("--smoke_groups", type=int, default=60, help="per dataset and per role in smoke mode")
    a = ap.parse_args()
    fs, api = HfFileSystem(), HfApi()
    rev = {r: api.dataset_info(r).sha for r in (FLICKR, CAPS, KARPATHY, CLOTHO)}
    for d in ("images", "speech", "sound", "raw"):
        os.makedirs(f"{a.out}/{d}", exist_ok=True)
    report = dict(mode=a.mode, revisions=rev, checks={})

    # ---------- Flickr8k text side
    z = hf_hub_download(KARPATHY, "caption_datasets.zip", repo_type="dataset", revision=rev[KARPATHY])
    kj = json.loads(zipfile.ZipFile(z).read("dataset_flickr8k.json"))
    ksplit = {i["filename"][:-4]: i["split"] for i in kj["images"]}
    kcaps = {i["filename"][:-4]: [s["raw"].strip() for s in i["sentences"]] for i in kj["images"]}
    caps = collections.defaultdict(list)
    with open(hf_hub_download(CAPS, "captions.txt", repo_type="dataset", revision=rev[CAPS]), newline="") as fh:
        rows = csv.reader(fh)
        next(rows)
        for img, cap in rows:
            caps[img[:-4]].append(cap.strip())
    report["checks"]["flickr_captions_match_karpathy"] = sum(caps[k] == v for k, v in kcaps.items())
    report["checks"]["flickr_images_in_karpathy"] = len(kcaps)

    # ---------- locate Flickr audio + image rows (id column only)
    def index(pattern):
        loc = {}
        for f in sorted(fs.glob(pattern)):
            pf = pq.ParquetFile(fs.open(f))
            for rg in range(pf.metadata.num_row_groups):
                for uid in pf.read_row_group(rg, columns=["id"]).column("id").to_pylist():
                    loc[uid] = (f, rg)
        return loc

    aloc = index(f"datasets/{FLICKR}/audio/*.parquet")
    iloc = index(f"datasets/{FLICKR}/images/*.parquet")
    with_audio = [g for g in ksplit if g in iloc and all(f"{g}_{n}" in aloc for n in range(5)) and len(caps[g]) == 5]
    report["checks"]["flickr_groups_with_image_5caps_5audio"] = len(with_audio)

    # ---------- Clotho index (file names + captions only)
    cl = {}
    for msplit in CLOTHO_SPLITS:
        for f in sorted(fs.glob(f"datasets/{CLOTHO}/data/{msplit}-*.parquet")):
            pf = pq.ParquetFile(fs.open(f))
            for rg in range(pf.metadata.num_row_groups):
                t = pf.read_row_group(rg, columns=["file_name"] + [f"caption_{k}" for k in range(1, 6)])
                for i, fn in enumerate(t.column("file_name").to_pylist()):
                    cl[(msplit, fn)] = dict(loc=(f, rg), caps=[t.column(f"caption_{k}")[i].as_py() for k in range(1, 6)])
    report["checks"]["clotho_counts"] = dict(collections.Counter(k[0] for k in cl))

    # ---------- groups and splits
    groups = {}
    for g in with_audio:
        groups[g] = dict(dataset="flickr8k", split=ksplit[g], caps=caps[g])
    dev = sorted(fn for (s, fn) in cl if s == "train")
    order = dev[:]
    random.Random(0).shuffle(order)
    dev_split = {fn: ("train" if i < 2000 else "unused") for i, fn in enumerate(order)}
    # Clotho reuses 4 file names across official splits for different recordings, so the group id
    # carries the official split: clotho:<split>/<stem>
    stems = collections.defaultdict(list)
    for (msplit, fn) in cl:
        stems[os.path.splitext(fn)[0]].append(CLOTHO_SPLITS[msplit])
    report["checks"]["clotho_names_reused_across_splits"] = {k: v for k, v in sorted(stems.items()) if len(v) > 1}
    for (msplit, fn), v in cl.items():
        sp = dev_split[fn] if msplit == "train" else ("val" if msplit == "validation" else "test")
        groups[clotho_gid(msplit, fn)] = dict(dataset="clotho", split=sp, caps=v["caps"], fn=fn, msplit=msplit)
    for g, v in groups.items():
        v["held_out"] = held_out(v["caps"])
        v["ood"] = bool(v["held_out"])
        v["categories"] = semantic(v["caps"])
        v["primary"] = v["categories"][0] if v["categories"] else "other"

    if a.mode == "smoke":  # only training groups, assigned pseudo roles; official val/test never read
        rnd = random.Random(1)
        keep = {}
        for ds in ("flickr8k", "clotho"):
            tr = sorted(g for g, v in groups.items() if v["dataset"] == ds and v["split"] == "train" and not v["ood"])
            od = sorted(g for g, v in groups.items() if v["dataset"] == ds and v["split"] == "train" and v["ood"])
            rnd.shuffle(tr); rnd.shuffle(od)
            n = a.smoke_groups
            for i, g in enumerate(tr[: 3 * n]):
                keep[g] = dict(groups[g], split=["train", "val", "test"][i // n], pseudo_split=True)
            for g in od[: n // 2]:
                keep[g] = dict(groups[g], split="train", pseudo_split=True)
        groups = keep
    else:
        groups = {g: v for g, v in groups.items() if v["split"] != "unused"}

    # ---------- fetch media
    man, capout, nbytes = [], [], 0

    def add_text(g, v, src, lic):
        for n, c in enumerate(v["caps"]):
            capout.append(dict(id=f"{g}#{n}", text=c))
            man.append(dict(id=f"{g}#{n}", modality="text", group=g, caption_index=n, source=src, licence=lic))

    need_a, need_i, need_c = (collections.defaultdict(set) for _ in range(3))
    for g, v in groups.items():
        if v["dataset"] == "flickr8k":
            need_i[iloc[g]].add(g)
            for n in range(5):
                need_a[aloc[f"{g}_{n}"]].add(f"{g}_{n}")
        else:
            need_c[cl[(v["msplit"], v["fn"])]["loc"]].add((v["msplit"], v["fn"]))
    # Flickr media from an earlier completed run in the same --out are reused (they do not depend on
    # the Clotho grouping); a row group is fetched again unless every file it should give is on disk.
    def existing(sub):
        by = collections.defaultdict(list)
        for x in os.listdir(f"{a.out}/{sub}"):
            by[os.path.splitext(x)[0]].append(os.path.splitext(x)[1])
        return {k: v[0] for k, v in by.items() if len(v) == 1}
    have_speech, reused = existing("speech"), 0
    for (f, rg), ids in sorted(need_a.items()):
        if all(u in have_speech for u in ids):
            rows = [(u, have_speech[u], None) for u in sorted(ids)]
            reused += len(rows)
        else:
            t = pq.ParquetFile(fs.open(f)).read_row_group(rg)
            rows = [(u, os.path.splitext(au.get("path") or "x.wav")[1] or ".wav", au["bytes"])
                    for u, au in zip(t.column("id").to_pylist(), t.column("audio").to_pylist()) if u in ids]
        for uid, ext, data in rows:
            if data is not None:
                open(f"{a.out}/speech/{uid}{ext}", "wb").write(data)
            nbytes += os.path.getsize(f"{a.out}/speech/{uid}{ext}")
            g = uid.rsplit("_", 1)[0]
            man.append(dict(id=uid, modality="speech", group=g, caption_index=int(uid.rsplit("_", 1)[1]),
                            file=f"speech/{uid}{ext}", source=f"{FLICKR}@{rev[FLICKR]}", licence=LIC["flickr_speech"]))
    for (f, rg), ids in sorted(need_i.items()):
        if all(os.path.isfile(f"{a.out}/images/{u}.jpg") for u in ids):
            rows = [(u, None) for u in sorted(ids)]
            reused += len(rows)
        else:
            t = pq.ParquetFile(fs.open(f)).read_row_group(rg, columns=["id", "image"])
            rows = [(u, im["bytes"]) for u, im in zip(t.column("id").to_pylist(), t.column("image").to_pylist()) if u in ids]
        for uid, data in rows:
            if data is not None:
                open(f"{a.out}/images/{uid}.jpg", "wb").write(data)
            nbytes += os.path.getsize(f"{a.out}/images/{uid}.jpg")
            man.append(dict(id=uid, modality="image", group=uid, file=f"images/{uid}.jpg",
                            source=f"{FLICKR}@{rev[FLICKR]}", licence=LIC["flickr_image"]))
            add_text(uid, groups[uid], f"{CAPS}@{rev[CAPS]}", LIC["flickr_caption"])
    for (f, rg), wanted in sorted(need_c.items()):
        t = pq.ParquetFile(fs.open(f)).read_row_group(rg, columns=["file_name", "audio"])
        fns = {fn: ms for ms, fn in wanted}  # one parquet file holds one mirror split
        for fn, au in zip(t.column("file_name").to_pylist(), t.column("audio").to_pylist()):
            if fn in fns:
                g = clotho_gid(fns[fn], fn)
                safe = g.split(":", 1)[1].replace("/", "__")
                ext = os.path.splitext(au.get("path") or fn)[1] or ".wav"
                open(f"{a.out}/sound/{safe}{ext}", "wb").write(au["bytes"])
                nbytes += len(au["bytes"])
                man.append(dict(id=g, modality="sound", group=g, file=f"sound/{safe}{ext}",
                                official_split=CLOTHO_SPLITS[groups[g]["msplit"]], file_name=fn,
                                source=f"{CLOTHO}@{rev[CLOTHO]}", licence=LIC["clotho_audio"]))
                add_text(g, groups[g], f"{CLOTHO}@{rev[CLOTHO]}", LIC["clotho_caption"])
    for r in man:
        v = groups[r["group"]]
        r.update(split=v["split"], ood=v["ood"], held_out=v["held_out"], categories=v["categories"],
                 primary=v["primary"], dataset=v["dataset"])

    # ---------- integrity checks
    per_group = collections.defaultdict(collections.Counter)
    for r in man:
        per_group[r["group"]][r["modality"]] += 1
    bad = [g for g, c in per_group.items()
           if (groups[g]["dataset"] == "flickr8k" and c != collections.Counter(image=1, text=5, speech=5))
           or (groups[g]["dataset"] == "clotho" and c != collections.Counter(sound=1, text=5))]
    split_of = collections.defaultdict(set)
    for r in man:
        split_of[r["group"]].add(r["split"])
    report["checks"].update(flickr_files_reused=reused, incomplete_groups=len(bad), groups_spanning_splits=sum(len(s) > 1 for s in split_of.values()),
                            media_bytes=nbytes)
    cnt = collections.Counter((r["dataset"], r["split"], r["ood"], r["modality"]) for r in man)
    report["counts"] = {f"{k[0]}/{k[1]}/{'ood' if k[2] else 'id'}/{k[3]}": v for k, v in sorted(cnt.items())}
    report["held_out_groups"] = dict(collections.Counter(c for v in groups.values() for c in v["held_out"]))
    report["primary_categories"] = dict(collections.Counter(v["primary"] for v in groups.values()).most_common())
    with open(f"{a.out}/manifest.jsonl", "w") as fo:
        fo.writelines(json.dumps(r) + "\n" for r in man)
    with open(f"{a.out}/captions.jsonl", "w") as fo:
        fo.writelines(json.dumps(r) + "\n" for r in capout)
    json.dump({g: {k: v[k] for k in ("dataset", "split", "ood", "held_out", "categories", "primary")} for g, v in groups.items()},
              open(f"{a.out}/groups.json", "w"))
    json.dump(report, open(f"{a.out}/data_report.json", "w"), indent=1)
    print(json.dumps(report, indent=1))
    if bad or report["checks"]["groups_spanning_splits"]:
        raise SystemExit("integrity check failed")


if __name__ == "__main__":
    main()
