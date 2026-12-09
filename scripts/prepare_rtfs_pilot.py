"""Prepare source-grouped RTFS-10K pilot data in a local directory."""
import argparse, os
import csv, pathlib, random, subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("output_dir", type=pathlib.Path)
args = cli.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
os.chdir(args.output_dir)
base="https://huggingface.co/datasets/kontur-ai/rtfs-10k/resolve/83063ae33220e8da968587d4365bd986c7005835"
for name in ("videos.csv", "inswapper.csv", "uniface.csv"):
    if not pathlib.Path(name).is_file():
        subprocess.run(["curl", "-fLsS", "--max-time", "35", base+"/"+name, "-o", name], check=True)
def get(name):
    return list(csv.DictReader(open(name+".csv", newline="", encoding="utf-8-sig")))
randomizer=random.Random(20261209)
videos=get("videos")
randomizer.shuffle(videos)
fakes=defaultdict(list)
for gen in ["inswapper", "uniface"]:
    for row in get(gen):
        if row["success"].lower()=="true":
            fakes[row["video"],gen].append(row)
sources, donors=set(), set()
rows=[]
for v in videos:
    index=len(rows)//2
    if index>=42: break
    if v["id"] in sources or not 5<=float(v["end_time"])-float(v["start_time"])<=16 or float(v["size"])>1700: continue
    gen=["inswapper","uniface"][index%2]
    candidates=[f for f in fakes[v["filename"],gen] if f["photo"] not in donors and "child" not in f.get("photo_tags","").lower()]
    if not candidates: continue
    f=randomizer.choice(candidates)
    sources.add(v["id"])
    donors.add(f["photo"])
    split="train" if index<26 else "calibration" if index<34 else "test"
    for folder,name,label in [("original_videos",v["filename"],"REAL"),(gen,f["filename"],"FAKE")]:
        rows.append(dict(path=folder+"/"+name,label=label,group=v["id"],split=split,source_url=v["original_link"],donor=f["photo"] if label=="FAKE" else ""))
assert len(rows)==84, len(rows)
def fetch(row):
    dest=pathlib.Path(row["path"])
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists() or not dest.stat().st_size:
        p=subprocess.run(["curl","-fLsS","--max-time","35","--retry","1",base+"/"+quote(row["path"],safe="/"),"-o",str(dest)],capture_output=True)
        if p.returncode:
            dest.unlink(missing_ok=True)
            return False
    with dest.open("rb") as f:
        return f.read(20)[4:8]==b"ftyp"
with ThreadPoolExecutor(max_workers=12) as pool:
    good=list(pool.map(fetch,rows))
valid_groups={row["group"] for row, ok in zip(rows,good) if not ok}
rows=[r for r in rows if r["group"] not in valid_groups]
with open("manifest.csv","w",newline="",encoding="utf-8") as stream:
    writer=csv.DictWriter(stream,fieldnames=["path","label","group","split","source_url","donor"])
    writer.writeheader()
    writer.writerows(rows)
print("Downloaded clips:",len(rows),flush=True)
