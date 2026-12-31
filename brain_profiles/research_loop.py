"""Bounded local experiment queue. No Hub, GPU client, generated programs or install calls."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var] = "1"
if __package__:
    from . import dev19 as dev
else:
    import dev19 as dev


def pick_local(history, menu):
    """Explore all four families before testing nearby settings of stable candidates."""
    for family in ("decoder4","mix","residual","decoder2"):
        tag = family+"-42-p10"
        if tag in menu:
            return tag
    def score(row):
        return min(row["gain_pct"],row["min_omit_gain_pct"])
    for row in sorted(history,key=score,reverse=True):
        fam,depth,pen = dev.CARDS[row["card"]]
        near = [name for name in menu if dev.CARDS[name][0]==fam]
        if near:
            return min(near,key=lambda k:(abs(dev.CARDS[k][1]-depth)/10+
                                          abs(dev.CARDS[k][2]-pen),k))
    return sorted(menu)[0]


def check_choice(obj,menu):
    if (not isinstance(obj,dict) or set(obj)!={"card"} or type(obj["card"]) is not str
            or obj["card"] not in menu):
        raise ValueError("Planner returned an invalid or repeated experiment")
    return obj["card"]


def pick_codex(history,menu):
    """Only the selected identifier is accepted. Run as a dedicated user without secrets."""
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Use Linux for the optional Codex planner")
    binary = shutil.which("codex")
    if not binary:
        raise RuntimeError("Install and sign in to Codex CLI before choosing the Codex planner")
    schema = dict(type="object",properties={"card":{"type":"string","enum":menu}},
                  required=["card"],additionalProperties=False)
    prompt = ("Choose exactly one card for an exploratory CPU model comparison. Do not use tools, "
              "inspect files, or execute commands. Use only this message. Readouts are decoder2/4 "
              "(reduced-rank), mix (equal graph blend), residual (correct graph residuals). "
              "Second field is frozen depth, p is 10 times ridge penalty. Prefer improving both "
              "gain_pct and min_omit_gain_pct while testing different mechanisms. All scores "
              "are on the same small development set. No new confirmation data. Return a card ID. "
              "Scores "+json.dumps(history,allow_nan=False)+" Remaining "+json.dumps(menu))
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        (root/"schema.json").write_text(json.dumps(schema),encoding="utf8")
        args = [binary,"exec","--ignore-user-config","--skip-git-repo-check","--ephemeral",
                "--sandbox","read-only","--output-schema","schema.json","--output-last-message","choice.json","-"]
        # Do not pass cloud keys, personal environment variables or the dataset to the planner.
        env = {k:os.environ[k] for k in ("HOME","PATH","USER","LANG","LC_ALL","CODEX_HOME")
               if k in os.environ}
        proc = subprocess.run(args,input=prompt,text=True,cwd=root,timeout=150,env=env,
                              stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)
        path = root/"choice.json"
        if proc.returncode or not path.is_file() or path.is_symlink() or path.stat().st_size>1024:
            raise RuntimeError("Codex request failed. Check codex login status and CLI version.")
        return check_choice(json.loads(path.read_text(encoding="utf8")),menu)


def write(path,obj):
    tmp = path.with_suffix(".next")
    with tmp.open("w",encoding="utf8") as h:
        json.dump(obj,h,indent=2,allow_nan=False)
        h.flush()
        os.fsync(h.fileno())
    tmp.replace(path)


def experiment(data,card):
    scores,_ = dev.evaluate(data,card)
    return {"card":card,**{k:scores[k] for k in ("gain_pct","min_omit_gain_pct","gap","positive_folds")}}


def run(cache,folder,trials,planner):
    if planner not in ("local","codex") or not 1<=trials<=(12 if planner=="codex" else len(dev.CARDS)):
        raise ValueError("Use 1 to 48 offline trials or 1 to 12 Codex trials")
    data = dev.load(cache)
    source = hashlib.sha256(cache.read_bytes()).hexdigest()
    folder.mkdir(parents=True,exist_ok=True)
    state = folder/"state.json"
    # OS advisory lock is automatically released on exit. No stale lock recovery required.
    with (folder/"run.lock").open("a+b") as lock:
        if os.name=="posix":
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        elif os.name=="nt":
            import msvcrt
            if not lock.tell():
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        s = dict(cache=source,planner=planner,version=dev.VERSION,cards=[],attempts=0)
        if state.exists():
            old = json.loads(state.read_text(encoding="utf8"))
            if any(old[k]!=s[k] for k in ("cache","planner","version")):
                raise ValueError("Use a fresh output directory for different inputs or planner")
            s = old
        if (type(s["attempts"]) is not int or s["attempts"]<len(s["cards"])
                or not set(s["cards"])<=set(dev.CARDS) or len(set(s["cards"]))!=len(s["cards"])):
            raise ValueError("Invalid checkpoint")
        rows = [experiment(data,name) for name in s["cards"]]
        while s["attempts"]<trials:
            if (folder/"STOP").exists():
                print("STOP file present. Exiting before the next trial.")
                break
            menu = sorted(set(dev.CARDS)-set(s["cards"]))
            s["attempts"] += 1
            write(state,s)  # A failed network request also consumes a slot.
            name = (pick_local if planner=="local" else pick_codex)(rows,menu)
            check_choice({"card":name},menu)
            row = experiment(data,name)
            rows.append(row)
            s["cards"].append(name)
            write(state,s)
            print(f"{s['attempts']}/{trials} {name} gain {row['gain_pct']:+.6f}%",flush=True)
        if rows:
            rows.sort(key=lambda r:min(r["gain_pct"],r["min_omit_gain_pct"]),reverse=True)
            with (folder/"trials.csv").open("w",newline="",encoding="utf8") as h:
                writer = csv.DictWriter(h,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print("Exploratory results only. All trials reuse the same development folds.")
        return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("dev19.npz"))
    p.add_argument("--out",type=Path,default=Path("local-run"))
    p.add_argument("--trials",type=int,default=8,help="Total budget for this directory, including prior calls")
    p.add_argument("--planner",choices=("local","codex"),default="local")
    args = p.parse_args()
    run(args.cache,args.out,args.trials,args.planner)


if __name__=="__main__":
    main()
