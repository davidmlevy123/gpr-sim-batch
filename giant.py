import json
import subprocess
import sys

cfg = json.load(open("giant.json"))
if not cfg.get("enabled"):
    sys.exit(0)


def gh(*a):
    return subprocess.run(["gh", *a], capture_output=True, text=True, check=True).stdout


runs = json.loads(gh("run", "list", "--workflow", "batch.yml", "--limit", "200", "--json",
                     "databaseId,displayTitle,status,conclusion,attempt"))
title = lambda off: f"batch {cfg['set']} offset {off}"
by = {}
for r in runs:
    by.setdefault(r["displayTitle"], []).append(r)
active = 0
for off in range(0, cfg["nshards"], 20):
    for r in by.get(title(off), []):
        if r["status"] != "completed":
            active += 1
        elif r["conclusion"] != "success" and r["attempt"] < 2:
            print("rerun failed jobs", off, r["databaseId"])
            gh("run", "rerun", str(r["databaseId"]), "--failed")
            active += 1
for off in range(0, cfg["nshards"], 20):
    if active >= cfg["max_active"]:
        break
    if title(off) not in by:
        print("dispatch", off)
        gh("workflow", "run", "batch.yml", "-f", f"set={cfg['set']}", "-f", f"nshards={cfg['nshards']}",
           "-f", f"offset={off}", "-f", f"retention={cfg['retention']}")
        active += 1
print("active", active)
