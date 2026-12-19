#!/usr/bin/env python3
"""Context profiles, step 1b: collect the held-out estimates of s12_profile_grid.py in parallel.
s12 computes the cells through the gated judge (dv_judge.py exec) and then reads the two cached aggregate estimates of every cell ONE FILE AT A TIME
(about 550,000 file opens on the network file system, more than 90 minutes). This script does the same reading with a process pool and applies the same
fixed rule (dv_spec.verdict). It computes nothing from individual records and releases nothing new: it reads only the aggregate (estimate, standard error)
files that the gated judge already wrote, exactly the files s12 reads in its own last step. Cells without an estimate in both regions are dropped, as in s12.
Usage: taskset -c 0-31 python subgroup/s13_profile_collect.py [processes = 32]  ->  out/profile/cells.json (mode 600), same format as s12."""
import sys, os, json, time, collections, importlib.util, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import dv_env as E, dv_spec as S
spec = importlib.util.spec_from_file_location("s12", HERE + "/s12_profile_grid.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
def build():
    cells = []
    for (pid, fam, target), e in G.effects():
        prob = E.PROB[pid]
        for a, b in G.PAIRS:
            if pid in G.SELF.get(a, ()) or pid in G.SELF.get(b, ()): continue
            for ia in (0, 1):
                for ib in (0, 1):
                    try: c = S.norm_claim(dict(form="effect", E=dict(e, where=f"({G.MODS[a][ia]}) & ({G.MODS[b][ib]})"), p={"none": 1.0}))
                    except S.SpecError: continue
                    if S.check_static(c, E.CAT) or not S.relevant(c, prob): continue
                    c = {k: v for k, v in c.items() if k != "p"}; cells.append(dict(pid=pid, fam=fam, target=target, pair=[a, b], cell=[ia, ib], claim=c, family=S.family(c)))
    return cells
def one(c):
    h = [G.held(f, c["claim"]["E"]) for f in ("H1", "H2")]
    if any(x is None for x in h): return None
    assert len(S.ests(c["claim"])) == 1
    v, d, s = S.verdict(c["claim"], {"H1": [tuple(h[0])], "H2": [tuple(h[1])]})
    return dict(c, h=h, v=v)
if __name__ == "__main__":
    t0 = time.time(); cells = build(); print("cells", len(cells), round(time.time() - t0), "s", flush=True)
    req = E.OUT + "judge_req/profile_grid.json"
    fams = {q["family"] for q in json.load(open(req))}; mine = {c["family"] for c in cells}
    assert fams == mine, (len(fams), len(mine), len(cells))          # the same claims the judge was asked (a few effects are listed under two families, as in s12)
    with mp.get_context("fork").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 32) as pool: res = pool.map(one, cells, chunksize=200)
    out = [r for r in res if r is not None]
    E.save(out, G.OUT + "cells.json"); os.chmod(G.OUT + "cells.json", 0o600)
    print("cells with an estimate in both held-out regions:", len(out), "of", len(cells), "| labels", dict(collections.Counter(str(c["v"]) for c in out)), flush=True)
    print("clear inside the cell (label 0 or 1), by pair:", dict(collections.Counter("x".join(c["pair"]) for c in out if c["v"] in (0, 1))), flush=True)
    print("s13 done", round(time.time() - t0), "s", flush=True)
