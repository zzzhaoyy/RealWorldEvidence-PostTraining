#!/usr/bin/env python3
"""References for the section on perplexity-guided evidence generation (2026-12-16). Same rule as fetch_pt2_refs.py: every entry is built from arXiv API
metadata and kept only if the returned title contains the expected words; nothing is typed from memory. Entries are APPENDED to references.bib when their
key is absent (the file is not rebuilt). A phrase that the paper relies on is checked in the abstract. Usage: python fetch_pt2_refs_peg.py <paper dir>"""
import sys, json, re, time, urllib.request, xml.etree.ElementTree as ET
P = sys.argv[1].rstrip("/"); BIB = P + "/references.bib"; OLD = open(BIB).read()
REFS = [("suh2025subpop", "2502.16761", ["survey data", "distributions"], ["subpopulation"]),
        ("singh2025softlabel", "2511.14117", ["soft-label training", "epistemic uncertainty"], ["annotation distributions"]),
        ("mindermann2022rho", "2206.07137", ["prioritized training", "learnable"], ["holdout"]),
        ("cds2025", "2501.07674", ["synthesis"], ["weak"]),
        ("stat2025", "2510.10023", ["skill-targeted"], ["skill"])]
UA = {"User-Agent": "reference-metadata-check/1.0"}; A = "{http://www.w3.org/2005/Atom}"; X = "{http://arxiv.org/schemas/atom}"; got = {}; SRC = {}
def get(u):
    return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=90).read()
def api():
    xml = get("https://export.arxiv.org/api/query?max_results=20&id_list=" + ",".join(i for _, i, _, _ in REFS))
    for e in ET.fromstring(xml).findall(A + "entry"):
        i = re.sub(r"v\d+$", "", e.find(A + "id").text.rsplit("/abs/", 1)[-1]); pc = e.find(X + "primary_category")
        got[i] = dict(title=" ".join(e.find(A + "title").text.split()), authors=[a.find(A + "name").text.strip() for a in e.findall(A + "author")], year=e.find(A + "published").text[:4],
                      abstract=" ".join(e.find(A + "summary").text.split()), primary=(pc.get("term") if pc is not None else "")); SRC[i] = "arXiv API"
def oai(i):
    # second source of the same arXiv metadata (2026-12-13: the query API answered 429 / 503 three times): the OAI-PMH record of the paper
    N = "{http://arxiv.org/OAI/arXiv/}"; r = ET.fromstring(get("https://oaipmh.arxiv.org/oai?verb=GetRecord&identifier=oai:arXiv.org:%s&metadataPrefix=arXiv" % i)).find(".//" + N + "arXiv")
    assert r is not None and r.find(N + "id").text.strip() == i, i
    au = [" ".join(x for x in [(a.findtext(N + "forenames") or "").strip(), (a.findtext(N + "keyname") or "").strip()] if x) for a in r.find(N + "authors").findall(N + "author")]
    got[i] = dict(title=" ".join(r.find(N + "title").text.split()), authors=au, year=r.find(N + "created").text[:4], abstract=" ".join(r.find(N + "abstract").text.split()),
                  primary=r.find(N + "categories").text.split()[0]); SRC[i] = "arXiv OAI-PMH"
for k in range(2):
    try: api(); break
    except Exception as ex: print("arXiv API attempt", k + 1, "failed:", ex); time.sleep(8)
for _, i, _, _ in REFS:
    if i not in got:
        try: oai(i)
        except Exception as ex: print("arXiv OAI-PMH failed for", i, ":", ex)
        time.sleep(4)
def tex(s): return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")
new, rec = [], []
for key, i, words, phrases in REFS:
    g = got.get(i)
    if not g: print("MISSING", key, i); rec.append(dict(key=key, id=i, status="missing")); continue
    ok = all(w in g["title"].lower() for w in words); ph = {p: (p in g["abstract"].lower()) for p in phrases}
    rec.append(dict(key=key, id=i, status="ok" if ok else "TITLE MISMATCH", source=SRC.get(i), phrases_in_abstract=ph, **g)); print(("ok   " if ok else "DROP ") + key, i, "|", g["title"][:100], "|", g["authors"][0], f"(+{len(g['authors']) - 1})", g["year"], "| abstract has", ph)
    if ok and ("{" + key + ",") not in OLD:
        new.append("@misc{%s,\n  title = {{%s}},\n  author = {%s},\n  year = {%s},\n  eprint = {%s},\n  archivePrefix = {arXiv},\n  primaryClass = {%s},\n  note = {arXiv:%s}\n}\n" % (key, tex(g["title"]), " and ".join(tex(a) for a in g["authors"]), g["year"], i, g["primary"], i))
if new and "--write" in sys.argv: open(BIB, "w").write(OLD.rstrip() + "\n\n% ---- added for perplexity-guided evidence generation (scripts/fetch_pt2_refs_peg.py; arXiv metadata from the query API or the OAI-PMH record, title-checked)\n" + "\n".join(new))
json.dump(rec, open(P + "/generated/pt2_refs_peg.json", "w"), indent=1); print(len(new), "entries added ->", BIB)
for r in rec:
    if "abstract" in r: print("\n" + r["key"], "abstract:", r["abstract"][:900])
