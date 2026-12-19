#!/usr/bin/env python3
"""Extract a short list of functional / lead variants at drug-target and cardiometabolic loci from the per-gene phased UKB VCFs
(/path/to/genotypes, beagle-phased, ~458k samples). Output: ALT-allele dosage (0/1/2) per person,
Autism/cohort_tables/ukb_cvd/geno_targets.parquet (mode 600) + an aggregate table of allele frequencies. rsIDs were written from memory: the
frequency table must be checked against gnomAD before any variant is used in a claim."""
import subprocess, glob, os, re, numpy as np, pandas as pd
S = "/path/to/genotypes/"; OUT = "/path/to/cohort_tables/ukb_cvd/geno_targets.parquet"
V = {"LPA": ["rs10455872", "rs3798220"], "IL6R": ["rs2228145"], "PCSK9": ["rs11591147"], "HMGCR": ["rs12916", "rs17238484"], "NPC1L1": ["rs2073547", "rs217386"], "LDLR": ["rs6511720"],
     "CETP": ["rs3764261", "rs708272"], "APOE": ["rs429358", "rs7412"], "SORT1": ["rs629301", "rs12740374"], "CELSR2": ["rs629301", "rs12740374", "rs646776"], "ANGPTL3": ["rs11207977"], "GLP1R": ["rs10305492"],
     "TCF7L2": ["rs7903146"], "CRP": ["rs1205"], "IL6": ["rs1800795"], "ACE": ["rs4343"], "GIPR": ["rs1800437"], "CDKN2B-AS1": ["rs1333049", "rs10757278", "rs4977574"], "TTR": ["rs76992529"],
     "FTO": ["rs9939609", "rs1421085"], "PNPLA3": ["rs738409"], "ABCG2": ["rs2231142"], "ABO": ["rs505922", "rs657152"], "F5": ["rs6025"], "APOA5": ["rs662799", "rs964184"], "LPL": ["rs328"]}
cols = {}; meta = []; samples = None
for g, ids in V.items():
    files = sorted(f for f in glob.glob(S + g + "*.vcf.gz") if re.fullmatch(re.escape(g) + r"(_part\d+)?\.vcf\.gz", os.path.basename(f)))
    expr = " || ".join(f'ID=="{i}"' for i in ids)
    for f in files:
        if samples is None: samples = subprocess.run(["bcftools", "query", "-l", f], capture_output=True, text=True).stdout.split()
        out = subprocess.run(["bcftools", "view", "-H", "-i", expr, f], capture_output=True, text=True).stdout
        for line in out.splitlines():
            p = line.split("\t"); rs = p[2]
            if rs in cols: continue
            d = np.fromiter((int(x[0] == "1") + int(x[2] == "1") for x in p[9:]), dtype=np.int8, count=len(p) - 9)
            if len(d) != len(samples): continue
            cols[rs] = d; meta.append(dict(gene=g, rsid=rs, chrom=p[0], pos=int(p[1]), ref=p[3], alt=p[4], alt_freq=float(d.mean() / 2), n=len(d))); print(meta[-1], flush=True)
G = pd.DataFrame(cols); G.insert(0, "eid", [int(s.split("_")[0]) for s in samples]); G.to_parquet(OUT, index=False); os.chmod(OUT, 0o600)
pd.DataFrame(meta).to_csv(os.path.dirname(os.path.abspath(__file__)) + "/out/geno_variants.csv", index=False); print("written", G.shape)
