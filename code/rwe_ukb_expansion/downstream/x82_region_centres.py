"""Aggregate-only description of the UK Biobank regions: how many assessment centres each region holds,
participants per region, and whether any centre is split across regions. Output: out/region_centres.json (counts only)."""
import json, os, pandas as pd
f = pd.read_parquet('/path/to/cohort_tables/ukb_cvd/tb/folds.parquet')
by = f.groupby('fold')
out = {"n_centres": int(f.centre.nunique()),
       "centres_per_region": {str(k): int(g.centre.nunique()) for k, g in by},
       "people_per_region": {str(k): int(len(g)) for k, g in by},
       "centres_split_across_regions": int((f.groupby('centre').fold.nunique() > 1).sum())}
p = 'out/region_centres.json'
with open(p, 'w') as fh: json.dump(out, fh, indent=1)
os.chmod(p, 0o600); print(out)
