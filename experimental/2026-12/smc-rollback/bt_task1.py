"""Task file of the first offline step (bt_offline.py): the joint grid of every budget (15 rules x bt_lib.ALLOCS[B],
eta = 1) and the children with N = 12, on the 12 cells and the 46 events.
Usage: python bt_task1.py <out json>
"""
import json
import sys

import bt_lib as L

cfgs = [{'B': B, 'fam': f, 'p': p, 'rule': r, 'eta': 1.0, 'sets': ['cells', 'events']}
        for B in L.BUDGETS for f, p in L.ALLOCS[B] for r in L.RULES]
cfgs.append({'B': 12, 'fam': 'ch', 'sets': ['cells', 'events']})
with open(sys.argv[1], 'w') as fh:
    json.dump({'configs': cfgs}, fh, indent=0)
print(len(cfgs))
