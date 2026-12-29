"""Pick nights with a quartz-flat block followed by darks (arcs allowed in between).

For each pick, list every chip-c exposure from the night's first one through the last
dark of the sequence (the model needs the night's lit history), with the sequence summary.
"""
import sys
from collections import defaultdict
from datetime import datetime
rows = defaultdict(list)
for l in open(sys.argv[1]):
    p = l.split()
    if len(p) < 9 or p[2] == '-': continue
    rows[int(p[0])].append(dict(num=int(p[1]), typ=p[2], nread=int(p[3]) if p[3].isdigit() else 0,
                                t=datetime.strptime(p[4][:19], "%Y-%m-%dT%H:%M:%S")))
picks = {}
for mjd, ex in sorted(rows.items()):
    ex.sort(key=lambda e: e['num'])
    for i, e in enumerate(ex):
        if e['typ'] != 'QUARTZFLAT': continue
        # end of this quartz block
        j = i
        while j + 1 < len(ex) and ex[j + 1]['typ'] == 'QUARTZFLAT': j += 1
        k = j + 1
        while k < len(ex) and ex[k]['typ'] == 'ARCLAMP': k += 1
        dk = k
        while dk < len(ex) and ex[dk]['typ'] == 'DARK': dk += 1
        if dk - k >= 1 and (ex[k]['t'] - ex[j]['t']).total_seconds() < 3600:
            darks = ex[k:dk]
            picks[mjd] = dict(first=ex[0]['num'], last=ex[dk - 1]['num'], nq=j - i + 1,
                              qread=[x['nread'] for x in ex[i:j + 1]], narc=k - j - 1,
                              dread=[x['nread'] for x in darks],
                              nprior=sum(x['typ'] in ('OBJECT', 'DOMEFLAT', 'INTERNALFLAT') for x in ex[:i]))
            break
for m, p in picks.items():
    print(m, p['first'], p['last'], 'quartz', p['nq'], p['qread'], 'arcs', p['narc'], 'darks', p['dread'], 'prior_lit', p['nprior'])
