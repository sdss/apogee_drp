"""Scan raw headers (args: mjd list, output, [base URL], [chip]) for a list of MJDs: one line per exposure (mjd num exptype nread date-obs)."""
import sys, re, subprocess
from concurrent.futures import ThreadPoolExecutor
BASE=sys.argv[3] if len(sys.argv)>3 else "https://data.sdss.org/sas/dr17/apogee/spectro/data"
CHIP=sys.argv[4] if len(sys.argv)>4 else "c"
def listing(mjd):
    h=subprocess.run(["curl","-s","-n","--max-time","60",f"{BASE}/{mjd}/"],capture_output=True).stdout.decode('latin1')
    return sorted(set(int(x) for x in re.findall(r'apR-'+CHIP+r'-(\d{8})\.apz',h)))
def hdr(a):
    mjd,num=a
    url=f"{BASE}/{mjd}/apR-{CHIP}-{num:08d}.apz"
    for t in range(3):
        b=subprocess.run(["curl","-s","-n","--max-time","60","-r","0-28799",url],capture_output=True).stdout.decode('latin1')
        if len(b)>2880: break
    cards={b[i:i+8].strip():b[i+10:i+80] for i in range(0,len(b),80)}
    v=lambda k: cards.get(k,'').split('/')[0].strip().strip("'").strip().replace(' ','_') or '-'
    return f"{mjd} {num} {v('EXPTYPE')} {v('NREAD')} {v('DATE-OBS')} {v('LAMPQRTZ')} {v('LAMPTHAR')} {v('LAMPUNE')} {v('PLATEID')}"
mjds=[int(x) for x in open(sys.argv[1]).read().split()]
with ThreadPoolExecutor(16) as ex:
    nums=list(ex.map(listing,mjds))
    jobs=[(m,n) for m,ns in zip(mjds,nums) for n in ns]
    print(f"# {len(jobs)} exposures in {len(mjds)} nights",file=sys.stderr,flush=True)
    with open(sys.argv[2],'w') as f:
        for line in ex.map(hdr,jobs): f.write(line+"\n")
