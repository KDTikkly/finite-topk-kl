"""Timing and complete action history on the nine new seeds."""
from pathlib import Path
import json
from rolling_summary import hit

rows=json.loads(Path('support_results.json').read_text())['runs']
lookup={(r['seed'],r['mode']):r for r in rows}
assert len(lookup)==27
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="545" viewBox="0 0 1100 545">',
     '<rect width="1100" height="545" fill="#f7fafc"/>',
     '<g font-family="Segoe UI,Arial,sans-serif" fill="#153047">']
def text(x,y,msg,size=14,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{msg}</text>')
def box(x,y,w,h,c):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{c}"/>')
colors={'dense':'#244b85','freeze':'#49a89f','forecast':'#ee9635','value':'#99346c'}
text(32,46,'Time to 7.25 validation BPT',23)
text(543,46,'Actions chosen before each 10-step block',22)
for x,keys in [(88,['dense','value']),(558,['dense','forecast','freeze'])]:
    for i,key in enumerate(keys):
        box(x+159*i,74,13,13,colors[key])
        text(x+159*i+20,86,dict(dense='Full backward',value='Guarded policy',freeze='Freeze',forecast='Forecast')[key])
limit=max(2,max(hit(r['history'],7.25) or 0 for r in rows))
for i in range(5):
    x=85+96*i
    box(x,115,1,365,'#d9e4e9')
    text(x,501,f'{limit*i/4:.2f}',13,'middle')
    text(560+i*120,501,str(i*60),13,'middle')
for i,seed in enumerate(range(1031,1040)):
    y=139+40*i
    text(30,y+5,seed)
    for n,key in enumerate(['dense','value']):
        t=hit(lookup[seed,key]['history'],7.25)
        if t is None:
            text(90,y-2+14*n,'Not reached',12)
        else:
            box(85,y-13+14*n,t/limit*384,11,colors[key])
    for j,entry in enumerate(lookup[seed,'value']['trace']):
        box(560+j*20,y-12,18,24,colors[entry['action']])
text(277,530,'Training seconds',15,'middle')
text(800,530,'Optimizer step',15,'middle')
svg.append('</g></svg>')
Path('value.svg').write_bytes(('\n'.join(svg)+'\n').encode())
