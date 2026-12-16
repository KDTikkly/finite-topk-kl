"""Render paired benchmark curves with no plotting dependencies."""
import json
from pathlib import Path
from statistics import mean

runs = json.loads(Path('gpu_results.json').read_text())['runs']
series = {'dense':('Standard','#144782'), 'head':('Head only','#8c54a1'),
          'fixed':('Fixed body','#67805c'), 'dynamic':('Dynamic body','#de521e'),
          'both':('Combined','#a98424')}
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="490" viewBox="0 0 1050 490">',
       '<rect width="100%" height="100%" fill="white"/>',
       '<g font-family="Segoe UI,Arial,sans-serif" fill="#223344">']
def label(x,y,s,size=14,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{s}</text>')

label(55,35,'Validation bits per token on RTX 5070 Ti',23)
for i,(text,color) in enumerate(series.values()):
    x = 56+i*195
    svg.append(f'<rect x="{x}" y="59" width="24" height="4" fill="{color}"/>')
    label(x+32,66,text)
for axis in (0,1):
    left = 62+axis*516
    limit = 240 if not axis else int(max(r['history'][-1][1] for r in runs))+1
    def px(x):
        return left+x*415/limit
    def py(y):
        return 378-(y-6.9)*120
    for y in (7,7.5,8,8.5,9):
        label(left-9,py(y)+5,y,13,'end')
        svg.append(f'<path d="M{left} {py(y)}h415" stroke="#dde4eb"/>')
    for i in range(6):
        label(px(i*limit/5),402,f'{i*limit/5:g}',13,'middle')
    label(left+208,428,['Optimizer updates','Training seconds'][axis],16,'middle')
    for key,(_,color) in series.items():
        hs = [r['history'][1:] for r in runs if r['mode']==key]
        pts = [(mean(p[axis] for p in group),mean(p[2] for p in group)) for group in zip(*hs)]
        coords = ' '.join(f'{px(x):.2f},{py(y):.2f}' for x,y in pts)
        svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5"/>')
label(55,470,'Means of five seeds at each checkpoint, starting at update 10. Lower is better. Evaluation time excluded.',14)
svg.append('</g></svg>')
Path('gpu_curves.svg').write_bytes(('\n'.join(svg)+'\n').encode())
