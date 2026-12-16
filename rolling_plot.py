"""Draw observed time to target and forecast decisions, without interpolation."""
import json
from pathlib import Path
from rolling_summary import hit

rs={(r['seed'],r['mode']):r for r in json.loads(Path('rolling_results.json').read_text())['runs']}
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="530" viewBox="0 0 1100 530">',
     '<rect width="1100" height="530" fill="#f8fafc"/>',
     '<g font-family="Segoe UI,Arial,sans-serif" fill="#21324a">']
def label(x,y,s,size=14,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{s}</text>')
def rect(x,y,w,h,c):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{c}"/>')
colors={'dense':'#184988','early':'#008675','rolling':'#df601a'}
label(36,46,'Time to 7.25 bits per token',23)
label(560,46,'When did the rolling rule skip backward?',23)
for i,(m,s) in enumerate(zip(colors,['Standard','Stage only','Rolling'])):
    rect(85+135*i,73,12,12,colors[m])
    label(103+135*i,84,s)
for i,(name,c) in enumerate([('Full backward','#d6e0ea'),('4 predictions per 10 steps','#df601a')]):
    rect(595+175*i,73,12,12,c)
    label(613+175*i,84,name)
times={k:hit(v['history'],7.25) for k,v in rs.items() if k[1] in colors}
limit=max(2.,max(t for t in times.values() if t is not None))
for i in range(5):
    x=90+100*i
    rect(x,112,1,328,'#d6e0ea')
    label(x,462,f'{i*limit/4:.2f}',13,'middle')
    label(594+112*i,462,str(i*80),13,'middle')
for i,s in enumerate(range(951,959)):
    y=134+i*40
    label(36,y+4,s)
    label(550,y+4,s)
    for j,(m,c) in enumerate(colors.items()):
        t=times[s,m]
        if t is not None:
            rect(90,y-13+j*9,400*t/limit,7,c)
        else:
            label(94,y-6+j*9,'miss',10)
    skips=rs[s,'rolling']['skips']
    for j in range(32):
        rect(594+14*j,y-10,12,21,'#df601a' if 10*j+1 in skips else '#d6e0ea')
label(290,499,'Training seconds, lower is better',15,'middle')
label(818,499,'Optimizer step',15,'middle')
svg.append('</g></svg>')
Path('rolling.svg').write_bytes(('\n'.join(svg)+'\n').encode())
