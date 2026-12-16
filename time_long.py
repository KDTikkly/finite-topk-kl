"""Separate, exploratory follow-up with fresh seeds."""
from time_trial import b, run, fit, torch, json, Path

if __name__=='__main__':
    b.train,b.valid=b.data()
    coeff=fit()
    doc=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,coeff=coeff,
             prefix_blocks=4,runs=[])
    modes=['dense','predict','early','freeze_early']
    for mode in ['dense','predict','freeze']:
        print('warm',mode,run(930,mode,10,coeff,True)['history'][-1],flush=True)
    for i,seed in enumerate([931,932,933,934]):
        for label in modes[i:]+modes[:i]:
            mode={'early':'predict','freeze_early':'freeze'}.get(label,label)
            r=run(seed,mode,360,coeff,stop=120 if 'early' in label else 360)
            r['mode']=label
            print(seed,label,round(r['tps']),r['history'][-1],flush=True)
            doc['runs'].append(r)
            Path('time_long.json').write_bytes((json.dumps(doc,indent=2)+'\n').encode())
