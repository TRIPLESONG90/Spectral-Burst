"""Re-evaluate random-independent episodes with an untrained feedback controller.
Separates learning of write strengths from merely performing feedback passes.
"""
import argparse,json,statistics
from pathlib import Path
import torch
from experiment import Episodes
from iterative_writer import SpectralFeedbackWriter,evaluate

def run(results_path='feedback_results_cpu.json',output='fixed_feedback_control.json',samples=1024):
    torch.set_num_threads(4)
    prev=json.load(open(results_path))
    out={}
    for s in prev['runs']:
        seed=s['seed'];src=Episodes(seed)
        plain=SpectralFeedbackWriter().eval()
        trained=SpectralFeedbackWriter().eval()
        state=torch.load(Path(results_path).parent/f'feedback_checkpoint_{seed}.pt',map_location='cpu',weights_only=True)
        trained.load_state_dict(state['model'])
        o={}
        for split in ('eval','unseen'):
            for n in (64,128,256):
                rng=seed+500004+n+(9000 if split=='unseen' else 0)
                res_raw=evaluate(src,plain,n,samples,rng,split)
                res_learned=evaluate(src,trained,n,samples,rng,split)
                o[f'{split}_{n}']={
                    'raw':res_raw['raw'],
                    'fixed_feedback':res_raw['feedback'],
                    'learned_feedback':res_learned['feedback']}
                assert abs(res_raw['raw']['accuracy']-res_learned['raw']['accuracy'])<1e-9
        out[str(seed)]=o
        print('seed',seed,' '.join(f'{n} raw={o[f"eval_{n}"]["raw"]["accuracy"]:.3f} fixed={o[f"eval_{n}"]["fixed_feedback"]["accuracy"]:.3f} learned={o[f"eval_{n}"]["learned_feedback"]["accuracy"]:.3f}' for n in (64,128,256)),flush=True)
    summary={}
    for split in ('eval','unseen'):
        for n in (64,128,256):
            tag=f'{split}_{n}'
            summary[tag]={model:{stat:round(statistics.mean(out[s][tag][model][stat] for s in out),6) for stat in ('accuracy','nll')} for model in ('raw','fixed_feedback','learned_feedback')}
    result={'description':'Same independent episodic tests; untrained feedback initialized with default step gains; learned weights from checkpoints; 4 consolidation passes; 2056-byte dynamic memory','samples_per_seed_and_case':samples,'seeds':list(out),'results':out,'summary':summary}
    Path(output).write_text(json.dumps(result,indent=2,ensure_ascii=False))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',default='feedback_results_cpu.json');p.add_argument('--output',default='fixed_feedback_control.json');p.add_argument('--samples',type=int,default=1024)
    a=p.parse_args();run(a.results,a.output,a.samples)
