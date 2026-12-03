from pathlib import Path
import json,statistics
P=Path(__file__).parent
runs={
 '160steps': [json.loads((P/f'results_{seed}.json').read_text()) for seed in (71,72,73)],
 '1000steps': [json.loads((P/f'results_long_{seed}.json').read_text()) for seed in (71,72)],
}
summary={'methods':{},'notes':['CPU-only; synthetic episodic memory retrieval, not Transformer language model.','Results are mean percent accuracies across listed random seeds.','Head correction architectures have approximately, not exactly, matched trainable parameter budgets.','Shared-memory models use exactly the same spectral memory; split memory adds 56 bytes of rFFT boundary overhead.','Static key/value codebooks and head routing stored separately from dynamic spectral state.']}
for grp,rr in runs.items():
 summary['methods'][grp]={}
 for n in ('64','128','256'):
  summary['methods'][grp][n]={}
  for method in ('single','shared8','split','raw_shared','raw_split'):
   vals=[100*r['after'][n]['accuracy'][method] for r in rr]
   summary['methods'][grp][n][method]={'mean_percent':round(statistics.mean(vals),3),'std_percent':round(statistics.stdev(vals),3) if len(vals)>1 else None,'seeds':len(vals)}
(P/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
print(json.dumps(summary['methods'],ensure_ascii=False,indent=2))
