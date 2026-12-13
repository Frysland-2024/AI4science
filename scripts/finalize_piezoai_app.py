from pathlib import Path
p=Path(__file__).resolve().parents[1]/"deployments"/"PiezoAI_v1.0.0"/"app.py"
s=p.read_text(encoding="utf-8")
s=s.replace(";demo=st.checkbox('Use example spectrum',value=False)","")
s=s.replace(" if demo:\n  data=np.load(D/'demo.npz');x=data['x'].reshape(1,-1);t=grid[:-1];v=x[0];label=sample or 'Reference example';coverage=None\n elif upload:"," if upload:")
s=s.replace("st.caption('Training reference example · Not independent validation' if demo else f'Uploaded spectrum · {coverage:.1%} model window coverage')","st.caption(f'Uploaded spectrum · {coverage:.1%} model window coverage')")
s=s.replace("if not demo and coverage < cfg['min_observed_training_coverage']","if coverage < cfg['min_observed_training_coverage']")
s=s.replace("training_example=demo,","training_example=False,")
p.write_text(s,encoding="utf-8")
cfgp=p.parent/"deployment.json"
import json
cfg=json.loads(cfgp.read_text(encoding="utf-8"));cfg["status"]="deployed_local_research_preview"
cfgp.write_text(json.dumps(cfg,indent=2),encoding="utf-8")
print("demo dependency removed; deployment status updated")
