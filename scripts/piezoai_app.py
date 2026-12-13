import streamlit as st
import numpy as np, torch, io, os, json
from pathlib import Path
from xrd_robustness.gen4.model import Gen4MultiTaskModel,Gen4ModelConfig
from xrd_robustness.gen4.post_freeze_scoring import _to_gen3_aligned
from xrd_robustness.gen4.piezo_linear_head import PiezoLinearHead, verify_sha256, CLASSES
D=Path(os.environ["PIEZOAI_ASSET_DIR"]); grid=10+.02*np.arange(3501); names=[c.title() for c in CLASSES]
cfg=json.loads((D/"deployment.json").read_text(encoding="utf-8"))
st.set_page_config(page_title='PiezoAI | XRD Lab',layout='wide')
@st.cache_resource
def load():
 ck=Path(cfg["encoder_path"])
 verify_sha256(ck,cfg["encoder_sha256"])
 m=Gen4MultiTaskModel(Gen4ModelConfig(backbone="resnet18_mt"))
 # Only the operator-pinned, local checkpoint is accepted.
 m.load_state_dict(torch.load(ck,map_location="cpu",weights_only=False)["model"],strict=True)
 m.eval();m.requires_grad_(False);torch.set_num_threads(4)
 head=PiezoLinearHead(cfg["head_path"],cfg["head_sha256"])
 return m,head
import plotly.graph_objects as go
import json
st.markdown('''<style>
.stApp{background:#f5f7fa;color:#172b40}.block-container{max-width:1500px;padding:2rem 2.4rem 3rem} [data-testid="stSidebar"]{background:#fff;border-right:1px solid #dce4ed} [data-testid="stHeader"]{background:transparent} [data-testid="stVerticalBlockBorderWrapper"]{background:#fff;border:1px solid #dce4ed;border-radius:12px} h1,h2,h3{letter-spacing:-.035em;color:#172b40} .brand{font-size:32px;font-weight:800;letter-spacing:-1.5px}.brand span{color:#2464a2}.eyebrow{font-size:11px;font-weight:700;letter-spacing:1.7px;color:#64778b;text-transform:uppercase}.result{font-size:34px;font-weight:750;color:#172b40;margin:4px 0 12px}.status{padding:12px 14px;border-radius:8px;background:#edf3f8;color:#34536e;font-size:14px}.alert{background:#fff3df;color:#85500d}.muted{color:#64778b;font-size:13px} [data-testid="stMetricValue"]{font-size:30px} .stDownloadButton button{width:100%}
</style>''',unsafe_allow_html=True)
st.markdown('<div class="eyebrow">Materials intelligence / X-ray diffraction</div><div class="brand">Piezo<span>AI</span></div>',unsafe_allow_html=True)
st.caption('Crystal symmetry screening | V3.1 frozen encoder + optimized linear head | O / T / R only')
with st.sidebar:
 st.markdown('### Sample workspace');st.caption('01 / Input spectrum');upload=st.file_uploader('Cu K-alpha diffraction data',type=['csv','txt','xy','dat']);demo=st.checkbox('Use example spectrum',value=upload is None);sample=st.text_input('Sample name',value='');st.caption('Two numeric columns: 2theta (degrees), intensity. No header. Maximum 10 MB.');st.divider();st.markdown('**Measurement settings**');st.caption('Radiation: Cu K-alpha\n\nModel window: 10–80 degrees');st.divider();st.caption('Research preview · Local processing · No cloud upload')
try:
 if demo:
  data=np.load(D/'demo.npz');x=data['x'].reshape(1,-1);t=grid[:-1];v=x[0];label=sample or 'Reference example';coverage=None
 elif upload:
  raw=upload.getvalue();assert len(raw)<10_000_000,'File too large';a=None
  for sep in [None,',',';']:
   try:
    a=np.loadtxt(io.BytesIO(raw),delimiter=sep,comments='#');assert a.ndim==2 and a.shape[1]==2;break
   except Exception:a=None
  assert a is not None,'Expected two numeric columns without header';t,v=a.T;assert len(t)>20 and np.isfinite(a).all() and np.all(np.diff(t)>0),'Invalid or unsorted spectrum';mask=(grid>=t[0]-.005)&(grid<=t[-1]+.005);coverage=float(mask[:-1].mean());assert mask[:-1].sum()>=150,'Insufficient 10–80 degree coverage';assert np.ptp(v)>0,'Flat spectrum';x,_=_to_gen3_aligned(np.interp(grid,t,v)[None,:],mask[None,:]);label=sample or upload.name
 else:st.info('Upload a diffraction spectrum to begin.');st.stop()
 m,h=load()
 with torch.inference_mode():z=m(torch.from_numpy(x));q=h.scores(z['features'].numpy())[0]
 best=int(q.argmax());ref=np.load(D/'risk_reference.npz');rf=ref['features'];groups=ref['groups'];f=torch.nn.functional.normalize(z['features'],dim=1).numpy()[0];distance=max(0.,float(1-(rf@f).max()));threshold=float(np.quantile([max(0.,float(1-(rf[groups!=groups[j]]@rf[j]).max())) for j in range(len(rf))],.95));flag=distance>threshold
 st.divider();st.subheader(label);st.caption('Training reference example · Not independent validation' if demo else f'Uploaded spectrum · {coverage:.1%} model window coverage')
 left,right=st.columns([2.1,1],gap='large')
 with left:
  with st.container(border=True):
   st.markdown('**Diffraction pattern**');fig=go.Figure(go.Scatter(x=t,y=v,mode='lines',line=dict(color='#2464a2',width=1.5),hovertemplate='2theta %{x:.3f} deg<br>Intensity %{y:.3g}<extra></extra>'));fig.update_layout(template='plotly_white',height=440,margin=dict(l=55,r=15,t=12,b=45),xaxis_title='2theta (degrees)',yaxis_title='Intensity (a.u.)',dragmode='zoom',font=dict(color='#42566b'),xaxis=dict(showgrid=False),yaxis=dict(gridcolor='#e8edf3'));st.plotly_chart(fig,width='stretch',config={'displaylogo':False,'scrollZoom':True})
  with st.container(border=True):
   st.markdown('**Crystal-system scores**');order=np.argsort(q);fig=go.Figure(go.Bar(x=q[order]*100,y=[names[i] for i in order],orientation='h',marker_color=['#2464a2' if i==best else '#cbd8e5' for i in order],text=[f'{q[i]:.1%}' for i in order],textposition='auto'));fig.update_layout(template='plotly_white',height=275,margin=dict(l=12,r=18,t=8,b=35),xaxis=dict(range=[0,105],title='Model score (%)'),font=dict(color='#42566b'));st.plotly_chart(fig,width='stretch',config={'displayModeBar':False})
 with right:
  with st.container(border=True):
   st.markdown('<div class="eyebrow">01 / Predicted target symmetry</div><div class="result">'+names[best]+'</div>',unsafe_allow_html=True);st.metric('Relative class score',f'{q[best]:.2%}');st.progress(float(q[best]));st.caption('Uncalibrated score among three supported classes; not a probability of correctness.')
   st.caption('Other crystal systems are not supported by this head.')
   if not demo and coverage < cfg['min_observed_training_coverage']:st.warning('Coverage below the development cohort; prediction is a screening hint only.')
  with st.container(border=True):
   st.markdown('<div class="eyebrow">02 / Spectrum familiarity</div>',unsafe_allow_html=True);st.markdown('<div class="status '+('alert' if flag else '')+'">'+('Review recommended' if flag else 'No distance flag (exploratory)')+'</div>',unsafe_allow_html=True);st.metric('Feature distance',f'{distance:.3f}');st.caption(f'Exploratory threshold: {threshold:.3f}');st.caption('Unfamiliar spectrum may reflect impurities, coexistence or unfamiliar chemistry.' if flag else 'No anomaly flag does not establish phase purity.')
  with st.container(border=True):
   st.markdown('**Analysis report**');report=dict(sample=label,training_example=demo,prediction=names[best],relative_class_score=float(q[best]),confidence_calibrated=False,supported_classes=names,head_version=cfg['version'],coverage=coverage,anomaly_flag=bool(flag),distance=distance,threshold=threshold,scores=dict(zip(names,map(float,q))));st.download_button('Export JSON report',json.dumps(report,indent=2),'piezoai_report.json','application/json');st.caption('Research deployment. O/T/R classification only; no calibrated unknown-class rejection or phase-purity guarantee.')
except Exception as e:st.error(str(e))
