from pathlib import Path
import json,hashlib,shutil
root=Path(__file__).resolve().parents[1]
deploy=root/"deployments"/"PiezoAI_v1.0.0"
hashes=json.loads((deploy/"artifact_hashes.json").read_text())
cfg={
 "version":"PiezoAI4-v1.0.0",
 "encoder_path":"gen4_v31_encoder.pt",
 "encoder_sha256":hashes["gen4_v31_encoder.pt"],
 "head_path":"piezoai_four_class_head.npz",
 "head_sha256":hashes["piezoai_four_class_head.npz"],
 "min_observed_training_coverage":0.8571428571428571,
 "classes":["orthorhombic","tetragonal","trigonal","cubic"],
 "status":"research_deployment"
}
(deploy/"deployment.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
src=(root/"scripts"/"piezoai_app.py").read_text(encoding="utf-8")
src=src.replace("from xrd_robustness.gen4.piezo_linear_head import PiezoLinearHead, verify_sha256, CLASSES","from xrd_robustness.gen4.piezo_four_class_head import PiezoLinearHead4 as PiezoLinearHead, verify_sha256, CLASSES")
src=src.replace("head=PiezoLinearHead(cfg[\"head_path\"],cfg[\"head_sha256\"])","head=PiezoLinearHead(cfg[\"head_path\"],cfg[\"head_sha256\"])")
src=src.replace("ref=np.load(D/'risk_reference.npz');rf=ref['features'];groups=ref['groups'];f=torch.nn.functional.normalize(z['features'],dim=1).numpy()[0];distance=max(0.,float(1-(rf@f).max()));threshold=float(np.quantile([max(0.,float(1-(rf[groups!=groups[j]]@rf[j]).max())) for j in range(len(rf))],.95));flag=distance>threshold","flag=None;distance=None;threshold=None")
src=src.replace("st.caption('Uncalibrated score among three supported classes; not a probability of correctness.')","st.caption('Uncalibrated relative score among four supported classes; not a probability of correctness.')")
src=src.replace("st.caption('Other crystal systems are not supported by this head.')","st.caption('Supported systems: orthorhombic, tetragonal, trigonal and cubic. Other systems are outside this model.')")
start="  with st.container(border=True):\n   st.markdown('<div class=\"eyebrow\">02 / Spectrum familiarity</div>',unsafe_allow_html=True);st.markdown('<div class=\"status '+"
i=src.find(start)
if i<0: raise SystemExit("OOD panel start not found")
end_marker="  with st.container(border=True):\n   st.markdown('**Analysis report**');"
j=src.find(end_marker,i)
if j<0: raise SystemExit("report panel marker not found")
src=src[:i]+src[j:]
src=src.replace("confidence_calibrated=False,supported_classes=names,head_version=cfg['version'],coverage=coverage,anomaly_flag=bool(flag),distance=distance,threshold=threshold,scores=dict(zip(names,map(float,q)))","confidence_calibrated=False,supported_classes=names,head_version=cfg['version'],coverage=coverage,scores=dict(zip(names,map(float,q))),deployment_status='research_preview_not_independent_validation'")
src=src.replace("st.caption('Research deployment. O/T/R classification only; no calibrated unknown-class rejection or phase-purity guarantee.')","st.caption('Research deployment. Four-system screening only; scores are uncalibrated. No unknown-class rejection or phase-purity guarantee.')")
src=src.replace("O / T / R only","O / T / R / C")
(deploy/"app.py").write_text(src,encoding="utf-8")
print(json.dumps({"app":str(deploy/"app.py"),"config":cfg,"contains_old_three_class": "O / T / R only" in src,"has_ood_reference": "risk_reference.npz" in src},indent=2))
