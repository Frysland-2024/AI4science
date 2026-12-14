from pathlib import Path
import sys,json,hashlib,torch,numpy as np,py_compile
R=Path(__file__).resolve().parents[1];D=R/"deployments"/"PiezoAI_v1.0.0"
sys.path.insert(0,str(R/"xrd_robustness"/"src"))
from xrd_robustness.gen4.model import Gen4MultiTaskModel,Gen4ModelConfig
from xrd_robustness.gen4.piezo_four_class_head import PiezoLinearHead4,CLASSES
cfg=json.loads((D/"deployment.json").read_text())
for key in ("encoder_path","head_path"):
 p=D/cfg[key];assert p.is_file(),p
 assert hashlib.sha256(p.read_bytes()).hexdigest()==cfg[key.replace("_path","_sha256")]
receipt=json.loads((R/"docs/state/piezoai_current.json").read_text(encoding="utf-8"))
assert hashlib.sha256((D/"deployment.json").read_bytes().replace(b"\r\n",b"\n")).hexdigest()==receipt["deployment_config_sha256"]
assert tuple(cfg["classes"])==CLASSES
h=PiezoLinearHead4(D/cfg["head_path"],cfg["head_sha256"])
assert h.classes==CLASSES and len(CLASSES)==4
ck=torch.load(D/cfg["encoder_path"],map_location="cpu",weights_only=False)
m=Gen4MultiTaskModel(Gen4ModelConfig(backbone="resnet18_mt"))
m.load_state_dict(ck["model"],strict=True);m.eval();m.requires_grad_(False);torch.set_num_threads(2)
x=torch.zeros((2,3500),dtype=torch.float32)
x[:,200:220]=torch.tensor(np.hanning(20),dtype=torch.float32)
with torch.inference_mode():z=m(x)
feat=z["features"].numpy();scores=h.scores(feat)
assert scores.shape==(2,4) and np.isfinite(scores).all() and np.allclose(scores.sum(1),1,atol=1e-6)
assert np.all(scores>=0)
py_compile.compile(str(D/"app.py"),doraise=True)
print(json.dumps({"encoder_loaded":True,"head_loaded":True,"feature_shape":list(feat.shape),"scores_shape":list(scores.shape),"class_order":CLASSES,"scores_sum":scores.sum(1).tolist(),"app_syntax":"PASS"},indent=2))
