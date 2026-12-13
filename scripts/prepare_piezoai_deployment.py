from pathlib import Path
import shutil, hashlib, json
ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/"deployments"/"PiezoAI_v1.0.0"
DEST.mkdir(parents=True,exist_ok=True)
sources={
 "gen4_v31_encoder.pt": ROOT/"_local/gen4_checkpoint_rescue_20261213/gen42_feature_repair_v31_pilot/candidate_v31.pt",
 "piezoai_four_class_head.npz": ROOT/"_local/piezo_four_system_v094_20261213/candidate_four_system_head_v094.npz",
}
for name,src in sources.items():
 assert src.is_file(), f"Missing source: {src}"
 shutil.copy2(src,DEST/name)
manifest={name:hashlib.sha256((DEST/name).read_bytes()).hexdigest() for name in sources}
(DEST/"artifact_hashes.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
print(json.dumps({"destination":str(DEST),"artifacts":manifest},indent=2))
