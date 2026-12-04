import json
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import phase2_campaign as campaign
import phase2_delivery as delivery

def test_single_approval_pins_every_input_and_derives_receipts(tmp_path):
    files={}
    for key in ('budget','stage0','source_snapshot','manifest','inputs','provenance','labels'):
        p=tmp_path/key
        p.write_text(key)
        files[key]={'path':key,'sha256':delivery.sha256(p)}
    path=tmp_path/'campaign.json'
    obj={'schema':'v11-phase2-campaign-v1','approved':True,'approved_by':'fixture',
         'date':'test','stages':campaign.STAGES,'files':files}
    path.write_text(json.dumps(obj))
    row,paths=campaign.verify_campaign(path)
    assert paths['budget']==tmp_path/'budget'
    receipt=tmp_path/'receipt.json'
    campaign.write_derived(receipt,{'stage':'final'},path,row)
    assert delivery.read(receipt)['authorization_source']=='derived_from_single_owner_campaign'
    assert delivery.read(receipt)['campaign_sha256']==delivery.sha256(path)
    with pytest.raises(RuntimeError,match='differs'):
        campaign.write_derived(receipt,{'stage':'test'},path,row)
    paths['budget'].write_text('changed')
    with pytest.raises(RuntimeError,match='budget'):
        campaign.verify_campaign(path)

def test_campaign_no_implicit_execution_authorization(tmp_path):
    p=tmp_path/'campaign.json'
    p.write_text(json.dumps({'schema':'v11-phase2-campaign-v1','approved':False}))
    with pytest.raises(RuntimeError,match='owner-approved'):
        campaign.verify_campaign(p)
