"""Opt-in cached Validation candidate: exact existing forwards/metric inputs.

Bounded groups of device-resident probabilities eliminate per-batch host
synchronization; same frozen batch size, model mode, FP32/BF16 policy and order.
No new rendering, scoring of held-out data, or change to selection criteria.
"""
import numpy as np
import torch


def cached_probabilities(model, left, right, *, batch_size=16, device="cuda",
                         use_bf16=False, max_inflight=4, budget_check=None,
                         optimized=True):
    device=torch.device(device)
    if left.shape!=right.shape or len(left)==0 or left.ndim!=2 or left.shape[1]!=3501:
        raise ValueError("Invalid paired Validation arrays")
    if batch_size!=16 or not 1<=max_inflight<=8:
        raise ValueError("Frozen Validation batch16 and bounded queue required")
    if left.dtype!=np.float32 or right.dtype!=np.float32:
        raise ValueError("Frozen Validation float32 required")
    chunks=[];pending=[]
    previous=model.training
    model.eval()
    try:
        with torch.inference_mode():
            for at in range(0,len(left),batch_size):
                if budget_check is not None:budget_check()
                n=min(batch_size,len(left)-at)
                if optimized and device.type=="cuda":
                    # One copy from mmap into pinned staging, not pageable then pinned.
                    a=torch.empty((n,3501),dtype=torch.float32,pin_memory=True)
                    b=torch.empty_like(a,pin_memory=True)
                    np.copyto(a.numpy(),left[at:at+n])
                    np.copyto(b.numpy(),right[at:at+n])
                    x1=a.to(device,non_blocking=True)
                    x2=b.to(device,non_blocking=True)
                else:
                    x1=torch.from_numpy(np.array(left[at:at+n],copy=True))
                    x2=torch.from_numpy(np.array(right[at:at+n],copy=True))
                    if device.type=="cuda":
                        x1=x1.pin_memory().to(device,non_blocking=True)
                        x2=x2.pin_memory().to(device,non_blocking=True)
                    else:x1=x1.to(device);x2=x2.to(device)
                with torch.autocast("cuda",dtype=torch.bfloat16,
                    enabled=use_bf16 and device.type=="cuda" and torch.cuda.is_bf16_supported()):
                    a=model(x1)["logits"]
                    b=model(x2)["logits"]
                p=0.5*(torch.softmax(a.float(),-1)+torch.softmax(b.float(),-1))
                if optimized:
                    pending.append(p)
                    if len(pending)>=max_inflight:
                        chunks.append(torch.cat(pending,dim=0).cpu().numpy())
                        pending=[]
                else:chunks.append(p.cpu().numpy())
            if pending:chunks.append(torch.cat(pending,dim=0).cpu().numpy())
    finally:model.train(previous)
    result=np.concatenate(chunks,axis=0)
    if result.shape!=(len(left),7) or not np.isfinite(result).all():
        raise RuntimeError("Invalid Validation probabilities")
    return result
