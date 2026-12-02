"""Attention-output calibration helpers for codec-native readers."""
import math
import torch
from reader_training import rope_low

def projection_gram(directory, layer, heads, head_dim, device):
    """Read the frozen output projection and form W_h.T @ W_h for each head."""
    from safetensors import safe_open

    key = f'blocks.{layer}.self_attn.o.weight'
    for shard in sorted(directory.glob('*.safetensors')):
        with safe_open(shard, framework='pt', device='cpu') as weights:
            if key in weights.keys():
                weight = weights.get_tensor(key).to(device=device, dtype=torch.float32)
                blocks = weight.reshape(weight.shape[0], heads, head_dim).transpose(0, 1)
                return blocks.transpose(1, 2) @ blocks
    raise ValueError(f'Missing {key} in safetensors checkpoint directory {directory}')


def risks(group,cases,gram=None,mean_residual=False):
    device = gram.device if gram is not None else torch.device('cuda')
    t={k:v.to(device).float() if k!='indices' else v.to(device) for k,v in group.items() if k!='heads'}
    numerator=torch.zeros(40,device=device);denominator=torch.zeros_like(numerator)
    query_count = 0
    with torch.no_grad():
        for c in cases:
            q=c['q_pre'].to(device).float();k=c['k_pre'].to(device).float();v=c['v'].to(device).float()
            ql=torch.einsum('bhqd,hde->bhqe',q,t['q_reduce']);kl=torch.einsum('bhkd,hde->bhke',k,t['k_affine'])
            qp=rope_low(ql,c['q_positions'].to(device),c['grid_sizes'].to(device),c['freqs'].to(device),c['frame_seqlen'],t['indices'])
            kp=rope_low(kl,c['k_positions'].to(device),c['grid_sizes'].to(device),c['freqs'].to(device),c['frame_seqlen'],t['indices'])
            logits=qp@kp.transpose(-1,-2)/math.sqrt(128)
            teacher=c['q_native'].to(device).float()@c['k_native'].to(device).float().transpose(-1,-2)/math.sqrt(128)
            vo=torch.einsum('bhkd,hde->bhke',v,t['v_affine'])
            out=torch.einsum('bhqe,hed->bhqd',logits.softmax(-1)@vo,t['lift'])
            if mean_residual:
                out+=v.mean(2,keepdim=True)-torch.einsum('bhqe,hed->bhqd',vo.mean(2,keepdim=True),t['lift'])
            target=teacher.softmax(-1)@v
            if 'current_lse' in c:
                offset=math.log(c['history_token_count']/logits.shape[-1])
                ms=torch.sigmoid(torch.logsumexp(logits,-1)+offset-c['current_lse'].to(device))
                mt=torch.sigmoid(torch.logsumexp(teacher,-1)+offset-c['current_lse'].to(device))
                current=c['current_out'].to(device).float()
                out=out*ms[...,None]+current*(1-ms[...,None])
                target=target*mt[...,None]+current*(1-mt[...,None])
            error=out-target
            if gram is None:
                numerator+=error.square().sum((0,2,3));denominator+=target.square().sum((0,2,3))
            else:
                numerator+=torch.einsum('bhqd,hde,bhqe->h',error,gram,error)
                query_count += error.shape[0] * error.shape[2]
    if gram is not None:
        return (numerator.clamp_min(0) / query_count).cpu().tolist()
    return (numerator/denominator.clamp_min(1e-12)).cpu().tolist()

def protect_sink(case,frames):
    if not frames or 'current_lse' not in case:return case
    mask=case['k_positions'] < frames*int(case['frame_seqlen'])
    if not bool(mask.any()):return case
    if bool(mask.all()):raise ValueError('No low history after calibration protection')
    c=dict(case)
    q=case['q_native'].float().cuda()
    k=case['k_native'][:,:,mask].float().cuda();v=case['v'][:,:,mask].float().cuda()
    logits=q@k.transpose(-1,-2)/math.sqrt(128)
    # Uniformly sampled protected keys estimate their full branch mass.
    n=min(frames*int(case['frame_seqlen']),case['history_token_count'])
    lse=torch.logsumexp(logits,-1)+math.log(n/k.shape[2])
    out=logits.softmax(-1)@v
    current_lse=case['current_lse'].cuda().float()
    total=torch.logaddexp(lse,current_lse)
    c['current_out']=(out*(lse-total).exp()[...,None]+case['current_out'].cuda().float()*(current_lse-total).exp()[...,None]).cpu()
    c['current_lse']=total.cpu()
    for field in ('k_pre','k_native','v'):c[field]=case[field][:,:,~mask]
    c['k_positions']=case['k_positions'][~mask]
    c['history_token_count']=case['history_token_count']-n
    c['calibration_sink_frames']=frames
    return c
