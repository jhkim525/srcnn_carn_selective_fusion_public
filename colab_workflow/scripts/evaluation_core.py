"""고정된 두 FP32 Y 출력의 공통 FP64 평가. GPU 추론과 분리한다."""
import math
import torch


def evaluate_fixed_outputs(hr_y, srcnn_y, carn_y, bicubic_y, lr_shape, border, alpha, patch=32):
    """2D Y 영상을 평가한다. 입력 예측은 공통 범위로 clipping한다."""
    lh, lw = lr_shape
    if border < 0 or patch <= 0 or not 0 <= alpha <= 1:
        raise ValueError("마스크·격자·가중치 설정이 올바르지 않습니다.")
    tensors = (hr_y, srcnn_y, carn_y, bicubic_y)
    if any(t.ndim != 2 or tuple(t.shape) != (lh*4,lw*4) for t in tensors):
        raise ValueError("LR–HR ×4 크기가 일치하지 않습니다.")
    if any(not torch.isfinite(t).all().item() for t in tensors):
        raise ValueError("유한하지 않은 입력입니다.")
    h,w = hr_y.shape
    if h <= 2*border or w <= 2*border:
        raise ValueError("평가할 유효 픽셀이 없습니다.")
    truth = hr_y.cpu().double()
    a,b,c = (t.cpu().clamp(16/255,235/255).double() for t in tensors[1:])
    mask = torch.zeros_like(truth,dtype=torch.bool)
    mask[border:h-border,border:w-border] = True
    count = int(mask.sum().item())
    ea,eb = a-truth,b-truth
    def sse(pred):
        return (pred[mask]-truth[mask]).square().sum().item()
    singles = {"srcnn":sse(a),"carn":sse(b),"bicubic":sse(c)}
    patches = []
    empty = 0
    composite = b.clone()
    for y in range(0,lh,patch):
        for x in range(0,lw,patch):
            y1,x1 = min(y+patch,lh),min(x+patch,lw)
            region = (slice(y*4,y1*4),slice(x*4,x1*4))
            valid = mask[region]
            n = int(valid.sum().item())
            if n == 0:
                empty += 1
                continue
            da,db = ea[region][valid],eb[region][valid]
            sa,sb = da.square().sum().item(),db.square().sum().item()
            patches.append({"lr_box":[y,x,y1,x1],"valid_pixels":n,
                "srcnn_sse":sa,"carn_sse":sb,"error_cross_sum":(da*db).sum().item()})
            if sa < sb:
                composite[region] = a[region]
    def equal(x,y):
        if not math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-8):
            raise AssertionError(f"SSE 불일치: {x} vs {y}")
    assert sum(p["valid_pixels"] for p in patches)==count
    for name in ("srcnn","carn"):
        equal(math.fsum(p[name+"_sse"] for p in patches),singles[name])
    oracle = math.fsum(min(p["srcnn_sse"],p["carn_sse"]) for p in patches)
    equal(oracle,sse(composite))
    assert oracle <= min(singles["srcnn"],singles["carn"])+1e-8
    cross = math.fsum(p["error_cross_sum"] for p in patches)
    scores = dict(singles)
    for name,t in (("equal_blend",0.5),("fixed_blend",alpha)):
        direct = sse(t*a+(1-t)*b)
        equal(direct,t*t*singles["srcnn"]+(1-t)**2*singles["carn"]+2*t*(1-t)*cross)
        scores[name] = direct
    scores.update(image_oracle=min(singles["srcnn"],singles["carn"]),patch_oracle=oracle)
    psnr = {k:(-10*math.log10(v/count) if v>0 else float("inf")) for k,v in scores.items()}
    return {"border_hr":border,"valid_pixels":count,"valid_patches":len(patches),
        "empty_patches":empty,"sse":scores,"psnr_db":psnr,"patches":patches}
