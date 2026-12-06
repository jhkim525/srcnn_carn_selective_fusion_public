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

# 인공 영상으로 경계 조건을 확인한다. 최종 이미지를 읽지 않는다.
from pathlib import Path
import hashlib
import json
ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
config_path = ROOT/"configs/final_evaluation_stability_v1.json"
config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
assert config_sha == "73febdb2f593cc10f20e4bfdbbd27b72ad4f1b23a4164602f44ab22b112f0754"
reports = []
for border,lh,lw in ((6,33,35),(96,65,67)):
    truth = torch.full((lh*4,lw*4),0.5,dtype=torch.float32)
    # Complementary known errors in a checkerboard of LR32 patches.
    a,b = truth.clone(),truth.clone()
    for y in range(0,lh,32):
        for x in range(0,lw,32):
            region = (slice(y*4,min(y+32,lh)*4),slice(x*4,min(x+32,lw)*4))
            if (y//32+x//32)%2==0:
                a[region] += 0.01
                b[region] += 0.04
            else:
                a[region] += 0.04
                b[region] += 0.01
    result = evaluate_fixed_outputs(truth,a,b,truth+0.03,(lh,lw),border,0.03)
    assert result["empty_patches"] > 0
    assert result["valid_pixels"] == (lh*4-2*border)*(lw*4-2*border)
    expected = float((torch.tensor(0.51,dtype=torch.float32).double()-0.5).square())*result["valid_pixels"]
    assert math.isclose(result["sse"]["patch_oracle"],expected,rel_tol=1e-10,abs_tol=1e-8)
    zero = evaluate_fixed_outputs(truth,a,b,truth,(lh,lw),border,0)
    one = evaluate_fixed_outputs(truth,a,b,truth,(lh,lw),border,1)
    assert zero["sse"]["fixed_blend"] == zero["sse"]["carn"]
    assert one["sse"]["fixed_blend"] == one["sse"]["srcnn"]
    tied = evaluate_fixed_outputs(truth,a,a,truth,(lh,lw),border,0.03)
    assert math.isclose(tied["sse"]["patch_oracle"],tied["sse"]["carn"],abs_tol=1e-8)
    perfect = evaluate_fixed_outputs(truth,truth,truth,truth,(lh,lw),border,0.03)
    assert perfect["sse"]["patch_oracle"]==0 and math.isinf(perfect["psnr_db"]["patch_oracle"])
    reports.append({"border_hr":border,"valid_pixels":result["valid_pixels"],
        "valid_patches":result["valid_patches"],"empty_patches":result["empty_patches"],"checks":"passed"})
    print(f"HR border {border}: remainder/empty patches, aggregation, oracle composite, blend endpoints, ties, zero SSE: OK")
# Invalid shapes, NaN and masks with no valid pixels must be rejected.
t = torch.full((8,8),0.5)
bad = t.clone(); bad[0,0] = float("nan")
invalid = [(t,t,t,t,(2,2),4,0.03),(t,t[:7],t,t,(2,2),0,0.03),(t,bad,t,t,(2,2),0,0.03)]
for args in invalid:
    try:
        evaluate_fixed_outputs(*args)
    except ValueError:
        pass
    else:
        raise AssertionError("잘못된 입력이 거부되지 않았습니다.")
print("Invalid shape / NaN / empty mask rejection: OK")
CORE_SHA256 = "d0a2bb5908baaf3061db82b9b39e86e0260db22a2a3c71e022812231ab29cd78"

path = ROOT/"outputs/final_stability_v1/evaluator_checks.json"
path.parent.mkdir(parents=True,exist_ok=True)
record = {"config_sha256":config_sha,"core_sha256":CORE_SHA256,"pytorch_version":str(torch.__version__),
    "cases":reports,"invalid_input_checks":3,"status":"passed","final_images_read":False}
temp = path.with_suffix(".json.tmp")
temp.write_text(json.dumps(record,indent=2),encoding="utf-8")
temp.replace(path)
print("Evaluator checks: ALL PASSED")
print("Final images read: False")
print(f"Report: {path}")
