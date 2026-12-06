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

from pathlib import Path
import hashlib
import json
import subprocess
import sys
import numpy as np
from PIL import Image
import torch.nn as nn
import torch.nn.functional as F
class SRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1,64,9)
        self.conv2 = nn.Conv2d(64,32,1)
        self.conv3 = nn.Conv2d(32,1,5)

    def forward(self,x,padded=False):
        x = F.relu(self.conv1(F.pad(x,(4,4,4,4)) if padded else x))
        x = F.relu(self.conv2(x))
        return self.conv3(F.pad(x,(2,2,2,2)) if padded else x)


ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
DEST = ROOT/"outputs/final_stability_v1"
CONFIG_SHA = "73febdb2f593cc10f20e4bfdbbd27b72ad4f1b23a4164602f44ab22b112f0754"
CORE_SHA = "d0a2bb5908baaf3061db82b9b39e86e0260db22a2a3c71e022812231ab29cd78"

def read(path):
    return json.loads(path.read_text())
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def atomic_json(value,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(path)
config_path = ROOT/"configs/final_evaluation_stability_v1.json"
assert digest(config_path)==CONFIG_SHA
config = read(config_path)
checks = read(DEST/"evaluator_checks.json")
assert checks["status"]=="passed" and checks["config_sha256"]==CONFIG_SHA and checks["core_sha256"]==CORE_SHA
split = read(ROOT/"data/final_split_stability_v1.json")
assert split["config_sha256"]==CONFIG_SHA
ids = [f"{i:04d}" for i in range(841,901)]
assert split["image_ids"]==config["final_ids"]==ids
LOCAL = Path(split["local_data_root"])
if not torch.cuda.is_available():
    raise RuntimeError("GPU 연결이 필요합니다.")
REPO = ROOT/"external/CARN-pytorch"
commit = subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip()
assert commit==config["models"]["carn"]["code_commit"]
subprocess.run(["git","-C",str(REPO),"diff","--exit-code","HEAD","--","carn/model"],check=True)
for name in ("srcnn","carn"):
    assert digest(Path(config["models"][name]["path"]))==config["models"][name]["sha256"]
for mask in config["masks"].values():
    assert mask["image_rule"]==mask["patch_rule"]=={"type":"constant","model":"carn"}
sys.path.insert(0,str(REPO/"carn"))
from model.carn import Net
srcnn = SRCNN().float()
srcnn.load_state_dict(torch.load(config["models"]["srcnn"]["path"],map_location="cpu",weights_only=True)["model_state_dict"],strict=True)
carn = Net(multi_scale=True,group=1).float()
carn.load_state_dict(torch.load(config["models"]["carn"]["path"],map_location="cpu",weights_only=True),strict=True)
srcnn,carn = srcnn.cuda().eval(),carn.cuda().eval()
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
provenance = {"config_sha256":CONFIG_SHA,"core_sha256":CORE_SHA,"pytorch_version":str(torch.__version__),
    "cuda_version":torch.version.cuda,"gpu_name":torch.cuda.get_device_name(0),"carn_commit":commit}
run_path = DEST/"run_environment.json"
if run_path.exists():
    assert read(run_path)==provenance, "기존 최종실행 환경과 다릅니다. 오류를 보내 주세요."
else:
    atomic_json(provenance,run_path)
def rgb(path):
    with Image.open(path) as im:
        assert im.mode=="RGB"
        array = np.array(im,dtype=np.float32)/255
    return torch.from_numpy(array).permute(2,0,1).unsqueeze(0)
def to_y(t):
    return (16+65.481*t[:,0:1]+128.553*t[:,1:2]+24.966*t[:,2:3])/255
CACHE = DEST/"cache"
CACHE.mkdir(parents=True,exist_ok=True)
rows = {"6":[],"96":[]}
for index, entry in enumerate(split["images"],1):
    image_id = entry["image_id"]
    assert image_id==ids[index-1]
    lp = LOCAL/f"DIV2K_valid_LR_bicubic/X4/{image_id}x4.png"
    hp = LOCAL/f"DIV2K_valid_HR/{image_id}.png"
    hashes = {"lr":digest(lp),"hr":digest(hp)}
    assert hashes=={"lr":entry["lr_sha256"],"hr":entry["hr_sha256"]}
    path = CACHE/f"{image_id}.pt"
    if path.exists():
        data = torch.load(path,map_location="cpu",weights_only=True)
        state = "reused"
    else:
        lr,hr = rgb(lp),rgb(hp)
        ly,hy = to_y(lr),to_y(hr)
        assert hy.shape[-2:]==(ly.shape[-2]*4,ly.shape[-1]*4)
        up = F.interpolate(ly,size=hy.shape[-2:],mode="bicubic",align_corners=False,antialias=False)
        with torch.inference_mode(),torch.autocast(device_type="cuda",enabled=False):
            sy = srcnn(up.cuda(),padded=True).cpu()
            cr = carn(lr.cuda(),4).cpu()
        assert torch.isfinite(sy).all().item() and torch.isfinite(cr).all().item()
        data = {"image_id":image_id,"provenance":provenance,"input_sha256":hashes,
            "lr_y":ly,"hr_y":hy,"bicubic_y":up.clamp(16/255,235/255),
            "srcnn_y":sy.clamp(16/255,235/255),"carn_y":to_y(cr.clamp(0,1)).clamp(16/255,235/255)}
        temp = path.with_suffix(".pt.tmp")
        torch.save(data,temp);temp.replace(path)
        del lr,hr,ly,hy,up,sy,cr
        state = "saved"
    assert data["image_id"]==image_id and data["provenance"]==provenance and data["input_sha256"]==hashes
    for name in ("lr_y","hr_y","srcnn_y","carn_y","bicubic_y"):
        assert data[name].dtype==torch.float32 and torch.isfinite(data[name]).all().item()
    for border in (6,96):
        key = str(border)
        result = evaluate_fixed_outputs(data["hr_y"][0,0],data["srcnn_y"][0,0],data["carn_y"][0,0],
            data["bicubic_y"][0,0],tuple(data["lr_y"].shape[-2:]),border,config["masks"][key]["blend_alpha_srcnn"])
        # Frozen rules are constant CARN; no feature-dependent routing occurs.
        for name in ("image_rule","patch_rule"):
            result["sse"][name]=result["sse"]["carn"]
            result["psnr_db"][name]=result["psnr_db"]["carn"]
        row = {"image_id":image_id,"valid_pixels":result["valid_pixels"],"psnr_db":result["psnr_db"]}
        rows[key].append(row)
        atomic_json({"image_id":image_id,"provenance":provenance,**result},DEST/f"border_{border:03d}/{image_id}.json")
    del data,result
    print(f"Final evaluation: {index}/60 {image_id} ({state})",flush=True)
summary = {"provenance":provenance,"image_ids":ids,"masks":{},
    "note":"frozen settings; no retuning. Image/patch rules equal CARN by construction. Inference latency not measured here."}
for key,records in rows.items():
    assert len(records)==60
    names = list(records[0]["psnr_db"])
    means = {n:math.fsum(r["psnr_db"][n] for r in records)/60 for n in names}
    summary["masks"][key]={"mean_psnr_db":means,"images":records}
    print(f"HR border {key}: final mean PSNR")
    for name in names:
        print(f"  {name}: {means[name]:.6f} dB")
    print(f"  Fixed blend minus CARN: {means['fixed_blend']-means['carn']:+.6f} dB")
path = DEST/"summary.json"
atomic_json(summary,path)
print("Evaluated final images: 60/60")
print(f"Summary: {path}")
del srcnn,carn
