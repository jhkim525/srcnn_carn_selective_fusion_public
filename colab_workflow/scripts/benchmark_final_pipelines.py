"""0801 고정 크기에서 FP32 추론·결합 지연시간과 GPU 할당량을 측정한다."""
from pathlib import Path
import hashlib
import json
import io
import zipfile
import sys
import subprocess
import time
import gc
import numpy as np
from PIL import Image
import torch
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
BASE = ROOT/"outputs/final_stability_v1"
cp = ROOT/"configs/final_evaluation_stability_v1.json"
assert hashlib.sha256(cp.read_bytes()).hexdigest()=="73febdb2f593cc10f20e4bfdbbd27b72ad4f1b23a4164602f44ab22b112f0754"
config = json.loads(cp.read_text())
if not torch.cuda.is_available():
    raise RuntimeError("GPU 연결이 필요합니다.")
if "T4" not in torch.cuda.get_device_name(0):
    raise RuntimeError("같은 Tesla T4 환경에서 실행하세요.")
REPO = ROOT/"external/CARN-pytorch"
assert subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip()==config["models"]["carn"]["code_commit"]
subprocess.run(["git","-C",str(REPO),"diff","--exit-code","HEAD","--","carn/model"],check=True)
for name in ("srcnn","carn"):
    assert hashlib.sha256(Path(config["models"][name]["path"]).read_bytes()).hexdigest()==config["models"][name]["sha256"]
sys.path.insert(0,str(REPO/"carn"))
from model.carn import Net
# Disk reading and decoding happen outside the timed region.
with zipfile.ZipFile(ROOT/"data/archives/DIV2K_valid_LR_bicubic_X4.zip") as archive:
    content = archive.read("DIV2K_valid_LR_bicubic/X4/0801x4.png")
with Image.open(io.BytesIO(content)) as im:
    assert im.mode=="RGB"
    array = np.array(im,dtype=np.float32)/255
host_rgb = torch.from_numpy(array).permute(2,0,1).unsqueeze(0).contiguous()
assert tuple(host_rgb.shape)==(1,3,339,510)
def to_y(t):
    return (16+65.481*t[:,0:1]+128.553*t[:,1:2]+24.966*t[:,2:3])/255
# Match evaluation: SRCNN Y conversion and bicubic interpolation are CPU FP32.
host_y = to_y(host_rgb)
bench_srcnn = SRCNN().float()
bench_srcnn.load_state_dict(torch.load(config["models"]["srcnn"]["path"],map_location="cpu",weights_only=True)["model_state_dict"],strict=True)
bench_carn = Net(multi_scale=True,group=1).float()
bench_carn.load_state_dict(torch.load(config["models"]["carn"]["path"],map_location="cpu",weights_only=True),strict=True)
bench_srcnn,bench_carn = bench_srcnn.cuda().eval(),bench_carn.cuda().eval()
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False

def pipeline(method):
    a=b=None
    with torch.inference_mode(),torch.autocast(device_type="cuda",enabled=False):
        if method!="carn_only":
            up = F.interpolate(host_y,size=(1356,2040),mode="bicubic",align_corners=False,antialias=False)
            a = bench_srcnn(up.cuda(),padded=True).cpu().clamp(16/255,235/255)
        if method!="srcnn_only":
            raw = bench_carn(host_rgb.cuda(),4).cpu()
            b = to_y(raw.clamp(0,1)).clamp(16/255,235/255)
        if method=="srcnn_only":
            result = a
        elif method in ("carn_only","dual_constant_carn"):
            result = b
        else:
            alpha = 0.5 if method=="dual_equal_blend" else config["masks"]["6"]["blend_alpha_srcnn"]
            result = alpha*a.double()+(1-alpha)*b.double()
    return result

methods = ["srcnn_only","carn_only","dual_equal_blend","dual_fixed_blend","dual_constant_carn"]
# Warm up every path before interleaved repeated measurements.
for method in methods:
    for _ in range(3):
        out = pipeline(method)
        del out
    torch.cuda.synchronize()
    print(f"Warmup: {method} OK",flush=True)
gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
records = {name:[] for name in methods}
rng = np.random.default_rng(20261123)
for repeat in range(10):
    for method in rng.permutation(methods).tolist():
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        out = pipeline(method)
        torch.cuda.synchronize()
        ms = (time.perf_counter()-start)*1000
        peak = torch.cuda.max_memory_allocated()
        assert tuple(out.shape)==(1,1,1356,2040) and torch.isfinite(out).all().item()
        records[method].append({"milliseconds":ms,"baseline_allocated_mib":baseline/2**20,
            "peak_total_allocated_mib":peak/2**20,"peak_increment_mib":(peak-baseline)/2**20})
        del out
    print(f"Measurement rounds: {repeat+1}/10",flush=True)
summary = {}
for method in methods:
    r = records[method]
    times = np.array([v["milliseconds"] for v in r])
    summary[method] = {"median_ms":float(np.median(times)),"p25_ms":float(np.quantile(times,.25)),
        "p75_ms":float(np.quantile(times,.75)),"max_peak_total_allocated_mib":max(v["peak_total_allocated_mib"] for v in r),
        "max_peak_increment_mib":max(v["peak_increment_mib"] for v in r),"repeats":r}
report = {"config_sha256":hashlib.sha256(cp.read_bytes()).hexdigest(),"image_id":"0801","lr_shape":list(host_rgb.shape),
    "gpu":torch.cuda.get_device_name(0),"pytorch_version":str(torch.__version__),"cuda_version":torch.version.cuda,
    "warmups_per_method":3,"repeats_per_method":10,"measurement_order":"seeded interleaving",
    "timing_scope":"CPU decoded RGB/Y to CPU final Y; CPU bicubic, H2D/D2H, FP32 models, clipping and FP64 blend included; disk I/O, decoding, model loading, HR and scoring excluded",
    "memory_scope":"both benchmark models resident; preexisting notebook allocations may remain; total and per-call increment reported; not isolated deployment memory",
    "constant_rule_scope":"dual_constant_carn runs both full models then selects CARN; frozen constant image/patch rules need no Sobel. Their optimized execution is carn_only; no learned routing speedup claimed",
    "limitations":"single fixed development image and hardware session; not final60 average latency",
    "results":summary}
path = BASE/"benchmark_0801.json"
temp = path.with_suffix(".json.tmp")
temp.write_text(json.dumps(report,indent=2),encoding="utf-8");temp.replace(path)
print("Benchmark image: 0801, LR 510x339, T4")
for method,r in summary.items():
    print(f"{method}: median={r['median_ms']:.3f} ms, peak total={r['max_peak_total_allocated_mib']:.1f} MiB, peak increment={r['max_peak_increment_mib']:.1f} MiB")
print(f"Report: {path}")
del bench_srcnn,bench_carn
