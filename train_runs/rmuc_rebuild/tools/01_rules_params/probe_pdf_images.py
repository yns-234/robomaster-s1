# Probe embedded images in official PDFs: object id, filter, size, colorspace, bits.
import re, sys, zlib, os

docs = [
    r"D:\robomaster project\train_runs\rmuc_rebuild\docs\RMUC2026_rule_manual_V1.4.0.pdf",
    r"D:\robomaster project\train_runs\rmuc_rebuild\docs\RMUC2025_rule_manual_V2.1.0.pdf",
]

obj_re = re.compile(rb"(\d+)\s+(\d+)\s+obj\b(.*?)\bendobj", re.S)

for path in docs:
    print("=" * 80)
    print(os.path.basename(path), os.path.getsize(path), "bytes")
    data = open(path, "rb").read()
    n_img = 0
    for m in obj_re.finditer(data):
        body = m.group(3)
        if b"/Subtype" in body and b"/Image" in body:
            n_img += 1
            def grab(key):
                mm = re.search(rb"/" + key + rb"\s+(\[.*?\]|[-+]?\d+(?:\.\d+)?)", body, re.S)
                return mm.group(1)[:60] if mm else b"-"
            w = grab(b"Width"); h = grab(b"Height")
            filt = grab(b"Filter"); cs = grab(b"ColorSpace"); bpc = grab(b"BitsPerComponent")
            print(f"  obj{m.group(1).decode()} W={w.decode()} H={h.decode()} F={filt.decode()} CS={cs.decode()} BPC={bpc.decode()}")
    print("  total image objects:", n_img)
