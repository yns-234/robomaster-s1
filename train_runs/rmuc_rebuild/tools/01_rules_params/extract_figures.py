# Extract official battlefield figures from the two downloaded RMUC rule PDFs.
# Pure stdlib + PIL. No new packages installed (per CONTRACT red line 4).
# Output: staging JPEGs named <pdf>_p<page>_obj<id>_<W>x<H>.jpg, plus a mapping report.
import re, os, zlib, json
from PIL import Image
import io

ROOT = r"D:\robomaster project\train_runs\rmuc_rebuild"
DOCS = {
    "2026": os.path.join(ROOT, "docs", "RMUC2026_rule_manual_V1.4.0.pdf"),
    "2025": os.path.join(ROOT, "docs", "RMUC2025_rule_manual_V2.1.0.pdf"),
}
STAGE = os.path.join(ROOT, "tools", "01_rules_params", "img_stage")
os.makedirs(STAGE, exist_ok=True)

OBJ_RE = re.compile(rb"(\d+)\s+(\d+)\s+obj\b(.*?)\bendobj", re.S)
NUM = rb"(\d+)"

def parse_objs(data):
    objs = {}
    for m in OBJ_RE.finditer(data):
        objs[int(m.group(1))] = m.group(3)
    return objs

def get_dict_param(body, key):
    mm = re.search(rb"/" + key.encode() + rb"\s+(\[.*?\]|\d+\s+\d+\s+R|/[A-Za-z0-9]+)", body, re.S)
    return mm.group(1) if mm else None

def page_image_map(objs):
    # page number -> list of image object ids
    pages = []
    for oid, body in objs.items():
        if b"/Type /Page" in body or b"/Type/Page" in body:
            pages.append(oid)
    pages.sort()
    mapping = {}
    for idx, pid in enumerate(pages, start=1):
        body = objs[pid]
        res = get_dict_param(body, "Resources")
        res_body = body
        if res and re.fullmatch(rb"\d+\s+\d+\s+R", res or b""):
            rid = int(res.split()[0])
            res_body = objs.get(rid, body)
        xobj = re.search(rb"/XObject\s*<<(.*?)>>", res_body, re.S)
        ids = []
        if xobj:
            for rm in re.finditer(rb"/(\w+)\s+(\d+)\s+\d+\s+R", xobj.group(1)):
                ids.append(int(rm.group(2)))
        mapping[idx] = ids
    return mapping

def extract_image(objs, oid):
    body = objs[oid]
    def param(k):
        mm = re.search(rb"/" + k.encode() + rb"\s+(\d+)", body)
        return int(mm.group(1)) if mm else None
    w, h = param("Width"), param("Height")
    filt_m = re.search(rb"/Filter/(\w+)", body)
    filt = filt_m.group(1).decode() if filt_m else "FlateDecode"
    sm = re.search(rb"stream\r?\n(.*?)\r?\nendstream", body, re.S)
    if not sm:
        return None, None
    raw = sm.group(1)
    if filt == "DCTDecode":
        return raw, (w, h)
    # FlateDecode: decompress, reconstruct RGB/gray image via PIL
    try:
        dec = zlib.decompress(raw)
    except Exception as e:
        return ("flate-decomp-fail:%s" % e).encode(), (w, h)
    cs = re.search(rb"/ColorSpace/(\w+)", body)
    cs = cs.group(1).decode() if cs else "DeviceGray"
    bpc = param("BitsPerComponent") or 8
    predictor = 1
    pm = re.search(rb"/Predictor\s+(\d+)", body)
    if pm: predictor = int(pm.group(1))
    ch = 3 if cs == "DeviceRGB" else 1
    mode = "RGB" if ch == 3 else "L"
    try:
        img = Image.frombytes(mode, (w, h), dec)
        buf = io.BytesIO(); img.save(buf, format="JPEG", quality=92)
        return buf.getvalue(), (w, h)
    except Exception as e:
        return ("flate-image-fail:%s" % e).encode(), (w, h)

report = {}
for tag, path in DOCS.items():
    data = open(path, "rb").read()
    objs = parse_objs(data)
    pmap = page_image_map(objs)
    report[tag] = {}
    for pno, ids in pmap.items():
        for oid in ids:
            if oid not in objs:
                continue
            body = objs[oid]
            if b"/Subtype/Image" not in body and b"/Subtype /Image" not in body:
                continue
            raw, wh = extract_image(objs, oid)
            if raw is None or wh is None:
                continue
            w, h = wh
            fname = f"{tag}_p{pno:02d}_obj{oid}_{w}x{h}.jpg"
            fp = os.path.join(STAGE, fname)
            with open(fp, "wb") as f:
                f.write(raw)
            report[tag].setdefault(str(pno), []).append({"obj": oid, "wh": [w, h], "file": fname, "bytes": len(raw)})

print(json.dumps(report, ensure_ascii=False, indent=1))
