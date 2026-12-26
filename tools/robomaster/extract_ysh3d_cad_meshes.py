"""Extract the real CATIA assembly of the DJI RoboMaster S1 from the public
ysh3d.com eDrawings 3D previewer (project 542976).

The ysh3d download API requires a logged-in account, but the project page
embeds a public, self-contained eDrawings Web Viewer HTML that contains the
full CATIA assembly.  This script loads that viewer in headless Chrome, waits
for the `edw:ModelLoaded` event, walks the assembly tree and dumps every mesh
leaf (world-space, metres, non-indexed triangles) plus node transforms and
hierarchy metadata.

Outputs (under exports/robomaster_model_cad/):
  raw_nodes/<node_id>.npy   float32 (3*N, 3) world-space triangle vertices
  meshes_meta.json          {'tree': [...], 'meshes': [...]}

Usage:
  .venv-sim\\Scripts\\python.exe tools\\robomaster\\extract_ysh3d_cad_meshes.py
"""
from __future__ import annotations

import base64
import functools
import http.server
import json
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

import numpy as np
from websockets.sync.client import connect

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_ROOT = REPO_ROOT.parent.parent / "exports" / "robomaster_model_cad"
VIEWER_URL = "https://oss.ysh3d.com:8443/apifiles/2024-01/20/k2rlmljotnvk8xw4/index.html"
VIEWER_LOCAL = REPO_ROOT.parent.parent / "ysh_viewer_local" / "index.html"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
CDP_PORT = 9223
HTTP_PORT = 8765

HOOK_JS = r"""(function(){
  var iv = setInterval(function(){
    if (window.jQuery && !window.__yshHooked) {
      window.__yshHooked = true; clearInterval(iv);
      var o = jQuery.fn.on;
      jQuery.fn.on = function(){
        var a = Array.prototype.slice.call(arguments);
        for (var i = 0; i < a.length; i++) {
          if (typeof a[i] === 'function') {
            (function(orig){
              a[i] = function(){
                try { if (arguments[1] && arguments[1].getModel) window.__viewer = arguments[1]; } catch(e) {}
                return orig.apply(this, arguments);
              };
            })(a[i]);
          }
        }
        return o.apply(this, a);
      };
    }
  }, 5);
})();"""


def ensure_viewer_html() -> None:
    if VIEWER_LOCAL.is_file() and VIEWER_LOCAL.stat().st_size > 5_000_000:
        return
    VIEWER_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    print("[extract] downloading public eDrawings viewer HTML ...", flush=True)
    urllib.request.urlretrieve(VIEWER_URL, VIEWER_LOCAL)


def start_static_server() -> http.server.ThreadingHTTPServer:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(VIEWER_LOCAL.parent))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", HTTP_PORT), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def main() -> None:
    ensure_viewer_html()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    raw_dir = OUT_ROOT / "raw_nodes"
    raw_dir.mkdir(parents=True, exist_ok=True)

    httpd = start_static_server()
    ud = os.path.join(os.environ["TEMP"], "ysh_chrome_profile_extract")
    shutil.rmtree(ud, ignore_errors=True)
    proc = subprocess.Popen(
        [
            CHROME, "--headless=new", f"--remote-debugging-port={CDP_PORT}",
            f"--user-data-dir={ud}", "--no-first-run", "--no-default-browser-check",
            "--window-size=1280,900", "--enable-webgl", "--ignore-gpu-blocklist",
            "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        targets = None
        for _ in range(100):
            try:
                targets = json.load(urllib.request.urlopen(f"http://127.0.0.1:{CDP_PORT}/json", timeout=2))
                if targets:
                    break
            except Exception:
                time.sleep(0.2)
        if not targets:
            raise RuntimeError("Chrome CDP endpoint did not start")
        page = [t for t in targets if t["type"] == "page"][0]
        ws = connect(page["webSocketDebuggerUrl"], max_size=None, open_timeout=30)
        seq = {"id": 0}

        def send(method: str, params: dict | None = None) -> dict:
            seq["id"] += 1
            my = seq["id"]
            ws.send(json.dumps({"id": my, "method": method, "params": params or {}}))
            while True:
                msg = json.loads(ws.recv(timeout=300))
                if msg.get("id") == my:
                    return msg

        def ev(expr: str):
            r = send("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
            res = r.get("result", {})
            if "exceptionDetails" in res:
                raise RuntimeError(str(res["exceptionDetails"])[:1200])
            return res.get("result", {}).get("value")

        send("Page.enable")
        send("Runtime.enable")
        send("Page.addScriptToEvaluateOnNewDocument", {"source": HOOK_JS})
        send("Page.navigate", {"url": f"http://127.0.0.1:{HTTP_PORT}/index.html"})
        for _ in range(80):
            if ev("!!window.__viewer"):
                break
            time.sleep(0.5)
        if not ev("!!window.__viewer"):
            raise RuntimeError("viewer object was not captured")
        time.sleep(3.0)

        tree = ev(r"""(() => {
          const hc = window.__viewer.getModel().getHCModel();
          const out = []; const q = [hc.getAbsoluteRootNode()]; const seen = new Set();
          while (q.length) {
            const id = q.shift(); if (seen.has(id)) continue; seen.add(id);
            let children = []; try { children = hc.getNodeChildren(id) || []; } catch (e) {}
            let net = null; try { net = hc.getNodeNetMatrix(id).m; } catch (e) {}
            out.push({id, name: hc.getNodeName(id), type: hc.getNodeType(id),
                      parent: hc.getNodeParent(id), children, net});
            for (const c of children) q.push(c);
          }
          return out;
        })()""")
        print(f"[extract] tree nodes: {len(tree)}", flush=True)
        byid = {r["id"]: r for r in tree}

        def top_of(nid: int) -> str:
            cur = nid
            while cur in byid and byid[cur]["parent"] not in (2, None, -2, 1, 0):
                cur = byid[cur]["parent"]
            return byid.get(cur, {}).get("name", "?")

        meshes = [r for r in tree if r["type"] == 3]
        print(f"[extract] mesh leaves: {len(meshes)}", flush=True)
        meta = []
        total = 0
        for k, m in enumerate(meshes):
            nid = m["id"]
            js = r"""(async () => {
              const hc = window.__viewer.getModel().getHCModel();
              const id = %d; const md = await hc.getNodeMeshData(id);
              const mat = hc.getNodeNetMatrix(id).m; const n = md.faces.vertexCount;
              const pos = new Float32Array(n * 3); let i = 0;
              for (const v of md.faces) {
                const p = v.position;
                pos[i++] = (mat[0]*p[0] + mat[4]*p[1] + mat[8]*p[2] + mat[12]) * 0.001;
                pos[i++] = (mat[1]*p[0] + mat[3+0]*0 + mat[5]*p[1] + mat[9]*p[2] + mat[13]) * 0.001;
                pos[i++] = (mat[2]*p[0] + mat[6]*p[1] + mat[10]*p[2] + mat[14]) * 0.001;
              }
              const u8 = new Uint8Array(pos.buffer); let s = ''; const CH = 0x8000;
              for (let j = 0; j < u8.length; j += CH) s += String.fromCharCode.apply(null, u8.subarray(j, j + CH));
              return {id, n, b64: btoa(s), winding: md.winding, isTwoSided: md.isTwoSided, isManifold: md.isManifold};
            })()""" % nid
            r = ev(js)
            arr = np.frombuffer(base64.b64decode(r["b64"]), dtype=np.float32).reshape(-1, 3).copy()
            np.save(raw_dir / f"{nid}.npy", arr)
            meta.append({
                "id": nid, "name": m["name"], "top": top_of(nid), "parent": m["parent"],
                "n": int(r["n"]), "winding": r["winding"], "isTwoSided": r["isTwoSided"],
                "isManifold": r["isManifold"], "net": m["net"],
                "bbox_min": arr.min(0).tolist(), "bbox_max": arr.max(0).tolist(),
            })
            total += len(arr)
            if k % 10 == 0:
                print(f"[extract] {k:3d}/{len(meshes)} node={nid} top={meta[-1]['top']} verts={len(arr)}", flush=True)
        (OUT_ROOT / "meshes_meta.json").write_text(
            json.dumps({"tree": tree, "meshes": meta}, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print(f"[extract] DONE: {len(meta)} meshes, {total} vertices", flush=True)
    finally:
        try:
            proc.terminate()
        except Exception:
            pass
        httpd.shutdown()


if __name__ == "__main__":
    main()