"""Drive the Kaggle/Colab box through the local colab-hub, without pasting code by hand.

  box.py push                    copy lax/, experiments/, tests/ to /kaggle/working/lae
  box.py run "<python>"          run python in the notebook kernel and print its output
  box.py sh "<shell>"            run a shell command on the box
  box.py pull [subdir ...]       copy results/ (or some of its subfolders) back: this is the off-box checkpoint

Run with the colab-mcp tool's python, which has fastmcp. One scratch cell per LAEBOX_SLOT is reused.
"""
import asyncio
import base64
import io
import json
import os
import pathlib
import re
import sys
import tarfile

from fastmcp import Client

HUB = "http://127.0.0.1:47821/mcp"
ROOT = pathlib.Path(__file__).resolve().parents[1]
TAG = "# lae-box scratch cell: " + os.environ.get("LAEBOX_SLOT", "main")  # one cell per slot, so callers do not race


async def run(code: str) -> str:
    async with Client(HUB, timeout=3600) as c:
        cells = json.loads((await c.call_tool("get_cells", {})).content[0].text)["cells"]
        cid = next((x["id"] for x in cells if "".join(x.get("source") or []).startswith(TAG)), None)
        src = f"{TAG}\n{code}"
        if cid is None:
            r = await c.call_tool("add_code_cell", {"cellIndex": len(cells), "code": src})
            cid = json.loads(r.content[0].text)["newCellId"]
        else:
            await c.call_tool("update_cell", {"cellId": cid, "content": src})
        out = json.loads((await c.call_tool("run_code_cell", {"cellId": cid})).content[0].text)["outputs"]
    text = ""
    for o in out:
        text += "".join(o.get("text") or (o.get("data") or {}).get("text/plain") or [])
        if o.get("output_type") == "error":
            text += re.sub(r"\x1b\[[0-9;]*m", "", "\n".join(o.get("traceback") or [o.get("evalue", "")]))
    return text


SH = "import subprocess as _s\n_r=_s.run({c!r},shell=True,capture_output=True,text=True)\nprint((_r.stdout+_r.stderr)[-12000:])"


def main() -> None:
    cmd, *args = sys.argv[1:]
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if cmd == "run":
        print(asyncio.run(run(args[0])))
    elif cmd == "sh":
        print(asyncio.run(run(SH.format(c=args[0]))))
    elif cmd == "push":
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as t:
            for d in ("lax", "experiments", "tests", "results"):
                for p in sorted((ROOT / d).rglob("*.py") if d != "results" else (ROOT / d).rglob("manifest_*.json")):
                    data = p.read_bytes().replace(b"\r\n", b"\n")
                    info = tarfile.TarInfo(p.relative_to(ROOT).as_posix())
                    info.size = len(data)
                    t.addfile(info, io.BytesIO(data))
        b = base64.b64encode(buf.getvalue()).decode()
        print(asyncio.run(run(
            "import base64,io,tarfile,os\nos.makedirs('/kaggle/working/lae',exist_ok=True)\n"
            f"tarfile.open(fileobj=io.BytesIO(base64.b64decode('{b}'))).extractall('/kaggle/working/lae',filter='data')\n"
            f"print('pushed {len(b)} b64 bytes')")))
    elif cmd == "pull":
        text = asyncio.run(run(
            "import base64,io,tarfile,os\n_b=io.BytesIO(); _r='/kaggle/working/lae/results'\n"
            f"with tarfile.open(fileobj=_b,mode='w:gz') as _t:\n  for _d in ({args!r} or os.listdir(_r)): _t.add(_r+'/'+_d,arcname=_d,filter=lambda i: None if '/train' in i.name else i)\n"
            "print('<<'+base64.b64encode(_b.getvalue()).decode()+'>>')"))
        m = re.search(r"<<([A-Za-z0-9+/=]*)>>", text)
        if not m:
            sys.exit("pull failed:\n" + text[-2000:])
        tarfile.open(fileobj=io.BytesIO(base64.b64decode(m[1]))).extractall(ROOT / "results", filter="data")
        print(f"pulled {len(m[1]) // 1024} KB")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
