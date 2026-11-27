"""Build architecture.html (thumbnails + numbers inlined) and render report PNGs with headless Edge.

    python build.py
"""
import json, subprocess
from pathlib import Path
from PIL import Image, ImageChops

HERE = Path(__file__).resolve().parent
CAP = HERE.parents[1]
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

html = (HERE / "architecture.template.html").read_text(encoding="utf-8")
for k, v in json.loads((HERE / "thumbs.json").read_text()).items():
    html = html.replace("{{%s}}" % k, v)
syn = json.loads((CAP / "model" / "checkpoints_multisite" / "report.json").read_text())["synthetic_holdout_by_subset"]
html = html.replace("{{syn}}", json.dumps({k: round(v["auc"], 3) for k, v in syn.items()}))
(HERE / "architecture.html").write_text(html, encoding="utf-8")
# standalone copy with a document skeleton for local rendering
(HERE / "_render.html").write_text('<!doctype html><html data-theme="light"><head><meta charset="utf-8"><style>[hidden]{display:none!important}</style></head><body style="margin:0">'
                                   + html + "</body></html>", encoding="utf-8")


def trim(p, pad=24):
    im = Image.open(p).convert("RGB")
    bg = Image.new("RGB", im.size, im.getpixel((im.width - 1, im.height - 1)))
    box = ImageChops.difference(im, bg).getbbox()
    if box:
        im = im.crop((max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, im.width), min(box[3] + pad, im.height)))
    im.save(p)


url = (HERE / "_render.html").as_uri()
for name, frag, h in (("architecture_full", "", 4200), ("fig1_data", "#data", 900), ("fig2_model", "#model", 1300),
                      ("fig3_cases", "#cases", 900), ("fig4_combinations", "#combos", 1500)):
    out = HERE / f"{name}.png"
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                    f"--window-size=1400,{h}", "--virtual-time-budget=6000", f"--screenshot={out}", url + frag],
                   check=True, capture_output=True)
    trim(out)
    print(name, Image.open(out).size)
