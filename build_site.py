#!/usr/bin/env python3
"""把单文件网页构建成适合发布的站点：AZ 权重拆成独立带哈希的二进制，按需加载。

用法：python3 build_site.py [输出目录，默认 dist-misloop]
"""
import base64
import hashlib
import os
import re
import sys

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "意识迷途-可玩版.html")
OUT = sys.argv[1] if len(sys.argv) > 1 else "dist-misloop"

s = open(SRC, encoding="utf-8").read()
os.makedirs(OUT, exist_ok=True)
page = s
files = []
for tag, stub in (("az-weights", "az.bin"), ("v9-weights", "v9.bin")):
    m = re.search(r'<script id="%s" type="text/plain">([A-Za-z0-9+/=]+)</script>' % tag, page)
    if not m:
        raise SystemExit(f"找不到内嵌的 {tag}")
    blob = base64.b64decode(m.group(1))
    h = hashlib.sha256(blob).hexdigest()[:8]
    name = f"{tag.split('-')[0]}-{h}.bin"
    page = page.replace(m.group(0), f"<!-- {tag} 拆成外部文件：{name}（{len(blob):,} 字节） -->")
    page = page.replace(f"fetch('{stub}')", f"fetch('{name}')")
    open(os.path.join(OUT, name), "wb").write(blob)
    files.append((name, len(blob)))

open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(page)
hdr = "/*\n  Cache-Control: public, max-age=60\n"
for name, _ in files:
    hdr += f"\n/{name}\n  Cache-Control: public, max-age=31536000, immutable\n"
open(os.path.join(OUT, "_headers"), "w", encoding="utf-8").write(hdr)
print(f"index.html {len(page.encode()):,} 字节")
for name, n in files:
    print(f"{name} {n:,} 字节")
