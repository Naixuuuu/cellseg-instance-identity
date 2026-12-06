"""Generate figures with gpt-image-2 through the ddshub relay.

Why direct instead of through dsh's built-in image tool: dsh ships exactly one
image provider (OpenRouter) and its API module calls chat.completions with
`modalities`. ddshub answers that route with HTTP 400. ddshub does, however,
implement the standard OpenAI images endpoint, verified by a live call:

    POST https://www.ddshub.cc/v1/images/generations
    {"model": "gpt-image-2", ...}  ->  200, b64_json present

So this script talks to that endpoint directly. Model is pinned to gpt-image-2.

Usage
-----
    python gen_figure_gptimage.py <spec.json>

where spec.json is
    {"out": "path/to.png", "prompt": "....", "size": "1536x1024"}

or, for a batch,
    {"jobs": [{"out": ..., "prompt": ..., "size": ...}, ...]}
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request

MODEL = "gpt-image-2"          # pinned: do not substitute another model
ENDPOINT = "https://www.ddshub.cc/v1/images/generations"
CRED = os.path.join(os.path.expanduser("~"), ".dsh", ".credentials.yaml")

# Cloudflare fronts ddshub and answers the default Python urllib User-Agent with
# HTTP 403 / error code 1010. A browser-like UA is accepted; verified by a live
# call. Do not remove this header.
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")


def api_key() -> str:
    """The IMAGE token. The two ddshub tokens are not interchangeable:

    DDSHUB_API_KEY        -> text/chat models (gpt-6-astra, gpt-5.6-*)
    DDSHUB_IMAGE_API_KEY  -> image models only (gpt-image-2, gpt-image-1.5)

    Verified by probe: the text token is rejected by /v1/images/generations, and
    the image token is rejected by chat/completions with 404 "token is not
    associated with this model".
    """
    k = os.environ.get("DDSHUB_IMAGE_API_KEY")
    if k:
        return k
    with open(CRED, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("DDSHUB_IMAGE_API_KEY:"):
                return line.split(":", 1)[1].strip()
    raise SystemExit("DDSHUB_IMAGE_API_KEY not found in env or %s" % CRED)


def generate(prompt: str, size: str, quality: str = "high",
             image_path: str | None = None) -> bytes:
    """Text-to-image, or image editing when image_path is given.

    Editing posts multipart/form-data to /v1/images/edits with the source image,
    which is the OpenAI-compatible route ddshub exposes.
    """
    if image_path:
        return _edit(prompt, size, quality, image_path)

    body = json.dumps({
        "model": MODEL,
        "prompt": prompt,
        "n": 1,
        "size": size,
        "quality": quality,
    }).encode("utf-8")
    req = urllib.request.Request(
        ENDPOINT,
        data=body,
        headers={
            "Authorization": "Bearer %s" % api_key(),
            "Content-Type": "application/json",
            "User-Agent": UA,
        },
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            payload = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:800]
        raise SystemExit("HTTP %d from ddshub: %s" % (e.code, detail))
    dt = time.time() - t0

    item = payload["data"][0]
    if item.get("b64_json"):
        raw = base64.b64decode(item["b64_json"])
    elif item.get("url"):
        with urllib.request.urlopen(item["url"], timeout=300) as r:
            raw = r.read()
    else:
        raise SystemExit("no image in response: %s" % list(item.keys()))
    print("    %.1fs, %d bytes" % (dt, len(raw)))
    return raw


def _edit(prompt: str, size: str, quality: str, image_path: str) -> bytes:
    boundary = "----dshfigureboundary"
    parts = []

    def field(name, value):
        parts.append(("--%s\r\n" % boundary).encode())
        parts.append(('Content-Disposition: form-data; name="%s"\r\n\r\n' % name).encode())
        parts.append(str(value).encode("utf-8"))
        parts.append(b"\r\n")

    field("model", MODEL)
    field("prompt", prompt)
    field("n", 1)
    field("size", size)
    if quality:
        field("quality", quality)

    with open(image_path, "rb") as fh:
        blob = fh.read()
    parts.append(("--%s\r\n" % boundary).encode())
    parts.append(('Content-Disposition: form-data; name="image[]"; filename="in.png"\r\n').encode())
    parts.append(b"Content-Type: image/png\r\n\r\n")
    parts.append(blob)
    parts.append(b"\r\n")
    parts.append(("--%s--\r\n" % boundary).encode())

    body = b"".join(parts)
    req = urllib.request.Request(
        ENDPOINT.replace("/generations", "/edits"),
        data=body,
        headers={
            "Authorization": "Bearer %s" % api_key(),
            "Content-Type": "multipart/form-data; boundary=%s" % boundary,
            "User-Agent": UA,
        },
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            payload = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:800]
        raise SystemExit("HTTP %d from ddshub (edits): %s" % (e.code, detail))
    print("    %.1fs" % (time.time() - t0))
    item = payload["data"][0]
    if item.get("b64_json"):
        raw = base64.b64decode(item["b64_json"])
    elif item.get("url"):
        with urllib.request.urlopen(item["url"], timeout=300) as r:
            raw = r.read()
    else:
        raise SystemExit("no image in edit response: %s" % list(item.keys()))
    return raw


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    jobs = spec.get("jobs") or [spec]

    print("model: %s   endpoint: %s" % (MODEL, ENDPOINT))
    for i, job in enumerate(jobs, 1):
        out = job["out"]
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        print("[%d/%d] %s" % (i, len(jobs), out))
        raw = generate(job["prompt"], job.get("size", "1536x1024"),
                       job.get("quality", "high"),
                       image_path=job.get("edit_from"))
        with open(out, "wb") as fh:
            fh.write(raw)
        print("    wrote %s" % out)


if __name__ == "__main__":
    main()
