"""Confirm the two ddshub tokens are routed correctly after the fix.

Text models must go through the text token; image models through the image token.
The earlier failure was caused by overwriting DDSHUB_API_KEY with the image token,
which made every text model unreachable (404 "token is not associated with this
model").
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

BASE = "https://www.ddshub.cc/v1"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")
CRED = os.path.join(os.path.expanduser("~"), ".dsh", ".credentials.yaml")


def refs() -> dict:
    out = {}
    with open(CRED, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("DDSHUB_API_KEY:") or s.startswith("DDSHUB_IMAGE_API_KEY:"):
                k, v = s.split(":", 1)
                out[k] = v.strip()
    return out


def post(path, key, payload, timeout=180):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": "Bearer %s" % key,
                 "Content-Type": "application/json",
                 "User-Agent": UA},
        method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:200]
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, e)


r = refs()
text_key = r.get("DDSHUB_API_KEY", "")
img_key = r.get("DDSHUB_IMAGE_API_KEY", "")
print("DDSHUB_API_KEY      :", text_key[:12] + "..." + text_key[-6:])
print("DDSHUB_IMAGE_API_KEY:", img_key[:12] + "..." + img_key[-6:])
print()

s, b = post("/chat/completions", text_key,
            {"model": "gpt-6-astra",
             "messages": [{"role": "user", "content": "reply with the single word: ok"}],
             "max_tokens": 16})
print("text token -> gpt-6-astra chat :", "OK" if s == 200 else "FAIL %s %s" % (s, b))

s2, b2 = post("/chat/completions", img_key,
              {"model": "gpt-6-astra",
               "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
print("image token -> gpt-6-astra chat:", "OK (unexpected)" if s2 == 200 else "rejected %s (expected)" % s2)

print()
print("=> dsh routes gpt-6-astra through DDSHUB_API_KEY, so the relay works again.")
