"""Probe why the gpt-6-astra relay call returned null.

The model IS listed in /v1/models for both keys, so "model not in catalog" is not
the explanation the earlier report guessed. This tests the three plausible causes
separately and reports which one holds:

  A. the model answers /v1/chat/completions at all
  B. it answers /v1/responses (the api named in settings.yaml: openai-responses)
  C. the api key matters (old vs new)

No writing to config; read-only probing.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

BASE = "https://www.ddshub.cc/v1"
NEW = "sk-b107a386d487738b97a3337ac41ecc2481a714455f6601af7286c59adaa252f0"
OLD = "sk-283d67ce89d3a3f0013cfb7959425041b2b98cb895424c3100aca56830659206"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")


def post(url, key, payload, timeout=120):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": "Bearer %s" % key,
            "Content-Type": "application/json",
            "User-Agent": UA,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:400]
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, e)


def show(tag, status, body):
    ok = status == 200
    print("  %-34s %s" % (tag, "OK" if ok else "FAIL %s" % status))
    if not ok:
        print("      %s" % body.replace("\n", " ")[:260])


print("A. /v1/chat/completions with gpt-6-astra (new key)")
s, b = post(BASE + "/chat/completions", NEW,
            {"model": "gpt-6-astra", "messages": [{"role": "user", "content": "reply with the single word: ok"}],
             "max_tokens": 16})
show("chat/completions", s, b)
if s == 200:
    try:
        print("      ->", json.loads(b)["choices"][0]["message"]["content"][:80])
    except Exception as e:
        print("      parse:", e)

print("\nB. /v1/responses with gpt-6-astra (the api named in settings.yaml)")
s, b = post(BASE + "/responses", NEW,
            {"model": "gpt-6-astra", "input": "reply with the single word: ok", "max_output_tokens": 16})
show("responses", s, b)
if s == 200:
    print("      ->", b[:160].replace("\n", " "))

print("\nC. same chat call with the OLD key")
s, b = post(BASE + "/chat/completions", OLD,
            {"model": "gpt-6-astra", "messages": [{"role": "user", "content": "reply with the single word: ok"}],
             "max_tokens": 16})
show("chat/completions (old key)", s, b)

print("\nD. a text-only model through /v1/responses (gpt-5.6-luna)")
s, b = post(BASE + "/responses", NEW,
            {"model": "gpt-5.6-luna", "input": "reply with the single word: ok", "max_output_tokens": 16})
show("responses (luna)", s, b)
