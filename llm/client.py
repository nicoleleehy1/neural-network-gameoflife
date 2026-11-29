"""A small OpenRouter client with an on-disk cache.

Every answer is cached by (model, effort, prompt), so rerunning the scoring or
adding a model never pays for a call twice. Reads OPENROUTER_API_KEY from the
environment; nothing else is configured.
"""

import hashlib
import json
import os
import time
import urllib.error
import urllib.request

URL = "https://openrouter.ai/api/v1/chat/completions"
CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "llm", "cache")


def _key(model, effort, prompt):
    h = hashlib.sha256(json.dumps([model, effort, prompt]).encode()).hexdigest()
    return h[:24]


def ask(model, prompt, effort=None, max_tokens=64000, retries=4):
    """One question, one answer. Returns a dict with the text, token counts
    and cost in dollars as OpenRouter reports them.

    A cached answer that ran out of tokens is asked again if this call allows
    more of them than the cached one did."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, _key(model, effort, prompt) + ".json")
    if os.path.exists(path):
        with open(path) as fh:
            old = json.load(fh)
        if old.get("finish") != "length" or old.get("max_tokens", 24000) >= max_tokens:
            return old

    body = {"model": model, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "usage": {"include": True}}
    if effort:
        body["reasoning"] = {"effort": effort}
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"],
                 "Content-Type": "application/json",
                 "X-Title": "life weight reading"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                data = json.load(r)
            break
        except (OSError, ValueError, urllib.error.URLError) as e:  # resets, cut bodies
            if attempt == retries - 1:
                return {"text": "", "error": str(e), "cost": 0.0}
            time.sleep(5 * 2 ** attempt)
    if "choices" not in data:
        return {"text": "", "error": json.dumps(data)[:500], "cost": 0.0}
    u = data.get("usage", {})
    out = {"model": model, "effort": effort, "max_tokens": max_tokens,
           "text": data["choices"][0]["message"].get("content") or "",
           "finish": data["choices"][0].get("finish_reason"),
           "prompt_tokens": u.get("prompt_tokens"),
           "completion_tokens": u.get("completion_tokens"),
           "cost": u.get("cost", 0.0)}
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    return out
