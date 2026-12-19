"""One interface for every model used in RWE-Q v3: 'opus' / 'sonnet' / 'haiku' = clean Claude CLI (no tools, no memory, neutral system prompt); 'q27' = Qwen3.8-27B and 'q14' = Qwen3-14B on the local vLLM servers (thinking off)."""
import sys, os, time, requests
sys.path.insert(0, "/path/to/cli_helpers"); import claude_clean as cc
PORT = {"q27": 8079, "q14": 8077}; _ID = {}; ERRLOG = os.path.dirname(os.path.abspath(__file__)) + "/out/gq3/claude_errors.log"
def ask(prompt, model="opus", temp=0.7, mx=1500, timeout=900):
    if model not in PORT:
        for k in range(5):   # the CLI returns an empty text when it is rate-limited: wait and retry, and keep the error text for the log
            try: o = cc.call(prompt, model, timeout=timeout)
            except Exception as e: o = {"text": "", "err": repr(e)[:300]}
            if o.get("text"): return o["text"]
            with open(ERRLOG, "a") as f: f.write(time.strftime("%H:%M:%S ") + model + " try " + str(k) + " | " + str(o.get("err", ""))[:300].replace("\n", " ") + "\n")
            time.sleep(30 * (k + 1))
        return ""
    port = PORT[model]
    if model not in _ID: _ID[model] = requests.get(f"http://localhost:{port}/v1/models", timeout=10).json()["data"][0]["id"]
    for _ in range(3):
        try:
            r = requests.post(f"http://localhost:{port}/v1/chat/completions", json=dict(model=_ID[model], messages=[dict(role="user", content=prompt)], temperature=temp, max_tokens=mx, chat_template_kwargs=dict(enable_thinking=False)), timeout=600)
            return r.json()["choices"][0]["message"]["content"] or ""
        except Exception: pass
    return ""
