import json, sys
src, dst = sys.argv[1], sys.argv[2]
KEYS = ("role", "content", "tool_calls", "name", "tool_call_id")
def norm(m): return {k: m.get(k) for k in KEYS}
with open(src) as f, open(dst, "w") as o:
    for l in f:
        r = json.loads(l)
        r["prompt"] = [norm(m) for m in r["prompt"]]
        r["completions"] = [[norm(m) for m in c] for c in r["completions"]]
        o.write(json.dumps(r, ensure_ascii=True) + "\n")
