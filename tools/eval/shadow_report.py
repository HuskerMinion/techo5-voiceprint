"""Compare the live model with the shadow model on logged commands.

usage: shadow_report.py commands.jsonl [--since UNIX_TIME]
For every command that has both, prints how often the two models agree on the best-scoring person,
the raw and normalized margin each gives its pick, and how many commands each would name under
VoicePrint's rule. No transcripts are printed.
"""
import argparse
import json


def rule(sc):
    r = sorted(sc.items(), key=lambda kv: -kv[1])
    if not r:
        return None
    lead = r[0][1] - r[1][1] if len(r) > 1 else r[0][1]
    return r[0][0] if r[0][1] >= 0.45 or (r[0][1] >= 0.35 and lead >= 0.10) else None


ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("--since", type=float, default=0)
a = ap.parse_args()
rows = []
for line in open(a.log):
    d = json.loads(line)
    if d.get("at", 0) >= a.since and d.get("shadow", {}).get("scores") and d.get("scores") and not d.get("enroll"):
        rows.append(d)
if not rows:
    raise SystemExit("no commands with shadow scores yet")
agree = named_live = named_shadow = 0
for d in rows:
    live, sh = d["scores"], d["shadow"]["scores"]
    agree += max(live, key=live.get) == max(sh, key=sh.get)
    named_live += rule(live) is not None
    named_shadow += rule(sh) is not None
print(f"{len(rows)} commands; best person agrees {agree}/{len(rows)}; "
      f"named by the rule: live {named_live}, shadow {named_shadow}")
print("at        live pick (raw / norm)           shadow pick (raw / norm)")
for d in rows[-40:]:
    def pick(sc, norm):
        b = max(sc, key=sc.get)
        return f"{b:8} {sc[b]:.2f} / {norm.get(b, float('nan')):6.2f}" if norm else f"{b:8} {sc[b]:.2f}"
    print(f"{int(d['at'])}  {pick(d['scores'], d.get('norm', {})):30}  {pick(d['shadow']['scores'], d['shadow'].get('norm', {}))}")
