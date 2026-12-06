import re
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "/workspace/outputs/run.log"
pat = re.compile(r"\[t=\s*([\d.]+)s\] Cam(\d+) T(\d+) -> (MATCH|NEW)\s+G(\d+)\s+top: (.*?)(?:\s+skipped|$)")

matches, news = [], 0
for line in open(path):
    m = pat.search(line)
    if not m:
        continue
    t, cam, trk, kind, gid, top = m.groups()
    if kind == "NEW":
        news += 1
        continue
    scores = [float(s) for s in re.findall(r"G\d+:(-?[\d.]+)", top)]
    best = scores[0]
    second = scores[1] if len(scores) > 1 else 0.0
    matches.append((best - second, float(t), int(cam), int(trk), int(gid), best, second))

print(f"MATCH: {len(matches)}   NEW: {news}")
clear = [m for m in matches if m[0] >= 0.2]
medium = [m for m in matches if 0.1 <= m[0] < 0.2]
risky = [m for m in matches if m[0] < 0.1]
print(f"clear (gap >= 0.20): {len(clear)}   medium (0.10-0.20): {len(medium)}   risky (< 0.10): {len(risky)}")

print("\nRisky matches to check in the video (sorted by time):")
for gap, t, cam, trk, gid, best, second in sorted(risky, key=lambda m: m[1]):
    print(f"  t={t:6.1f}s  Camera {cam}  T{trk} -> G{gid}   best {best:.2f}  runner-up {second:.2f}  gap {gap:.2f}")