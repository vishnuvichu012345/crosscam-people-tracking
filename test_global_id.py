import numpy as np
from global_id import GlobalIDManager

rng = np.random.default_rng(0)

def norm(v):
    return v / np.linalg.norm(v)

def looks_like(base, noise=0.3):
    """A slightly different view of the same person."""
    return norm(base + noise * rng.normal(size=256) / 16)

alice, bob = norm(rng.normal(size=256)), norm(rng.normal(size=256))
m = GlobalIDManager(match_threshold=0.6, min_embs=1)

g1 = m.update(cam=0, track_id=5, emb=looks_like(alice), now=0.0)   # Alice in camera 0
g2 = m.update(cam=0, track_id=9, emb=looks_like(bob), now=0.5)     # Bob in camera 0
g3 = m.update(cam=1, track_id=3, emb=looks_like(alice), now=10.0)  # Alice walks into camera 1
g4 = m.update(cam=2, track_id=7, emb=looks_like(bob), now=15.0)    # Bob walks into camera 2

print("Alice cam0:", g1, "| Alice cam1:", g3)
print("Bob   cam0:", g2, "| Bob   cam2:", g4)
assert g1 == g3, "Alice should keep her global ID across cameras"
assert g2 == g4, "Bob should keep his global ID across cameras"
assert g1 != g2, "Alice and Bob must have different global IDs"
print("Journey log:", [(gid, cam) for gid, cam, _ in m.journey])
# Alice's camera-0 track 5 ends; track 6 starts at the same spot 0.3s later, seen from behind
m.seen(0, 5, 20.0, (100, 100, 50, 150))
m.seen(0, 6, 20.3, (105, 100, 50, 150))
g5 = m.update(cam=0, track_id=6, emb=looks_like(alice, noise=1.5), now=20.3)
print("Alice after track break:", g5)
assert g5 == g1, "A broken track at the same spot should re-link to Alice"
print("All tests passed")