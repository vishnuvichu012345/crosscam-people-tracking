import numpy as np


class GlobalIDManager:
    """Assigns the same global ID to the same person across cameras using ReID embeddings."""

    def __init__(self, match_threshold=0.6, max_age_sec=120.0, ema_alpha=0.9,
                 visible_sec=1.0, debug=False,min_embs=5):
        self.match_threshold = match_threshold
        self.max_age_sec = max_age_sec
        self.ema_alpha = ema_alpha
        self.visible_sec = visible_sec
        self.debug = debug
        self.gallery = {}        # gid -> {"emb", "last_seen", "last_cam", "cams"}
        self.track_to_gid = {}   # (cam, track_id) -> gid
        self.journey = []        # (gid, cam, time) when a person enters a camera
        self.decisions = []      # debug lines explaining each new-track decision
        self.next_gid = 1
        self.min_embs = min_embs
        self.pending = {}        # (cam, track_id) -> embeddings collected before deciding

    def _forget_old(self, now):
        old = [g for g, p in self.gallery.items() if now - p["last_seen"] > self.max_age_sec]
        for g in old:
            del self.gallery[g]
        self.track_to_gid = {k: g for k, g in self.track_to_gid.items() if g in self.gallery}

    def _new_person(self, emb, cam, now):
        gid = self.next_gid
        self.next_gid += 1
        self.gallery[gid] = {"emb": emb.copy(), "last_seen": now, "last_cam": cam, "cams": {cam}}
        return gid

    def update(self, cam, track_id, emb, now, box_height=None):
        key = (cam, track_id)

        if key in self.track_to_gid:
            gid = self.track_to_gid[key]
            p = self.gallery[gid]
            # big crops (>=200 px tall) count fully, small ones count less
            quality = 1.0 if box_height is None else min(1.0, box_height / 200.0)
            w = (1 - self.ema_alpha) * quality
            avg = (1 - w) * p["emb"] + w * emb
            p["emb"] = avg / (np.linalg.norm(avg) + 1e-6)
            p["last_seen"], p["last_cam"] = now, cam
            return gid

        # New track: score it against everyone in the gallery
        
        # New track: collect a few embeddings first, then decide on their average
        pend = self.pending.setdefault(key, [])
        pend.append(emb)
        if len(pend) < self.min_embs:
            return None
        emb = np.mean(pend, axis=0)
        emb = emb / (np.linalg.norm(emb) + 1e-6)
        del self.pending[key]
        
        
        self._forget_old(now)
        candidates = []
        skipped = []
        for gid, p in self.gallery.items():
            if p["last_cam"] == cam and now - p["last_seen"] < self.visible_sec:
                skipped.append(gid)          # same-camera rule
                continue
            candidates.append((float(np.dot(emb, p["emb"])), gid))
        candidates.sort(reverse=True)
        best_sim, best_gid = candidates[0] if candidates else (-1.0, None)

        if best_gid is not None and best_sim >= self.match_threshold:
            gid = best_gid
            p = self.gallery[gid]
            p["last_seen"], p["last_cam"] = now, cam
            p["cams"].add(cam)
            decision = "MATCH"
        else:
            gid = self._new_person(emb, cam, now)
            decision = "NEW  "

        self.track_to_gid[key] = gid
        self.journey.append((gid, cam, now))

        if self.debug:
            top = ", ".join(f"G{g}:{s:.2f}" for s, g in candidates[:3]) or "nobody to compare"
            skip = f"  skipped(same cam): {skipped}" if skipped else ""
            line = (f"[t={now:6.1f}s] Cam{cam} T{track_id} -> {decision} G{gid}"
                    f"   top: {top}{skip}")
            print(line)
            self.decisions.append(line)
        return gid

    def get_gid(self, cam, track_id):
        return self.track_to_gid.get((cam, track_id))