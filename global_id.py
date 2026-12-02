import time
import numpy as np


class GlobalIDManager:
    """Assigns the same global ID to the same person across cameras using ReID embeddings."""

    def __init__(self, match_threshold=0.6, max_age_sec=120.0, ema_alpha=0.9, visible_sec=1.0):
        self.match_threshold = match_threshold  # min cosine similarity to call it the same person
        self.max_age_sec = max_age_sec          # forget people not seen for this long
        self.ema_alpha = ema_alpha              # how much of the old average embedding to keep
        self.visible_sec = visible_sec          # "still visible" window for the same-camera rule
        self.gallery = {}                       # gid -> {"emb", "last_seen", "last_cam", "cams"}
        self.track_to_gid = {}                  # (cam, track_id) -> gid
        self.journey = []                       # (gid, cam, time) when a person enters a camera
        self.next_gid = 1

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

    def update(self, cam, track_id, emb, now=None):
        """Call with a normalized embedding for (camera, local track). Returns the global ID."""
        now = time.time() if now is None else now
        key = (cam, track_id)

        # 1. Known track: keep its global ID and refine the person's average embedding
        if key in self.track_to_gid:
            gid = self.track_to_gid[key]
            p = self.gallery[gid]
            avg = self.ema_alpha * p["emb"] + (1 - self.ema_alpha) * emb
            p["emb"] = avg / (np.linalg.norm(avg) + 1e-6)
            p["last_seen"], p["last_cam"] = now, cam
            return gid

        # 2. New track: compare with everyone in the gallery
        self._forget_old(now)
        best_gid, best_sim = None, -1.0
        for gid, p in self.gallery.items():
            # same-camera rule: someone still visible in this camera can't be this new track
            if p["last_cam"] == cam and now - p["last_seen"] < self.visible_sec:
                continue
            sim = float(np.dot(emb, p["emb"]))
            if sim > best_sim:
                best_gid, best_sim = gid, sim

        # 3. Match or create
        if best_gid is not None and best_sim >= self.match_threshold:
            gid = best_gid
            p = self.gallery[gid]
            p["last_seen"], p["last_cam"] = now, cam
            p["cams"].add(cam)
        else:
            gid = self._new_person(emb, cam, now)

        self.track_to_gid[key] = gid
        self.journey.append((gid, cam, now))
        return gid

    def get_gid(self, cam, track_id):
        """Global ID for a track, or None if it has no embedding yet."""
        return self.track_to_gid.get((cam, track_id))