import numpy as np


def _iou(a, b):
    """Overlap of two boxes (left, top, width, height): 0 = none, 1 = identical."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class GlobalIDManager:
    """Assigns the same global ID to the same person across cameras using ReID embeddings."""

    def __init__(self, match_threshold=0.7, min_margin=0.08, max_age_sec=600.0,
                 ema_alpha=0.9, visible_sec=0.2, min_embs=5,frame_w=1920, frame_h=1080, edge_margin=40,
                 relink_sec=2.0, relink_dist=200.0, relink_threshold=0.7, relink_margin=0.05,
                 dup_iou=0.6, bank_size=5, new_view_sim=0.75, outlier_sim=0.4,
                 debug=False):
        self.match_threshold = match_threshold    # min similarity to call it the same person
        self.min_margin = min_margin              # best must beat runner-up by this much
        self.max_age_sec = max_age_sec            # forget people not seen for this long
        self.ema_alpha = ema_alpha                # how slowly a stored view changes
        self.visible_sec = visible_sec            # a track unseen for this long is dead
        self.min_embs = min_embs                  # embeddings to collect before deciding
        self.relink_sec = relink_sec              # re-link: max gap between old end and new start
        self.relink_dist = relink_dist            # re-link: max distance in pixels (at muxer size)
        self.relink_threshold = relink_threshold  # re-link: lower appearance bar
        self.relink_margin = relink_margin        # re-link refused if someone else looks this much better
        self.dup_iou = dup_iou                    # overlap above this = duplicate track of one person
        self.bank_size = bank_size                # max different views stored per person
        self.new_view_sim = new_view_sim          # below this (but above outlier_sim) = a new view
        self.outlier_sim = outlier_sim            # below this = bad crop, ignored
        self.debug = debug
        self.frame_w, self.frame_h = frame_w, frame_h   # muxer resolution
        self.edge_margin = edge_margin                  # a box this close to the border counts as "at the edge"

        self.gallery = {}       # gid -> {"bank": [views], "last_seen", "last_cam", "cams"}
        self.track_to_gid = {}  # (cam, track_id) -> gid
        self.pending = {}       # (cam, track_id) -> embeddings collected before deciding
        self.track_seen = {}    # (cam, track_id) -> last time the track was seen
        self.track_box = {}     # (cam, track_id) -> last box (left, top, width, height)
        self.track_first = {}   # (cam, track_id) -> (time, x, y) when the track appeared
        self.track_last = {}    # (cam, track_id) -> (x, y) last feet position
        self.journey = []       # (gid, cam, time) when a person enters a camera
        self.decisions = []     # debug lines
        self.next_gid = 1

    # ---------- called every frame ----------
    def seen(self, cam, track_id, now, box=None):
        """Call every frame for every tracked person. box = (left, top, width, height)."""
        key = (cam, track_id)
        self.track_seen[key] = now
        if box is not None:
            self.track_box[key] = box
            x, y = box[0] + box[2] / 2, box[1] + box[3]   # bottom-center = feet
            self.track_first.setdefault(key, (now, x, y))
            self.track_last[key] = (x, y)

    def get_gid(self, cam, track_id):
        """Global ID for a track, or None if it hasn't been decided yet."""
        return self.track_to_gid.get((cam, track_id))

    def similarity(self, gid_a, gid_b):
        """Closest-view similarity between two stored people (for debugging)."""
        if gid_a not in self.gallery or gid_b not in self.gallery:
            return None
        return max(float(np.dot(a, b)) for a in self.gallery[gid_a]["bank"]
                   for b in self.gallery[gid_b]["bank"])

    # ---------- helpers ----------
    def _log(self, line):
        if self.debug:
            print(line)
            self.decisions.append(line)

    def _sim(self, emb, p):
        """Similarity to a person = similarity to their closest stored view."""
        return max(float(np.dot(emb, v)) for v in p["bank"])

    def _forget_old(self, now):
        old = [g for g, p in self.gallery.items() if now - p["last_seen"] > self.max_age_sec]
        for g in old:
            del self.gallery[g]
        self.track_to_gid = {k: g for k, g in self.track_to_gid.items() if g in self.gallery}
        dead = [k for k, t in self.track_seen.items() if now - t > self.max_age_sec]
        for k in dead:
            for d in (self.track_seen, self.track_box, self.track_first, self.track_last, self.pending):
                d.pop(k, None)

    def _new_person(self, emb, cam, now):
        gid = self.next_gid
        self.next_gid += 1
        self.gallery[gid] = {"bank": [emb.copy()], "last_seen": now, "last_cam": cam, "cams": {cam}}
        return gid

    def _busy(self, cam, key, now):
        """People held by another live track in this camera, standing somewhere else."""
        my_box = self.track_box.get(key)
        busy = set()
        for (c, t), g in self.track_to_gid.items():
            if c != cam or (c, t) == key:
                continue
            if now - self.track_seen.get((c, t), -1e9) >= self.visible_sec:
                continue                    # that track is dead
            other = self.track_box.get((c, t))
            if my_box and other and _iou(my_box, other) > self.dup_iou:
                continue                    # almost the same box: a duplicate track of this person
            busy.add(g)
        return busy

    def _relink(self, cam, key, emb, busy):
        """A person whose track in this camera ended just before, where this track began."""
        first = self.track_first.get(key)
        if first is None:
            return None, 0.0
        t0, x0, y0 = first
        best_g, best_s = None, self.relink_threshold
        for (c, t), g in self.track_to_gid.items():
            if c != cam or (c, t) == key or g in busy or g not in self.gallery:
                continue
            gap = t0 - self.track_seen.get((c, t), -1e9)    # old end -> new start
            end = self.track_last.get((c, t))
            if end is None or not (-0.2 <= gap <= self.relink_sec):
                continue
            if np.hypot(end[0] - x0, end[1] - y0) > self.relink_dist:
                continue
            last_box = self.track_box.get((c, t))
            if last_box is not None and self._at_edge(last_box):
                continue    # the old track left the frame: someone entering there isn't a "break"
            s = self._sim(emb, self.gallery[g])
            if s >= best_s:
                best_g, best_s = g, s
        return best_g, best_s
    
    def _at_edge(self, box):
        l, t, w, h = box
        m = self.edge_margin
        return l < m or t < m or l + w > self.frame_w - m or t + h > self.frame_h - m

    # ---------- main entry ----------
    def update(self, cam, track_id, emb, now, box_height=None):
        """Call with a normalized embedding. Returns the global ID, or None while still collecting."""
        key = (cam, track_id)

        # 1. Known track: refine the closest stored view, or store a genuinely new view
        if key in self.track_to_gid:
            gid = self.track_to_gid[key]
            p = self.gallery[gid]
            p["last_seen"], p["last_cam"] = now, cam
            quality = 1.0 if box_height is None else min(1.0, box_height / 200.0)
            sims = [float(np.dot(emb, v)) for v in p["bank"]]
            i = int(np.argmax(sims))
            if sims[i] < self.outlier_sim:
                return gid                  # bad crop (probably covered by someone): ignore it
            if sims[i] < self.new_view_sim and quality >= 0.5 and len(p["bank"]) < self.bank_size:
                p["bank"].append(emb.copy())   # a new kind of view, e.g. the back side
            else:
                w = (1 - self.ema_alpha) * quality
                avg = (1 - w) * p["bank"][i] + w * emb
                p["bank"][i] = avg / (np.linalg.norm(avg) + 1e-6)
            return gid

        # 2. New track: collect a few embeddings, then decide on their average
        pend = self.pending.setdefault(key, [])
        pend.append(emb)
        if len(pend) < self.min_embs:
            return None
        emb = np.mean(pend, axis=0)
        emb = emb / (np.linalg.norm(emb) + 1e-6)
        del self.pending[key]

        self._forget_old(now)
        busy = self._busy(cam, key, now)

        candidates, skipped = [], []
        for gid, p in self.gallery.items():
            if gid in busy:
                skipped.append(gid)
                continue
            candidates.append((self._sim(emb, p), gid))
        candidates.sort(reverse=True)

        # 3. Re-link a track that just broke at the same spot,
        #    unless the new track clearly looks more like someone else
        g, s = self._relink(cam, key, emb, busy)
        if g is not None:
            others = [(s2, g2) for s2, g2 in candidates if g2 != g]
            best_other, other_gid = others[0] if others else (-1.0, None)
            if s >= best_other - self.relink_margin:
                p = self.gallery[g]
                p["last_seen"], p["last_cam"] = now, cam
                self.track_to_gid[key] = g
                self._log(f"[t={now:6.1f}s] Cam{cam} T{track_id} -> RELINK G{g}"
                          f"   sim {s:.2f}  (old track ended nearby)")
                return g
            self._log(f"[t={now:6.1f}s] Cam{cam} T{track_id}    relink to G{g} refused:"
                      f" looks more like G{other_gid} ({best_other:.2f} vs {s:.2f})")

        # 4. Normal matching against everyone not busy
        best_sim, best_gid = candidates[0] if candidates else (-1.0, None)
        second_sim = candidates[1][0] if len(candidates) > 1 else -1.0

        if (best_gid is not None and best_sim >= self.match_threshold
                and best_sim - second_sim >= self.min_margin):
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
        top = ", ".join(f"G{g2}:{s2:.2f}" for s2, g2 in candidates[:3]) or "nobody to compare"
        skip = f"  skipped(same cam): {sorted(skipped)}" if skipped else ""
        self._log(f"[t={now:6.1f}s] Cam{cam} T{track_id} -> {decision} G{gid}   top: {top}{skip}")
        return gid