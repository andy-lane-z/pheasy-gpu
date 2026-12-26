"""Ball-and-stick pictures of crystals, with numpy only.

    scene = Scene()
    scene.sphere(center, radius, color)
    scene.stick(a, b, radius, color_a, color_b)
    scene.arrow(a, b, radius, color)
    pic = scene.render(look(direction, up), px_per_A=60)
    pic.draw(ax)                     # axes in Angstrom of the picture plane
    ax.plot(*pic.xy(points).T)       # overlay at three-dimensional positions

Orthographic projection.  Every sphere, cylinder and cone is intersected exactly with the line of sight of each
pixel, so there is no triangle mesh.  Shading: one key light with a soft shadow map, a sky light darkened in the
gaps between atoms (screen-space ambient occlusion), a thin dark rim at every edge, and a haze that grows with depth.
"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import to_rgb

FAR = -1e6


def look(direction, up=(0, 0, 1)) -> np.ndarray:
    """Rotation whose rows are the picture's right, up and toward-the-viewer axes.

    direction: from the crystal to the viewer, Cartesian.
    """
    w = np.asarray(direction, float)
    w = w / np.linalg.norm(w)
    u = np.cross(np.asarray(up, float), w)
    u /= np.linalg.norm(u)
    return np.array([u, np.cross(w, u), w])


def turn(R, about: str, deg: float) -> np.ndarray:
    """R followed by a rotation in the picture frame about its 'x', 'y' or 'z' axis."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    M = {"x": [[1, 0, 0], [0, c, -s], [0, s, c]],
         "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
         "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[about]
    return np.array(M) @ R


class Picture:
    def __init__(self, rgba, extent, R):
        self.rgba, self.extent, self.R = rgba, extent, R

    def draw(self, ax, frame=False, **kw):
        ax.imshow(self.rgba, extent=self.extent, interpolation="lanczos", **kw)
        ax.set_aspect("equal")
        if not frame:
            ax.axis("off")

    def xy(self, points):
        return (np.atleast_2d(points) @ self.R.T)[:, :2]


class Scene:
    def __init__(self):
        self.balls, self.rods, self.cones = [], [], []

    def sphere(self, center, radius, color):
        self.balls.append((np.asarray(center, float), float(radius), to_rgb(color)))

    def rod(self, a, b, radius, color):
        self.rods.append((np.asarray(a, float), np.asarray(b, float), float(radius), to_rgb(color)))

    def stick(self, a, b, radius, color_a, color_b=None):
        """A bond; each half has the color of its atom."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        if color_b is None or to_rgb(color_a) == to_rgb(color_b):
            self.rod(a, b, radius, color_a)
        else:
            m = (a + b) / 2
            self.rod(a, m, radius, color_a)
            self.rod(m, b, radius, color_b)

    def arrow(self, a, b, radius, color, head=2.3, length=None):
        """Shaft and head from a to b; length: of the head, in Angstrom."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = np.linalg.norm(b - a)
        h = min(length or 2.2 * head * radius, 0.75 * L)
        m = b - (b - a) * h / L
        self.rod(a, m, radius, color)
        self.cones.append((m, b, head * radius, to_rgb(color)))

    def cell(self, vectors, origin=(0, 0, 0), radius=0.05, color="#555555", repeat=(1, 1, 1)):
        """Edges of a parallelepiped; repeat draws the inner lines of a supercell on its faces as well."""
        v = np.asarray(vectors, float) * np.asarray(repeat)[:, None]
        o = np.asarray(origin, float)
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            for s in (0, 1):
                for t in (0, 1):
                    p = o + s * v[i] + t * v[j]
                    self.rod(p, p + v[k], radius, color)

    # ----------------------------------------------------------------------
    def _bounds(self, R):
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for c, r, _ in self.balls:
            p = R @ c
            lo, hi = np.minimum(lo, p - r), np.maximum(hi, p + r)
        for a, b, r, _ in self.rods + self.cones:
            for p in (R @ a, R @ b):
                lo, hi = np.minimum(lo, p - r), np.maximum(hi, p + r)
        return lo, hi

    def _raster(self, R, x0, y0, nx, ny, step, shade=True):
        """Depth buffer, and normals and colors when shade is set. Pixel (j, i) is at (x0 + i step, y0 + j step)."""
        Z = np.full((ny, nx), FAR, np.float32)
        N = np.zeros((ny, nx, 3), np.float32) if shade else None
        C = np.ones((ny, nx, 3), np.float32) if shade else None

        def window(lo, hi):
            i0, i1 = int(np.ceil((lo[0] - x0) / step)), int((hi[0] - x0) / step) + 1
            j0, j1 = int(np.ceil((lo[1] - y0) / step)), int((hi[1] - y0) / step) + 1
            i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1, nx), min(j1, ny)
            if i1 <= i0 or j1 <= j0:
                return None
            return (slice(j0, j1), slice(i0, i1)), x0 + step * np.arange(i0, i1), (y0 + step * np.arange(j0, j1))[:, None]

        def put(win, z, ok, n, color):
            ok = ok & (z > Z[win])
            Z[win][ok] = z[ok]
            if shade:
                N[win][ok] = np.stack([np.broadcast_to(v, z.shape)[ok] for v in n], -1)
                C[win][ok] = color

        for c, r, col in self.balls:
            p = R @ c
            w = window(p[:2] - r, p[:2] + r)
            if w is None:
                continue
            dx, dy = w[1] - p[0], w[2] - p[1]
            d2 = r * r - dx * dx - dy * dy
            dz = np.sqrt(np.maximum(d2, 0))
            put(w[0], p[2] + dz, d2 > 0, (dx / r, dy / r, dz / r), col)

        for kind, items in (("rod", self.rods), ("cone", self.cones)):
            for a, b, r, col in items:
                A, B = R @ a, R @ b
                L = np.linalg.norm(B - A)
                if L < 1e-9:
                    continue
                u = (B - A) / L
                w = window(np.minimum(A, B)[:2] - r, np.maximum(A, B)[:2] + r)
                if w is None:
                    continue
                k = 0.0 if kind == "rod" else r / L
                px, py, pz = w[1] - A[0], w[2] - A[1], -A[2]
                s0 = px * u[0] + py * u[1] + pz * u[2]              # along the axis, at depth 0
                q = [px - s0 * u[0], py - s0 * u[1], pz - s0 * u[2]]  # across the axis
                e = [-u[2] * u[0], -u[2] * u[1], 1 - u[2] * u[2]]
                rad = r if kind == "rod" else k * (L - s0)
                qa = e[0] ** 2 + e[1] ** 2 + e[2] ** 2 - (k * u[2]) ** 2
                qb = q[0] * e[0] + q[1] * e[1] + q[2] * e[2] + k * rad * u[2] * (kind == "cone")
                qc = q[0] ** 2 + q[1] ** 2 + q[2] ** 2 - rad ** 2
                disc = qb * qb - qa * qc
                if abs(qa) > 1e-9:
                    root = np.sqrt(np.maximum(disc, 0))
                    for sign in (1, -1):
                        t = (-qb + sign * root) / qa
                        s = s0 + t * u[2]
                        ok = (disc > 0) & (s >= 0) & (s <= L)
                        m = [q[i] + t * e[i] for i in range(3)]
                        if kind == "cone":
                            m = [m[i] + k * k * (L - s) * u[i] for i in range(3)]
                        ln = np.sqrt(m[0] ** 2 + m[1] ** 2 + m[2] ** 2) + 1e-12
                        put(w[0], t, ok & (m[2] > 0), [v / ln for v in m], col)
                if abs(u[2]) > 1e-6:                                  # flat end facing the viewer
                    S, n = (L, u) if (u[2] > 0 and kind == "rod") else (0.0, -u)
                    if n[2] > 0:
                        t = (S - s0) / u[2]
                        m2 = sum((q[i] + t * e[i]) ** 2 for i in range(3))
                        put(w[0], t, m2 <= r * r, [np.full_like(t, v) for v in n], col)
        return Z, N, C

    def render(self, R, px_per_A=60.0, pad=0.15, ss=2, light=(-0.45, 0.62, 0.75), ambient=0.46, key=0.62, gloss=0.22,
               ao=0.9, ao_radius=1.6, shadow=0.55, rim=0.55, rim_px=1.6, haze=0.0, haze_color="#ffffff"):
        """Picture of the scene. px_per_A: resolution of the result; ss: supersampling."""
        lo, hi = self._bounds(R)
        lo, hi = lo - pad, hi + pad
        nx, ny = (int(np.ceil((hi[i] - lo[i]) * px_per_A)) * ss for i in (0, 1))
        step = 1 / (px_per_A * ss)
        Z, N, C = self._raster(R, lo[0] + step / 2, lo[1] + step / 2, nx, ny, step)
        solid = Z > FAR / 2

        # sky light: darker where neighboring surfaces stand in front (obscurance of McGuire et al., 2011)
        occ = np.zeros_like(Z)
        n_s = 28
        for i in range(n_s):
            r = ao_radius * np.sqrt((i + 0.5) / n_s)
            a = i * 2.399963
            di, dj = int(round(r * np.cos(a) / step)), int(round(r * np.sin(a) / step))
            zz = _shift(Z, dj, di)
            dz = np.where(zz > FAR / 2, zz - Z, -50.0)
            dx, dy = di * step, dj * step
            vn = dx * N[..., 0] + dy * N[..., 1] + dz * N[..., 2]
            occ += np.maximum(vn - 0.02, 0) / (dx * dx + dy * dy + dz * dz + 0.05) * (r + 0.3)
        sky = np.clip(1 - ao * 1.7 * occ / n_s, 0.12, 1)

        # key light and its shadow
        l_dir = np.asarray(light, float) / np.linalg.norm(light)
        lam = np.clip(N @ l_dir.astype(np.float32), 0, 1)
        if shadow > 0:
            lam = lam * (1 - shadow * self._shadow(R, l_dir, Z, solid, lo, step))
        half = l_dir + np.array([0, 0, 1.0])
        half /= np.linalg.norm(half)
        spec = gloss * np.clip(N @ half.astype(np.float32), 0, 1) ** 45 * (lam > 0) * sky
        up = 0.86 + 0.14 * N[..., 1]
        shade = ambient * sky * up + key * lam * (0.35 + 0.65 * sky)
        rgb = np.clip(C * shade[..., None] + spec[..., None], 0, 1)

        # rim at every silhouette and depth step
        if rim > 0:
            w = max(1, int(round(rim_px * ss)))
            drop = np.zeros_like(Z)
            for dj, di in ((w, 0), (-w, 0), (0, w), (0, -w), (w, w), (w, -w), (-w, w), (-w, -w)):
                q = 1.0 if 0 in (dj, di) else 0.7071
                drop = np.maximum(drop, Z - _shift(Z, int(round(dj * q)), int(round(di * q)), fill=FAR))
            rgb *= (1 - rim * np.clip((drop - 0.25) / 0.35, 0, 1))[..., None]
        if haze > 0:
            z = np.where(solid, Z, lo[2])
            f = haze * np.clip((hi[2] - z) / (hi[2] - lo[2]), 0, 1)[..., None]
            rgb = rgb * (1 - f) + np.array(to_rgb(haze_color), np.float32) * f

        a = solid.astype(np.float32)[..., None]
        rgba = np.concatenate([rgb * a, a], -1).reshape(ny // ss, ss, nx // ss, ss, 4).mean((1, 3))
        rgba[..., :3] /= np.maximum(rgba[..., 3:], 1e-6)
        rgba = np.clip(rgba[::-1] * 255 + 0.5, 0, 255).astype(np.uint8)
        return Picture(rgba, (lo[0], hi[0], lo[1], hi[1]), R)

    def _shadow(self, R, l_dir, Z, solid, lo, step):
        """Share of the light that other atoms take away from each pixel, averaged over a few texels."""
        S = look(l_dir, up=(0, 1, 0)) @ R                              # crystal -> light frame
        T = S @ R.T                                                   # picture -> light frame
        a, b = self._bounds(S)
        h = max(step * 1.6, 0.02)
        D, _, _ = self._raster(S, a[0], a[1], int((b[0] - a[0]) / h) + 2, int((b[1] - a[1]) / h) + 2, h, shade=False)
        j, i = np.nonzero(solid)
        P = np.stack([lo[0] + step * (i + 0.5), lo[1] + step * (j + 0.5), Z[j, i]], -1) @ T.T
        u, v = (P[:, 0] - a[0]) / h, (P[:, 1] - a[1]) / h
        s = np.zeros(len(P), np.float32)
        spread = 0.10 / h
        for k in range(12):
            r, t = spread * np.sqrt((k + 0.5) / 12), 2.399963 * k
            x = np.clip(np.rint(u + r * np.cos(t)).astype(int), 0, D.shape[1] - 1)
            y = np.clip(np.rint(v + r * np.sin(t)).astype(int), 0, D.shape[0] - 1)
            s += D[y, x] > P[:, 2] + 0.14
        out = np.zeros(Z.shape, np.float32)
        out[j, i] = s / 12
        return out


def _shift(Z, dj, di, fill=FAR):
    """Z sampled at an offset: result[j, i] = Z[j + dj, i + di]."""
    out = np.full_like(Z, fill)
    ny, nx = Z.shape
    out[max(0, -dj):ny - max(0, dj), max(0, -di):nx - max(0, di)] = \
        Z[max(0, dj):ny - max(0, -dj), max(0, di):nx - max(0, -di)]
    return out


# --------------------------------------------------------------------------
# colors and radii of the elements in the figures (radius in Angstrom, ball-and-stick)
ELEMENTS = {
    "H": ("#f4f4f2", 0.22), "C": ("#4d545c", 0.36), "Si": ("#e3b55e", 0.52), "O": ("#d8453b", 0.34),
    "S": ("#f0c53a", 0.46), "Se": ("#e58a2b", 0.50), "Mo": ("#5b7fb5", 0.62), "W": ("#6b7fa3", 0.64),
    "Mn": ("#8e5fb0", 0.56), "In": ("#9fb3bd", 0.62), "Sr": ("#5fb08c", 0.72), "Ti": ("#7f97b8", 0.50),
    "Na": ("#8d74c9", 0.55), "Cl": ("#7cc36a", 0.62),
}


def bonds(species, positions, cutoffs) -> list[tuple[int, int]]:
    """Pairs closer than cutoffs[(element, element)] (either order); no periodic images."""
    x = np.asarray(positions, float)
    out = []
    for (a, b), rc in cutoffs.items():
        i = np.array([k for k, s in enumerate(species) if s == a])
        j = np.array([k for k, s in enumerate(species) if s == b])
        if not len(i) or not len(j):
            continue
        d = np.linalg.norm(x[i][:, None] - x[j][None], axis=-1)
        for p, q in zip(*np.nonzero((d < rc) & (d > 0.1))):
            if a != b or i[p] < j[q]:
                out.append((int(i[p]), int(j[q])))
    return out


def crystal(species, positions, cutoffs, stick=0.13, scale=1.0, color=None) -> Scene:
    """Scene with one ball per atom and one stick per bond. color(i) overrides the color of atom i."""
    s = Scene()
    col = [(color and color(i)) or ELEMENTS[e][0] for i, e in enumerate(species)]
    for e, x, c in zip(species, positions, col):
        s.sphere(x, ELEMENTS[e][1] * scale, c)
    for i, j in bonds(species, positions, cutoffs):
        s.stick(positions[i], positions[j], stick, col[i], col[j])
    return s
