"""Generate the animated 1080p 25fps H.264+AAC demo video for Challenge 2.7.

Renders five continuously animated, pure-white studio scientific acts directly
from verified real Nanosurf DriveAFM and digital-twin outputs on disk:
  1. Animated 3D-styled physical cantilever oscillating above an elastically
     deforming sample, driving the live 35.3 deg tapping bistable hysteresis
     loop and 10 kHz WaveMode 352 kHz ringing force pulse.
  2. Line-by-line sweep of the held-out Nanosurf Diana_C_8.nhf silicon wafer
     paired with the closed-loop Bode phase lock (naive 1.17 deg morphing onto
     0.36 deg with first-order Debye piezo creep) and 3-tier blind error drop.
  3. True 3D perspective studio simulation race on the held-out Diana wafer
     plus disclosed synthetic 4 nm terrace and defect: side-by-side 3D cameras
     with rendered 3D AFM cantilever beams and pyramidal tips comparing Fast
     Constant-Speed (24 um/s) against Causal Control Barrier Function (CBF)
     control, synchronized with a live cross-section profile.
  4. Animated 90,753x active Fisher Information uncertainty collapse under the
     20 nN tip-wear cap alongside 3-mode true physical speedup bars.
  5. Clean reproducibility outro card with one-command execution and author.

Disclosed third-party libraries: numpy, scipy, matplotlib, Pillow, macOS say,
ffmpeg/ffprobe.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as sp_ndi
from scipy import signal as sp_sig

# Zhuang Liu figure palette & typography
C_PURPLE = "#483e8c"
C_BLUE = "#1b76d2"
C_CORAL = "#dc8969"
C_BLACK = "#000000"
C_SUB = "#3a3a3a"
C_GRID = "#d6d6d6"
C_BG = "#ffffff"
C_PANEL = "#f7f8fa"

W_VID, H_VID, FPS = 1920, 1080, 25

CHALLENGE_DIR = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = CHALLENGE_DIR / "outputs"
SUBMISSION_DIR = CHALLENGE_DIR / "submission"

AUTHOR_LINE = "Evan McCulley  \u00b7  ML for Microscopy Hackathon 3 (2026)"

NARRATION_ACTS: List[Dict[str, str]] = [
    {
        "act": "1",
        "title": "Cantilever and Three-Mode Physics",
        "text": (
            "Atomic Force Microscopy feels a surface through a nanoscale tip on a vibrating cantilever. "
            "Our physics digital twin models contact, nonlinear tapping, and ten kilohertz WaveMode in one simulator. "
            "Watch the driven tip oscillate above a deforming surface, tracing the thirty-five degree tapping bistable loop "
            "and capturing cantilever ringing during WaveMode impacts."
        ),
    },
    {
        "act": "2",
        "title": "Held-Out Nanosurf Silicon Validation",
        "text": (
            "To validate against real hardware, we held out an entire unseen operator, Diana, from forty Nanosurf silicon scans. "
            "Because forward and backward scans reverse velocity, unknown surface height cancels in the cross-spectrum. "
            "Adding first-order Debye piezo creep locks the closed-loop Bode phase to zero point three six degrees "
            "and cuts blind trace-to-retrace error by fifty-nine point six percent."
        ),
    },
    {
        "act": "3",
        "title": "Hero 3D AFM Scan Race",
        "text": (
            "Now watch the digital twin scan that held-out silicon wafer with a four nanometer terrace and defect. "
            "On the left, a fast twenty-four micrometer per second scan overshoots the cliff edge, creating large error and force spikes. "
            "On the right, our causal Control Barrier Function controller predicts rising slope from the previous line, "
            "visibly slows the cantilever over the step edge, and accelerates across flat silicon. "
            "It scans nine point nine times faster than a slow baseline with zero parachuting, forty percent lower peak force, "
            "and zero point one nine nanometer error."
        ),
    },
    {
        "act": "4",
        "title": "Active Probe Design and Three-Mode Speedup",
        "text": (
            "On rigid silicon at half a nanonewton, passive topography leaves stiffness and adhesion unidentifiable. "
            "Optimal active probe design vetoes damaging force curves under a twenty nanonewton wear cap "
            "and shrinks parameter uncertainty ninety thousand fold. "
            "Across contact, tapping, and WaveMode nanostructures, causal control gives six point nine to seven point four times "
            "real speedup with zero parachuting."
        ),
    },
    {
        "act": "5",
        "title": "Open and Reproducible",
        "text": (
            "The entire closed-loop pipeline runs in a single pure CPU command with forty-three passing tests, "
            "verified on real Nanosurf measurements, and released openly under the MIT License."
        ),
    },
]


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.edgecolor": C_BLACK,
            "axes.linewidth": 1.6,
            "axes.labelcolor": C_BLACK,
            "xtick.color": C_BLACK,
            "ytick.color": C_BLACK,
            "text.color": C_BLACK,
            "figure.facecolor": C_BG,
            "axes.facecolor": C_BG,
            "savefig.facecolor": C_BG,
            "mathtext.fontset": "stixsans",
        }
    )


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _line_level(z: np.ndarray) -> np.ndarray:
    ny, nx = z.shape
    x = np.linspace(-1.0, 1.0, nx)
    out = np.empty_like(z, dtype=np.float64)
    for i in range(ny):
        c = np.polyfit(x, z[i], 1)
        out[i] = z[i] - (c[0] * x + c[1])
    return out


def _closed_loop_h(
    f_hz: np.ndarray,
    kp: float,
    ki: float,
    bw: float,
    creep_alpha: float = 0.0,
    creep_tau_s: float = 0.0024,
) -> np.ndarray:
    w = 2.0 * np.pi * f_hz
    p = 1.0 / (1.0 + 1j * f_hz / max(bw, 1.0))
    h = np.ones_like(f_hz, dtype=np.complex128)
    nz = np.abs(w) > 1e-12
    l_nz = (kp + ki / (1j * w[nz])) * p[nz]
    if creep_alpha > 0.0:
        c_nz = 1.0 + creep_alpha / (1.0 + 1j * w[nz] * max(creep_tau_s, 1e-6))
        h[nz] = l_nz / (1.0 + l_nz * c_nz)
    else:
        h[nz] = l_nz / (1.0 + l_nz)
    return h


def _compute_diana_bode_from_npz(raw_tr: np.ndarray, raw_rt: np.ndarray, dx: float, v: float) -> Dict[str, np.ndarray]:
    zf = _line_level(raw_tr)
    zb = _line_level(raw_rt)
    scale = max(float(np.std(zf)), 1e-15)
    zf_n = zf / scale
    zb_n = zb / scale
    fs = 1.0 / dx
    k, pff = sp_sig.welch(zf_n, fs=fs, nperseg=128, axis=1)
    _, pbb = sp_sig.welch(zb_n, fs=fs, nperseg=128, axis=1)
    _, pfb = sp_sig.csd(zf_n, zb_n, fs=fs, nperseg=128, axis=1)
    mff = np.mean(pff, axis=0)
    mbb = np.mean(pbb, axis=0)
    mfb = np.mean(pfb, axis=0)
    coh = (np.abs(mfb) ** 2) / np.maximum(mff * mbb, 1e-30)
    f_hz = v * k
    phase_deg = np.degrees(np.unwrap(np.angle(mfb)))
    # Positive lag convention: -arg(S_FB) = 2 * (-arg(H_cl)) > 0
    if np.median(phase_deg[(f_hz > 30) & (f_hz < 300)]) < 0:
        phase_deg = -phase_deg
    mask = (f_hz >= 20.0) & (f_hz <= 650.0) & (coh >= 0.35)
    f_smooth = np.geomspace(20.0, 650.0, 200)
    # Exact Diana critic full-scan parameters from critic_diana_3tier_p1.json
    h_creep = _closed_loop_h(f_smooth, kp=0.1727, ki=2622.3, bw=2500.9, creep_alpha=0.0503, creep_tau_s=0.002404)
    h_naive = _closed_loop_h(f_smooth, kp=0.1727, ki=2622.3, bw=2500.9, creep_alpha=0.0, creep_tau_s=0.002404)
    ph_creep = np.degrees(-2.0 * np.angle(h_creep))
    ph_naive = np.degrees(-2.0 * np.angle(h_naive))
    return {
        "f_obs": f_hz[mask],
        "ph_obs": phase_deg[mask],
        "coh_obs": coh[mask],
        "f_smooth": f_smooth,
        "ph_creep": ph_creep,
        "ph_naive": ph_naive,
    }


def _hex_to_rgb(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


# ---------------------------------------------------------------------------
# True 3D Perspective Studio Wafer + Cantilever Renderer (Act 3)
# ---------------------------------------------------------------------------


class StudioWafer3DRenderer:
    """Fast vectorized 3D perspective Phong-lit wafer + 3D cantilever renderer."""

    def __init__(self, h_nm: np.ndarray, width: int = 860, height: int = 470) -> None:
        self.W = width
        self.H = height
        # Smooth 3x upsample for silky-solid Phong-shaded 3D geometry including steep 4nm cliff
        self.zoom_f = 3
        self.h_hi = sp_ndi.zoom(h_nm.astype(np.float64), (float(self.zoom_f), float(self.zoom_f)), order=3)
        self.ny, self.nx = self.h_hi.shape
        self.h_min = float(np.min(self.h_hi))
        self.h_max = float(np.max(self.h_hi))

        # World coordinates: x in [-1.15, 1.15], y in [-0.72, 0.72], z in [0, 0.42]
        xs = np.linspace(-1.15, 1.15, self.nx)
        ys = np.linspace(-0.72, 0.72, self.ny)
        self.X, self.Y = np.meshgrid(xs, ys)
        self.z_scale = 0.40 / max(self.h_max - self.h_min, 1e-6)
        self.Z = (self.h_hi - self.h_min) * self.z_scale

        # Camera matrix (crisp 3D isometric-perspective studio view, framed cleanly away from HUD boxes)
        elev = math.radians(32.0)
        azim = math.radians(-50.0)
        ca, sa = math.cos(azim), math.sin(azim)
        ce, se = math.cos(elev), math.sin(elev)
        # Camera basis: right, up, forward (toward viewer)
        self.cam_right = np.array([-sa, ca, 0.0], dtype=np.float64)
        self.cam_up = np.array([-se * ca, -se * sa, ce], dtype=np.float64)
        self.cam_fwd = np.array([ce * ca, ce * sa, se], dtype=np.float64)
        self.cam_dist = 4.8
        self.focal = 835.0
        self.cx = width * 0.52
        self.cy = height * 0.54

        # Analytical Phong normals on top surface
        dz_dy, dz_dx = np.gradient(self.Z, ys[1] - ys[0], xs[1] - xs[0])
        nx_v = -dz_dx
        ny_v = -dz_dy
        nz_v = np.ones_like(self.Z)
        nlen = np.sqrt(nx_v * nx_v + ny_v * ny_v + nz_v * nz_v) + 1e-12
        self.nx_n = nx_v / nlen
        self.ny_n = ny_v / nlen
        self.nz_n = nz_v / nlen

        # Studio key + fill + specular illumination
        l1 = np.array([0.45, -0.55, 0.70], dtype=np.float64)
        l1 /= np.linalg.norm(l1)
        l2 = np.array([-0.60, 0.45, 0.65], dtype=np.float64)
        l2 /= np.linalg.norm(l2)
        view = self.cam_fwd / np.linalg.norm(self.cam_fwd)
        half1 = (l1 + view) / np.linalg.norm(l1 + view)

        diff1 = np.clip(self.nx_n * l1[0] + self.ny_n * l1[1] + self.nz_n * l1[2], 0.0, 1.0)
        diff2 = np.clip(self.nx_n * l2[0] + self.ny_n * l2[1] + self.nz_n * l2[2], 0.0, 1.0)
        spec1 = np.clip(self.nx_n * half1[0] + self.ny_n * half1[1] + self.nz_n * half1[2], 0.0, 1.0) ** 26
        self.shade = np.clip(0.36 + 0.54 * diff1 + 0.16 * diff2, 0.0, 1.15)
        self.spec = 0.24 * spec1

        # Pre-project surface grid and pre-bake static wafer base (pedestal + shadow + unscanned silicon)
        u, v, depth = self.project_arrays(self.X, self.Y, self.Z)
        self.U = u
        self.V = v
        self.depth = depth

        # Build sorted back-to-front pixel splat index (vectorized z-buffer!)
        # 2x2 pixel dilation ensures zero pinholes on stretched slopes
        self.ui = np.rint(u).astype(np.int32)
        self.vi = np.rint(v).astype(np.int32)
        self.order = np.argsort(depth.ravel())  # far (smaller dot with cam_fwd) -> near (larger dot)

        # Precompute static studio backdrop with pedestal + crisp shadow
        self.base_rgb = self._bake_pedestal_and_unscanned()

    def project_arrays(
        self, x: np.ndarray, y: np.ndarray, z: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rx = x * self.cam_right[0] + y * self.cam_right[1] + z * self.cam_right[2]
        ry = x * self.cam_up[0] + y * self.cam_up[1] + z * self.cam_up[2]
        rz = x * self.cam_fwd[0] + y * self.cam_fwd[1] + z * self.cam_fwd[2]
        persp = self.focal / np.maximum(self.cam_dist - rz, 0.5)
        u = self.cx + rx * persp
        v = self.cy - ry * persp
        return u, v, rz

    def project_pt(self, x: float, y: float, z: float) -> Tuple[float, float]:
        rx = x * self.cam_right[0] + y * self.cam_right[1] + z * self.cam_right[2]
        ry = x * self.cam_up[0] + y * self.cam_up[1] + z * self.cam_up[2]
        rz = x * self.cam_fwd[0] + y * self.cam_fwd[1] + z * self.cam_fwd[2]
        persp = self.focal / max(self.cam_dist - rz, 0.5)
        return float(self.cx + rx * persp), float(self.cy - ry * persp)

    def _splat_surface(self, img: np.ndarray, color_grid: np.ndarray) -> None:
        flat_u = self.ui.ravel()[self.order]
        flat_v = self.vi.ravel()[self.order]
        flat_c = color_grid.reshape(-1, 3)[self.order]
        W, H = self.W, self.H
        # Dense 3x3 splat guarantees completely solid watertight 3D surface with zero holes
        for dv in (-1, 0, 1):
            vv = flat_v + dv
            mv = (vv >= 0) & (vv < H)
            for du in (-1, 0, 1):
                uu = flat_u + du
                m = mv & (uu >= 0) & (uu < W)
                img[vv[m], uu[m]] = flat_c[m]

    def _bake_pedestal_and_unscanned(self) -> np.ndarray:
        canvas = Image.new("RGB", (self.W, self.H), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)

        z_bot = -0.17
        # Soft contact floor shadow polygon under wafer block
        sh_pts = [
            self.project_pt(-1.18, -0.75, z_bot - 0.02),
            self.project_pt(1.18, -0.75, z_bot - 0.02),
            self.project_pt(1.18, 0.75, z_bot - 0.02),
            self.project_pt(-1.18, 0.75, z_bot - 0.02),
        ]
        draw.polygon([(p[0] + 8, p[1] + 10) for p in sh_pts], fill=(235, 238, 244))

        # Front-right wall (y = -0.72, row 0) and Front-left wall (x = 1.15 or -1.15 depending on azim=-50)
        # With azim=-50 deg, cam_fwd = (+0.55, -0.66, +0.51), so viewer looks at x=+1.15 wall AND y=-0.72 wall!
        # Wall 1: y = -0.72 (row 0)
        top_y0 = [(float(self.U[0, i]), float(self.V[0, i])) for i in range(self.nx)]
        bot_y0 = [self.project_pt(float(self.X[0, i]), -0.72, z_bot) for i in range(self.nx - 1, -1, -1)]
        draw.polygon(top_y0 + bot_y0, fill=(208, 214, 224), outline=(45, 50, 60))

        # Wall 2: x = +1.15 (col -1)
        top_x1 = [(float(self.U[j, -1]), float(self.V[j, -1])) for j in range(self.ny)]
        bot_x1 = [self.project_pt(1.15, float(self.Y[j, -1]), z_bot) for j in range(self.ny - 1, -1, -1)]
        draw.polygon(top_x1 + bot_x1, fill=(182, 190, 204), outline=(45, 50, 60))

        img = np.array(canvas, dtype=np.uint8)

        # Unscanned cool silicon base color (subtle height gradient so 4nm terrace is clearly readable)
        h_norm = np.clip((self.h_hi - self.h_min) / max(self.h_max - self.h_min, 1e-6), 0.0, 1.0)
        base_r = (212.0 + 26.0 * h_norm) * self.shade + 255.0 * self.spec
        base_g = (218.0 + 22.0 * h_norm) * self.shade + 255.0 * self.spec
        base_b = (228.0 + 18.0 * h_norm) * self.shade + 255.0 * self.spec
        color_unscanned = np.stack([base_r, base_g, base_b], axis=-1)
        color_unscanned = np.clip(color_unscanned, 0, 255).astype(np.uint8)
        self._splat_surface(img, color_unscanned)

        # Crisp wafer top border outline
        pil = Image.fromarray(img)
        d2 = ImageDraw.Draw(pil)
        for edge in [
            [(float(self.U[0, i]), float(self.V[0, i])) for i in range(0, self.nx, 2)],
            [(float(self.U[-1, i]), float(self.V[-1, i])) for i in range(0, self.nx, 2)],
            [(float(self.U[j, 0]), float(self.V[j, 0])) for j in range(0, self.ny, 2)],
            [(float(self.U[j, -1]), float(self.V[j, -1])) for j in range(0, self.ny, 2)],
        ]:
            d2.line(edge, fill=(35, 40, 48), width=2)
        return np.array(pil, dtype=np.uint8)

    def precompute_full_overlay_colors(
        self,
        mode: str,
        err_nm_hi: np.ndarray,
        speed_um_hi: np.ndarray | None = None,
    ) -> np.ndarray:
        """Precompute shaded RGB color grid for the scanned surface region."""
        h_norm = np.clip((self.h_hi - self.h_min) / max(self.h_max - self.h_min, 1e-6), 0.0, 1.0)
        if mode == "fast":
            # Clean slate-blue for tracked pixels; vivid coral-red #dc8969 / #d65536 where error/overshoot spikes!
            e_fac = np.clip((np.abs(err_nm_hi) - 0.35) / 1.45, 0.0, 1.0)
            r0 = 175.0 + 25.0 * h_norm
            g0 = 198.0 + 22.0 * h_norm
            b0 = 224.0 + 18.0 * h_norm
            # Coral-terracotta highlight for overshoot / force spike
            r = r0 * (1.0 - e_fac) + 232.0 * e_fac
            g = g0 * (1.0 - e_fac) + 92.0 * e_fac
            b = b0 * (1.0 - e_fac) + 64.0 * e_fac
        else:
            # Causal CBF: crisp blue #1b76d2 on rapid flat silicon -> deep purple #483e8c when braking at cliff!
            assert speed_um_hi is not None
            brake = np.clip((18.0 - speed_um_hi) / 14.0, 0.0, 1.0)
            r = (92.0 + 38.0 * h_norm) * (1.0 - brake) + 96.0 * brake
            g = (166.0 + 30.0 * h_norm) * (1.0 - brake) + 74.0 * brake
            b = (236.0 + 14.0 * h_norm) * (1.0 - brake) + 178.0 * brake

        r = np.clip(r * self.shade + 255.0 * self.spec, 0, 255)
        g = np.clip(g * self.shade + 255.0 * self.spec, 0, 255)
        b = np.clip(b * self.shade + 255.0 * self.spec, 0, 255)
        return np.stack([r, g, b], axis=-1).astype(np.uint8)

    def render_frame(
        self,
        scanned_colors: np.ndarray,
        row_hi: int,
        col_hi: int,
        tip_z_meas_nm: float,
        tip_z_true_nm: float,
        accent_hex: str,
        show_liftoff_gap: bool,
        trail_pts_3d: List[Tuple[float, float, float]],
    ) -> np.ndarray:
        """Composite scanned surface mask + live 3D trail + shaded 3D AFM cantilever & pyramidal tip."""
        img = self.base_rgb.copy()

        # Paint scanned rows up to (row_hi, col_hi) using pre-sorted back-to-front indices
        mask = np.zeros((self.ny, self.nx), dtype=bool)
        if row_hi > 0:
            mask[:row_hi, :] = True
        mask[row_hi, : col_hi + 1] = True
        flat_m = mask.ravel()[self.order]
        if np.any(flat_m):
            fu = self.ui.ravel()[self.order][flat_m]
            fv = self.vi.ravel()[self.order][flat_m]
            fc = scanned_colors.reshape(-1, 3)[self.order][flat_m]
            W, H = self.W, self.H
            for dv in (-1, 0, 1):
                vv = fv + dv
                mv = (vv >= 0) & (vv < H)
                for du in (-1, 0, 1):
                    uu = fu + du
                    m = mv & (uu >= 0) & (uu < W)
                    img[vv[m], uu[m]] = fc[m]

        pil = Image.fromarray(img)
        draw = ImageDraw.Draw(pil)
        acc_rgb = _hex_to_rgb(accent_hex)

        # Draw active scan-line 3D measured tip trajectory ribbon!
        if len(trail_pts_3d) >= 2:
            pts2d = [self.project_pt(px, py, (pz - self.h_min) * self.z_scale + 0.012) for px, py, pz in trail_pts_3d]
            draw.line(pts2d, fill=acc_rgb, width=4)

        # Current 3D tip apex position
        tx = float(self.X[row_hi, col_hi])
        ty = float(self.Y[row_hi, col_hi])
        tz_true = (tip_z_true_nm - self.h_min) * self.z_scale
        # Exaggerate physical liftoff slightly on fast scan only when real error > 0.4 nm so 3D separation is clear
        err_nm = tip_z_meas_nm - tip_z_true_nm
        tz_tip = tz_true + err_nm * self.z_scale * (1.8 if show_liftoff_gap else 1.0)
        tz_tip = max(tz_tip, tz_true - 0.02)

        p_surf = self.project_pt(tx, ty, tz_true)
        p_apex = self.project_pt(tx, ty, tz_tip)

        # Shadow directly beneath tip on wafer surface
        draw.ellipse(
            [p_surf[0] - 8, p_surf[1] - 4, p_surf[0] + 8, p_surf[1] + 4],
            fill=(70, 74, 82),
        )

        # If tip visibly lifts off / overshoots on fast scan, draw vertical separation indicator
        if show_liftoff_gap and abs(err_nm) > 0.55:
            draw.line([p_surf, p_apex], fill=(220, 62, 42), width=3)
            draw.ellipse(
                [p_surf[0] - 11, p_surf[1] - 6, p_surf[0] + 11, p_surf[1] + 6],
                outline=(220, 62, 42),
                width=3,
            )

        # --- Rendered 3D Pyramidal AFM Tip + Silicon Cantilever Beam + Chip Holder ---
        tip_h = 0.28
        tip_w = 0.095
        base_z = tz_tip + tip_h
        # Pyramid base corners in 3D
        b0 = self.project_pt(tx - tip_w, ty - tip_w, base_z)
        b1 = self.project_pt(tx + tip_w, ty - tip_w, base_z)
        b2 = self.project_pt(tx + tip_w, ty + tip_w, base_z)
        b3 = self.project_pt(tx - tip_w, ty + tip_w, base_z)

        # Draw visible pyramid faces (shaded metallic silicon-gold tint with crisp black edges)
        draw.polygon([p_apex, b0, b1], fill=(158, 166, 180), outline=(0, 0, 0))
        draw.polygon([p_apex, b1, b2], fill=(116, 124, 140), outline=(0, 0, 0))
        draw.polygon([p_apex, b3, b0], fill=(195, 202, 214), outline=(0, 0, 0))

        # Cantilever beam extending toward (-x, +y, +z_tilt)
        beam_len = 0.92
        beam_half_w = 0.115
        beam_thick = 0.048
        bend = np.clip(-err_nm * 0.035, -0.06, 0.08)
        cx0, cy0, cz0 = tx - 0.04, ty, base_z
        cx1, cy1, cz1 = tx - beam_len, ty + 0.14, base_z + 0.17 + bend

        # Top face of cantilever beam
        t0 = self.project_pt(cx0 + 0.08, cy0 - beam_half_w, cz0 + beam_thick)
        t1 = self.project_pt(cx0 + 0.08, cy0 + beam_half_w, cz0 + beam_thick)
        t2 = self.project_pt(cx1, cy1 + beam_half_w, cz1 + beam_thick)
        t3 = self.project_pt(cx1, cy1 - beam_half_w, cz1 + beam_thick)
        # Front side face of cantilever beam
        f0 = self.project_pt(cx0 + 0.08, cy0 - beam_half_w, cz0)
        f3 = self.project_pt(cx1, cy1 - beam_half_w, cz1)
        f1 = self.project_pt(cx0 + 0.08, cy0 + beam_half_w, cz0)

        draw.polygon([t0, t3, f3, f0], fill=(132, 142, 160), outline=(0, 0, 0))
        draw.polygon([t0, t1, f1, f0], fill=(98, 108, 126), outline=(0, 0, 0))
        draw.polygon([t0, t1, t2, t3], fill=(224, 229, 238), outline=(0, 0, 0))

        # Accent laser-spot dot on cantilever back (iconic optical beam deflection laser!)
        laser_pt = self.project_pt(cx0 - 0.02, cy0, cz0 + beam_thick + 0.005)
        draw.ellipse(
            [laser_pt[0] - 6, laser_pt[1] - 4, laser_pt[0] + 6, laser_pt[1] + 4],
            fill=acc_rgb,
            outline=(0, 0, 0),
        )

        # Cantilever chip holder block at fixed end
        ch_w = 0.22
        ch_l = 0.26
        ch_h = 0.16
        c_top = [
            self.project_pt(cx1, cy1 - ch_w, cz1 + ch_h),
            self.project_pt(cx1, cy1 + ch_w, cz1 + ch_h),
            self.project_pt(cx1 - ch_l, cy1 + ch_w, cz1 + ch_h + 0.03),
            self.project_pt(cx1 - ch_l, cy1 - ch_w, cz1 + ch_h + 0.03),
        ]
        c_front = [
            self.project_pt(cx1, cy1 - ch_w, cz1 + ch_h),
            self.project_pt(cx1 - ch_l, cy1 - ch_w, cz1 + ch_h + 0.03),
            self.project_pt(cx1 - ch_l, cy1 - ch_w, cz1 - 0.02),
            self.project_pt(cx1, cy1 - ch_w, cz1 - 0.02),
        ]
        c_end = [
            self.project_pt(cx1, cy1 - ch_w, cz1 + ch_h),
            self.project_pt(cx1, cy1 + ch_w, cz1 + ch_h),
            self.project_pt(cx1, cy1 + ch_w, cz1 - 0.02),
            self.project_pt(cx1, cy1 - ch_w, cz1 - 0.02),
        ]
        draw.polygon(c_front, fill=(68, 76, 92), outline=(0, 0, 0))
        draw.polygon(c_end, fill=(52, 58, 72), outline=(0, 0, 0))
        draw.polygon(c_top, fill=(98, 108, 128), outline=(0, 0, 0))

        # Highlight dot at tip apex
        draw.ellipse(
            [p_apex[0] - 5, p_apex[1] - 5, p_apex[0] + 5, p_apex[1] + 5],
            fill=acc_rgb,
            outline=(0, 0, 0),
        )

        return np.array(pil, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Worker Shared State & Per-Act Frame Generators
# ---------------------------------------------------------------------------

_G: Dict[str, Any] = {}


def _init_worker(payload: Dict[str, Any]) -> None:
    _setup_rc()
    _G.clear()
    _G.update(payload)
    # Build 3D wafer renderer once per worker (~25 ms)
    r3d = StudioWafer3DRenderer(_G["hero_h_nm"], width=860, height=460)
    _G["r3d"] = r3d
    _G["fast_col_hi"] = r3d.precompute_full_overlay_colors("fast", _G["fast_err_hi"])
    _G["cbf_col_hi"] = r3d.precompute_full_overlay_colors("cbf", _G["cbf_err_hi"], _G["cbf_spd_hi"])


def _draw_footer(fig: plt.Figure, global_frac: float, act_idx: int) -> None:
    # Subtle pure-black/blue studio progress bar at very bottom
    ax_bar = fig.add_axes([0.04, 0.018, 0.80, 0.006])
    ax_bar.set_xlim(0.0, 1.0)
    ax_bar.set_ylim(0.0, 1.0)
    ax_bar.axis("off")
    ax_bar.add_patch(mpatches.Rectangle((0.0, 0.0), 1.0, 1.0, facecolor="#e6e6e6", edgecolor="none"))
    ax_bar.add_patch(mpatches.Rectangle((0.0, 0.0), max(0.005, global_frac), 1.0, facecolor=C_BLUE, edgecolor="none"))
    fig.text(
        0.96,
        0.020,
        f"Act {act_idx} / 5",
        ha="right",
        va="center",
        fontsize=18,
        color=C_SUB,
    )


def _fig_to_rgb(fig: plt.Figure) -> bytes:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return np.ascontiguousarray(buf[:, :, :3]).tobytes()


def _render_act1(local_f: int, n_f: int, g_frac: float) -> bytes:
    """Act 1: Crisp title morph -> animated physical cantilever + 35.3 deg tapping & 10 kHz WaveMode."""
    t = local_f / float(FPS)
    dur = n_f / float(FPS)
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)

    # Opening studio title card (0.0 -> 3.0 s) with crisp animated reveal
    if t < 2.8:
        a = _smoothstep(t / 0.8)
        a2 = _smoothstep((t - 0.5) / 0.8)
        a3 = _smoothstep((t - 1.1) / 0.7)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        # Crisp thin accent bar on left
        ax.add_patch(mpatches.Rectangle((0.08, 0.34), 0.008, 0.34 * a, facecolor=C_PURPLE, edgecolor="none"))
        ax.text(0.11, 0.62, "ChronoAFM", fontsize=56, color=C_BLACK, alpha=a, va="center")
        ax.text(
            0.11,
            0.52,
            "Physics-Based Closed-Loop Atomic Force Microscopy Digital Twin",
            fontsize=30,
            color=C_SUB,
            alpha=a2,
            va="center",
        )
        ax.text(
            0.11,
            0.43,
            "Contact  \u00b7  Nonlinear Tapping  \u00b7  10 kHz WaveMode  \u00b7  Real Nanosurf Validation",
            fontsize=24,
            color=C_BLUE,
            alpha=a2,
            va="center",
        )
        ax.text(0.11, 0.34, AUTHOR_LINE, fontsize=22, color=C_BLACK, alpha=a3, va="center")
        _draw_footer(fig, g_frac, 1)
        out = _fig_to_rgb(fig)
        plt.close(fig)
        return out

    # Animated Physics Studio (2.8 s -> end)
    t_anim = t - 2.8
    dur_anim = max(dur - 2.8, 1.0)
    split = dur_anim * 0.52
    in_wm = t_anim >= split

    fig.text(
        0.04,
        0.935,
        "1. First-Principles Three-Mode AFM Physics" if not in_wm else "1. First-Principles 10 kHz WaveMode Dynamics",
        fontsize=34,
        color=C_BLACK,
        va="center",
    )
    fig.text(
        0.04,
        0.888,
        (
            "Driven cantilever oscillating above a deforming surface: 35.3\u00b0 tapping bistable jump"
            if not in_wm
            else "Off-resonance 10 kHz photothermal drive capturing contact snap-in and 352 kHz ringing"
        ),
        fontsize=21,
        color=C_SUB,
        va="center",
    )

    # LEFT PANEL: Animated Physical Cantilever + Pyramidal Tip + Deforming Sample Surface
    ax_c = fig.add_axes([0.04, 0.11, 0.43, 0.72])
    ax_c.set_xlim(-0.1, 1.15)
    ax_c.set_ylim(-0.32, 0.95)
    ax_c.axis("off")
    ax_c.add_patch(
        mpatches.FancyBboxPatch(
            (-0.08, -0.30),
            1.21,
            1.23,
            boxstyle="square,pad=0.0",
            facecolor=C_PANEL,
            edgecolor=C_BLACK,
            linewidth=1.5,
        )
    )

    if not in_wm:
        u = min(1.0, t_anim / max(split, 0.1))
        # First half approach (0->0.5), second half retract (0.5->1.0)
        if u < 0.5:
            frac = u / 0.5
            idx = int(frac * (len(_G["tap_z_app"]) - 1))
            z_nm = float(_G["tap_z_app"][idx])
            phi_deg = float(_G["tap_phi_app"][idx])
            amp_nm = float(_G["tap_amp_app"][idx])
            branch_txt = "Approach"
            branch_col = C_BLUE
        else:
            frac = (u - 0.5) / 0.5
            idx = int(frac * (len(_G["tap_z_ret"]) - 1))
            z_nm = float(_G["tap_z_ret"][idx])
            phi_deg = float(_G["tap_phi_ret"][idx])
            amp_nm = float(_G["tap_amp_ret"][idx])
            branch_txt = "Retract"
            branch_col = C_CORAL

        # Visual cantilever base height and high-frequency driven oscillation
        base_y = 0.20 + 0.36 * ((z_nm - 4.0) / 17.0)
        osc = 0.095 * (amp_nm / 20.0) * math.sin(2.0 * math.pi * 4.5 * t_anim)
        tip_y = max(0.015, base_y - 0.22 + osc)
        indent = max(0.0, 0.055 - tip_y) * 1.4 if phi_deg < 90.0 else -0.014 * max(0.0, 1.0 - tip_y / 0.18)
        regime = "Repulsive regime (phase < 90\u00b0)" if phi_deg < 90.0 else "Attractive regime (phase > 90\u00b0)"
        readout = f"Mode: Tapping ({branch_txt})   |   Z = {z_nm:.1f} nm   |   Phase = {phi_deg:.1f}\u00b0"
    else:
        u = min(1.0, (t_anim - split) / max(dur_anim - split, 0.1))
        idx = int(u * (len(_G["wm_t_us"]) - 1))
        t_us = float(_G["wm_t_us"][idx])
        f_nn = float(_G["wm_f_nn"][idx])
        zt_nm = float(_G["wm_zt_nm"][idx])
        base_y = 0.24 + 0.30 * np.clip(zt_nm / 60.0, 0.0, 1.0)
        osc = np.clip(f_nn * 0.016, -0.07, 0.08)
        tip_y = max(0.005, base_y - 0.23 + osc)
        indent = np.clip(f_nn * 0.016, -0.035, 0.075)
        branch_col = C_PURPLE
        regime = "Contact impact & 352 kHz cantilever ringing" if t_us > 45.0 else "Photothermal approach to surface"
        readout = f"Mode: 10 kHz WaveMode   |   t = {t_us:.0f} \u00b5s   |   F = {f_nn:+.2f} nN"

    # Draw deforming sample surface beneath tip (at x_tip = 0.78)
    x_tip = 0.78
    xs_s = np.linspace(-0.06, 1.11, 220)
    ys_s = -indent * np.exp(-((xs_s - x_tip) / 0.13) ** 2)
    ax_c.fill_between(xs_s, -0.28, ys_s, color="#dce3ee", zorder=2)
    ax_c.plot(xs_s, ys_s, color=C_BLACK, linewidth=2.4, zorder=3)
    ax_c.text(0.02, -0.22, "Elastic-adhesive DMT sample surface", fontsize=20, color=C_SUB, zorder=4)

    # Chip holder block on left
    ax_c.add_patch(
        mpatches.Rectangle(
            (-0.04, base_y - 0.04), 0.22, 0.16, facecolor="#4c566a", edgecolor=C_BLACK, linewidth=1.8, zorder=5
        )
    )
    # Euler-Bernoulli bent cantilever beam
    s = np.linspace(0.0, 1.0, 60)
    bx = 0.18 + (x_tip + 0.04 - 0.18) * s
    defl = (tip_y + 0.22) - base_y
    by_mid = base_y + 0.04 + defl * (1.5 * s * s - 0.5 * s * s * s)
    thick = 0.048 * (1.0 - 0.25 * s)
    ax_c.fill_between(bx, by_mid - thick * 0.5, by_mid + thick * 0.5, color="#cfd6e2", edgecolor=C_BLACK, linewidth=1.8, zorder=6)

    # Pyramidal tip pointing down to tip_y
    y_tbase = float(by_mid[-6] - thick[-6] * 0.5)
    tip_poly = np.array([[x_tip - 0.07, y_tbase], [x_tip + 0.07, y_tbase], [x_tip, tip_y]])
    ax_c.add_patch(mpatches.Polygon(tip_poly, closed=True, facecolor="#9aa5b8", edgecolor=C_BLACK, linewidth=1.8, zorder=7))
    # Facet highlight line on pyramid
    ax_c.plot([x_tip - 0.015, x_tip], [y_tbase, tip_y], color="#ffffff", linewidth=1.6, alpha=0.8, zorder=8)

    # Optical lever laser reflection beam onto cantilever back (cleanly below status text!)
    ax_c.plot([x_tip - 0.16, x_tip - 0.01, x_tip + 0.15], [0.71, y_tbase + 0.04, 0.71], color=branch_col, linewidth=2.2, linestyle="--", alpha=0.75, zorder=5)
    ax_c.scatter([x_tip - 0.01], [y_tbase + 0.04], s=90, color=branch_col, edgecolor=C_BLACK, zorder=9)

    # Tip-sample force indicator arrow
    if abs(indent) > 0.008:
        arr_dy = 0.13 if indent > 0 else -0.10
        ax_c.annotate(
            "",
            xy=(x_tip + 0.13, tip_y + arr_dy),
            xytext=(x_tip + 0.13, tip_y),
            arrowprops={"arrowstyle": "-|>", "color": branch_col, "lw": 3.0, "mutation_scale": 20},
            zorder=9,
        )
        ax_c.text(
            x_tip + 0.16,
            tip_y + arr_dy * 0.5,
            "Repulsion" if indent > 0 else "Adhesion",
            fontsize=19,
            color=branch_col,
            va="center",
            zorder=9,
        )

    ax_c.text(0.525, 0.87, readout, ha="center", va="center", fontsize=20, color=C_BLACK, zorder=10)
    ax_c.text(0.525, 0.79, regime, ha="center", va="center", fontsize=19, color=branch_col, zorder=10)

    # RIGHT PANEL: Synchronized Live Physics Curve
    ax_r = fig.add_axes([0.55, 0.15, 0.41, 0.66])
    ax_r.grid(True, linestyle="--", color=C_GRID, linewidth=1.0)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)

    if not in_wm:
        u = min(1.0, t_anim / max(split, 0.1))
        ax_r.set_title("Tapping Phase Hysteresis (35.3\u00b0 Bistable Jump)", fontsize=25, pad=14)
        ax_r.set_xlabel("Tip-Sample Separation Z (nm)", fontsize=22, labelpad=8)
        ax_r.set_ylabel("Cantilever Phase (deg)", fontsize=22, labelpad=8)
        ax_r.set_xlim(4, 22)
        ax_r.set_ylim(10, 120)
        ax_r.set_xticks([4, 8, 12, 16, 20])
        ax_r.set_yticks([20, 40, 60, 80, 100, 120])
        ax_r.tick_params(labelsize=20)
        ax_r.axhline(90.0, color=C_BLACK, linestyle=":", linewidth=1.5)
        ax_r.text(21.4, 93.0, "90\u00b0 boundary", ha="right", fontsize=18, color=C_SUB)

        n_pts = len(_G["tap_z_app"])
        if u < 0.5:
            k_app = max(2, int((u / 0.5) * n_pts))
            ax_r.plot(_G["tap_z_app"][:k_app], _G["tap_phi_app"][:k_app], color=C_BLUE, linewidth=3.5, label="Approach")
            ax_r.scatter([_G["tap_z_app"][k_app - 1]], [_G["tap_phi_app"][k_app - 1]], s=150, color=C_BLUE, edgecolor=C_BLACK, zorder=6)
        else:
            k_ret = max(2, int(((u - 0.5) / 0.5) * n_pts))
            ax_r.plot(_G["tap_z_app"], _G["tap_phi_app"], color=C_BLUE, linewidth=3.5, label="Approach")
            ax_r.plot(_G["tap_z_ret"][:k_ret], _G["tap_phi_ret"][:k_ret], color=C_CORAL, linewidth=3.5, label="Retract")
            ax_r.scatter([_G["tap_z_ret"][k_ret - 1]], [_G["tap_phi_ret"][k_ret - 1]], s=150, color=C_CORAL, edgecolor=C_BLACK, zorder=6)
            if u > 0.78:
                ax_r.annotate(
                    "35.3\u00b0 jump",
                    xy=(14.0, 82.0),
                    xytext=(16.5, 52.0),
                    fontsize=22,
                    color=C_BLACK,
                    arrowprops={"arrowstyle": "-|>", "color": C_BLACK, "lw": 1.8},
                )
        ax_r.legend(loc="lower right", frameon=True, facecolor=C_BG, edgecolor=C_BLACK, fontsize=20)
    else:
        u = min(1.0, (t_anim - split) / max(dur_anim - split, 0.1))
        ax_r.set_title("10 kHz WaveMode Force Cycle & 352 kHz Ringing", fontsize=25, pad=14)
        ax_r.set_xlabel("Cycle Time (\u00b5s)", fontsize=22, labelpad=8)
        ax_r.set_ylabel("Tip-Sample Force (nN)", fontsize=22, labelpad=8)
        ax_r.set_xlim(0, 100)
        ax_r.set_ylim(-5, 5)
        ax_r.set_xticks([0, 20, 40, 60, 80, 100])
        ax_r.set_yticks([-4, -2, 0, 2, 4])
        ax_r.tick_params(labelsize=20)
        ax_r.axhline(0.0, color=C_BLACK, linewidth=1.2)

        k_wm = max(2, int(u * len(_G["wm_t_us"])))
        ax_r.plot(_G["wm_t_us"][:k_wm], _G["wm_f_nn"][:k_wm], color=C_PURPLE, linewidth=3.2, label="Direct ODE (352 kHz)")
        ax_r.scatter([_G["wm_t_us"][k_wm - 1]], [_G["wm_f_nn"][k_wm - 1]], s=150, color=C_PURPLE, edgecolor=C_BLACK, zorder=6)
        if u > 0.52:
            ax_r.annotate(
                "Adhesion pull-off",
                xy=(55.0, -3.7),
                xytext=(15.0, -4.2),
                fontsize=20,
                color=C_BLACK,
                arrowprops={"arrowstyle": "-|>", "color": C_BLACK, "lw": 1.6},
            )
        if u > 0.72:
            ax_r.annotate(
                "352 kHz ringing",
                xy=(72.0, 0.9),
                xytext=(62.0, 3.1),
                fontsize=20,
                color=C_PURPLE,
                arrowprops={"arrowstyle": "-|>", "color": C_PURPLE, "lw": 1.8},
            )
        ax_r.legend(loc="upper left", frameon=True, facecolor=C_BG, edgecolor=C_BLACK, fontsize=20)

    _draw_footer(fig, g_frac, 1)
    out = _fig_to_rgb(fig)
    plt.close(fig)
    return out


def _render_act2(local_f: int, n_f: int, g_frac: float) -> bytes:
    """Act 2: Held-out Diana wafer live line sweep + Debye creep Bode phase lock + 3-tier bars."""
    u = local_f / max(float(n_f - 1), 1.0)
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)

    fig.text(
        0.04,
        0.935,
        "2. Real Nanosurf Validation on Held-Out Operator Diana",
        fontsize=34,
        color=C_BLACK,
        va="center",
    )
    fig.text(
        0.04,
        0.888,
        "40 DriveAFM silicon scans (Diana strictly unseen)  \u00b7  Zero-shot identification in 8 ms from 32 lines",
        fontsize=21,
        color=C_SUB,
        va="center",
    )

    # Panel A (Left): Live line-by-line sweep of real Diana_C_8.nhf wafer
    ax1 = fig.add_axes([0.04, 0.16, 0.27, 0.62])
    wafer = _G["diana_wafer_nm"]  # (250, 250)
    ny, nx = wafer.shape
    sweep_frac = _smoothstep(min(1.0, u / 0.65))
    cur_row = max(4, int(sweep_frac * ny))
    disp = np.full_like(wafer, np.nan)
    disp[:cur_row, :] = wafer[:cur_row, :]
    cmap = plt.cm.cividis.copy()
    cmap.set_bad(color="#eef1f6")
    ax1.imshow(disp, origin="lower", extent=[0, 1000, 0, 1000], cmap=cmap, vmin=-0.9, vmax=0.9, aspect="equal")
    if cur_row < ny - 2:
        y_nm = (cur_row / ny) * 1000.0
        ax1.axhline(y_nm, color=C_BLUE, linewidth=3.0)
    ax1.set_title("Real Diana Wafer (1 \u00b5m \u00d7 1 \u00b5m)", fontsize=23, pad=12)
    ax1.set_xlabel("Fast-Axis X (nm)", fontsize=20)
    ax1.set_ylabel("Slow-Axis Y (nm)", fontsize=20)
    ax1.set_xticks([0, 500, 1000])
    ax1.set_yticks([0, 500, 1000])
    ax1.tick_params(labelsize=18)
    ax1.text(
        0.50,
        -0.21,
        "Zero-phase T\u2013R lag: 1.32 px \u2192 0.32 pm",
        transform=ax1.transAxes,
        ha="center",
        fontsize=19,
        color=C_PURPLE,
    )

    # Panel B (Middle): Bode phase curve morphing from Naive 1.17 deg -> Debye Creep 0.36 deg
    ax2 = fig.add_axes([0.38, 0.16, 0.29, 0.62])
    ax2.grid(True, linestyle="--", color=C_GRID, linewidth=1.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    f_obs = _G["bode_f_obs"]
    ph_obs = _G["bode_ph_obs"]
    f_sm = _G["bode_f_smooth"]
    ph_naive = _G["bode_ph_naive"]
    ph_creep = _G["bode_ph_creep"]

    # Reveal real data points first, then morph curve from naive -> Debye creep!
    pt_frac = _smoothstep(min(1.0, u / 0.30))
    n_show = max(2, int(pt_frac * len(f_obs)))
    morph = _smoothstep((u - 0.32) / 0.33)
    ph_cur = (1.0 - morph) * ph_naive + morph * ph_creep
    rmse_cur = (1.0 - morph) * 1.17 + morph * 0.36

    ax2.scatter(
        f_obs[:n_show],
        ph_obs[:n_show],
        s=55,
        facecolors="none",
        edgecolors=C_BLACK,
        linewidths=1.8,
        label="Real Diana scan",
        zorder=4,
    )
    if u > 0.20:
        ax2.plot(f_sm, ph_naive, color=C_CORAL, linestyle="--", linewidth=2.6, alpha=0.85, label="1st-order PI (1.17\u00b0)")
        ax2.plot(f_sm, ph_cur, color=C_PURPLE, linewidth=3.6, label=f"+ Debye creep ({rmse_cur:.2f}\u00b0)")

    ax2.set_xscale("log")
    ax2.set_xlim(20, 650)
    ax2.set_ylim(0, 160)
    ax2.set_xticks([20, 50, 100, 200, 500])
    ax2.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_yticks([0, 40, 80, 120, 160])
    ax2.tick_params(labelsize=18)
    ax2.set_title("Closed-Loop Bode Phase Lock", fontsize=23, pad=12)
    ax2.set_xlabel("Temporal Frequency (Hz)", fontsize=20)
    ax2.set_ylabel("Trace-Retrace Phase Lag (deg)", fontsize=20)
    ax2.legend(loc="upper left", frameon=True, facecolor=C_BG, edgecolor=C_BLACK, fontsize=17)

    # Panel C (Right): 3-Tier Generalization Ladder Bar Chart (sharp rectangles, round ticks!)
    ax3 = fig.add_axes([0.74, 0.16, 0.23, 0.62])
    ax3.grid(True, axis="y", linestyle="--", color=C_GRID, linewidth=1.0)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    vals = [17.9, 52.7, 59.6]
    labels = ["Prior\nTransfer", "Zero-Retrace\nMetadata", "Online\n2D Wiener"]
    cols = [C_CORAL, C_BLUE, C_PURPLE]
    bar_f = [
        _smoothstep((u - 0.42) / 0.18),
        _smoothstep((u - 0.56) / 0.18),
        _smoothstep((u - 0.70) / 0.18),
    ]
    heights = [v * f for v, f in zip(vals, bar_f)]
    bars = ax3.bar([0, 1, 2], heights, width=0.58, color=cols, edgecolor=C_BLACK, linewidth=1.6)
    for b, h, f in zip(bars, heights, bar_f):
        if f > 0.25:
            ax3.text(b.get_x() + b.get_width() / 2.0, h + 2.0, f"\u2212{h:.1f}%", ha="center", va="bottom", fontsize=20, color=C_BLACK)

    ax3.set_ylim(0, 72)
    ax3.set_yticks([0, 20, 40, 60])
    ax3.set_xticks([0, 1, 2])
    ax3.set_xticklabels(labels, fontsize=18)
    ax3.tick_params(axis="y", labelsize=18)
    ax3.set_title("Blind Trace \u2192 Retrace Error", fontsize=23, pad=12)
    ax3.set_ylabel("RMSE Reduction (%)", fontsize=20)

    _draw_footer(fig, g_frac, 2)
    out = _fig_to_rgb(fig)
    plt.close(fig)
    return out


def _render_act3(local_f: int, n_f: int, g_frac: float) -> bytes:
    """Act 3: HERO TRUE 3D PERSPECTIVE AFM SIMULATION RACE (Fast vs Causal CBF) + Live Cross-Section."""
    u = local_f / max(float(n_f - 1), 1.0)
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)

    fig.text(
        0.04,
        0.945,
        "3. Hero 3D Simulation: Fast Constant-Speed vs. Causal CBF Control",
        fontsize=33,
        color=C_BLACK,
        va="center",
    )
    fig.text(
        0.04,
        0.902,
        "Real held-out Diana wafer + synthetic 4 nm terrace & defect (Contact mode, F_max = 1.4 nN)",
        fontsize=20,
        color=C_SUB,
        va="center",
    )

    r3d: StudioWafer3DRenderer = _G["r3d"]
    h_nm = _G["hero_h_nm"]  # (64, 128)
    fast_nm = _G["hero_fast_nm"]
    cbf_nm = _G["hero_cbf_nm"]
    fast_f = _G["hero_fast_f"]
    cbf_f = _G["hero_cbf_f"]
    cbf_v = _G["hero_cbf_v"]
    ny_lo, nx_lo = h_nm.shape

    # Scan across rows 10..56 continuously, sweeping 5 full raster passes so viewers clearly see:
    # - Fast tip overshooting the 4 nm cliff on every pass
    # - CBF tip visibly braking right at the 4 nm cliff and accelerating across flat silicon!
    # We use actual CBF time-warped progress on the right so CBF visibly slows at the step!
    n_passes = 6
    prog = min(0.9999, u * 1.02)
    pass_idx = min(n_passes - 1, int(prog * n_passes))
    pass_u = (prog * n_passes) - pass_idx

    # Pick visually crisp rows spanning across the wafer and mid-frame defect
    row_lo = int(8 + (pass_idx + pass_u * 0.85) * ((ny_lo - 14) / n_passes))
    row_lo = max(4, min(ny_lo - 2, row_lo))
    row_hi = min(r3d.ny - 1, row_lo * r3d.zoom_f)

    # Left (Fast): constant horizontal velocity across x!
    col_fast_lo = min(nx_lo - 1, int(pass_u * (nx_lo - 1)))
    col_fast_hi = min(r3d.nx - 1, col_fast_lo * r3d.zoom_f)

    # Right (CBF): physically time-warped position along the row from real 1/v(x)!
    inv_v = 1.0 / np.maximum(cbf_v[row_lo], 1.5)
    cdf_t = np.cumsum(inv_v)
    cdf_t = (cdf_t - cdf_t[0]) / max(cdf_t[-1] - cdf_t[0], 1e-9)
    col_cbf_lo = int(np.searchsorted(cdf_t, pass_u))
    col_cbf_lo = max(0, min(nx_lo - 1, col_cbf_lo))
    col_cbf_hi = min(r3d.nx - 1, col_cbf_lo * r3d.zoom_f)

    # Build active 3D scan-line trails for Left & Right cameras
    xs_world = np.linspace(-1.15, 1.15, nx_lo)
    ys_world = np.linspace(-0.72, 0.72, ny_lo)
    wy = float(ys_world[row_lo])

    trail_fast = [(float(xs_world[c]), wy, float(fast_nm[row_lo, c])) for c in range(0, col_fast_lo + 1, 2)]
    trail_cbf = [(float(xs_world[c]), wy, float(cbf_nm[row_lo, c])) for c in range(0, col_cbf_lo + 1, 2)]

    img_left = r3d.render_frame(
        scanned_colors=_G["fast_col_hi"],
        row_hi=row_hi,
        col_hi=col_fast_hi,
        tip_z_meas_nm=float(fast_nm[row_lo, col_fast_lo]),
        tip_z_true_nm=float(h_nm[row_lo, col_fast_lo]),
        accent_hex=C_CORAL,
        show_liftoff_gap=True,
        trail_pts_3d=trail_fast,
    )
    img_right = r3d.render_frame(
        scanned_colors=_G["cbf_col_hi"],
        row_hi=row_hi,
        col_hi=col_cbf_hi,
        tip_z_meas_nm=float(cbf_nm[row_lo, col_cbf_lo]),
        tip_z_true_nm=float(h_nm[row_lo, col_cbf_lo]),
        accent_hex=C_BLUE,
        show_liftoff_gap=False,
        trail_pts_3d=trail_cbf,
    )

    # LEFT 3D CAMERA PANEL
    ax_l = fig.add_axes([0.035, 0.42, 0.445, 0.425])
    ax_l.imshow(img_left)
    ax_l.set_xticks([])
    ax_l.set_yticks([])
    for sp in ax_l.spines.values():
        sp.set_edgecolor(C_BLACK)
        sp.set_linewidth(1.6)
    ax_l.set_title("Fast Constant-Speed (24.0 \u00b5m/s)", fontsize=24, color=C_BLACK, pad=8)

    cur_fast_err = abs(float(fast_nm[row_lo, col_fast_lo] - h_nm[row_lo, col_fast_lo]))
    cur_fast_f = float(fast_f[row_lo, col_fast_lo])
    ax_l.text(
        0.025,
        0.94,
        f"Speed: 24.0 \u00b5m/s (fixed)\nLive |err|: {cur_fast_err:.2f} nm   F: {cur_fast_f:.2f} nN",
        transform=ax_l.transAxes,
        va="top",
        fontsize=17,
        color=C_BLACK,
        bbox={"boxstyle": "square,pad=0.35", "facecolor": C_BG, "edgecolor": C_CORAL, "linewidth": 2.0},
    )
    ax_l.text(
        0.975,
        0.06,
        "Frame RMSE: 0.73 nm  |  Peak F: 1.34 nN",
        transform=ax_l.transAxes,
        ha="right",
        va="bottom",
        fontsize=17,
        color=C_BLACK,
        bbox={"boxstyle": "square,pad=0.30", "facecolor": C_BG, "edgecolor": C_BLACK, "linewidth": 1.3},
    )

    # RIGHT 3D CAMERA PANEL
    ax_r = fig.add_axes([0.520, 0.42, 0.445, 0.425])
    ax_r.imshow(img_right)
    ax_r.set_xticks([])
    ax_r.set_yticks([])
    for sp in ax_r.spines.values():
        sp.set_edgecolor(C_BLACK)
        sp.set_linewidth(1.6)
    ax_r.set_title("Causal CBF Controller (9.87\u00d7 Speedup)", fontsize=24, color=C_BLACK, pad=8)

    cur_cbf_err = abs(float(cbf_nm[row_lo, col_cbf_lo] - h_nm[row_lo, col_cbf_lo]))
    cur_cbf_f = float(cbf_f[row_lo, col_cbf_lo])
    cur_cbf_v = float(cbf_v[row_lo, col_cbf_lo])
    state_tag = "BRAKING at step" if cur_cbf_v < 8.0 else "CRUISING flat Si"
    state_col = C_PURPLE if cur_cbf_v < 8.0 else C_BLUE
    ax_r.text(
        0.025,
        0.94,
        f"Speed: {cur_cbf_v:4.1f} \u00b5m/s ({state_tag})\nLive |err|: {cur_cbf_err:.2f} nm   F: {cur_cbf_f:.2f} nN",
        transform=ax_r.transAxes,
        va="top",
        fontsize=17,
        color=C_BLACK,
        bbox={"boxstyle": "square,pad=0.35", "facecolor": C_BG, "edgecolor": state_col, "linewidth": 2.0},
    )
    ax_r.text(
        0.975,
        0.06,
        "RMSE: 0.19 nm (\u221274%)  |  Peak F: 0.80 nN (\u221240%)  |  0% para",
        transform=ax_r.transAxes,
        ha="right",
        va="bottom",
        fontsize=17,
        color=C_BLACK,
        bbox={"boxstyle": "square,pad=0.30", "facecolor": C_BG, "edgecolor": C_BLACK, "linewidth": 1.3},
    )

    # BOTTOM WIDE PANEL: Live Synchronized Cross-Section Trace along active row
    ax_b = fig.add_axes([0.075, 0.105, 0.885, 0.255])
    ax_b.grid(True, linestyle="--", color=C_GRID, linewidth=1.0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    x_nm = np.arange(nx_lo) * 2.0
    ax_b.plot(x_nm, h_nm[row_lo], color=C_BLACK, linewidth=2.4, label="True surface (Diana + 4 nm feature)")
    ax_b.plot(x_nm[: col_fast_lo + 1], fast_nm[row_lo, : col_fast_lo + 1], color=C_CORAL, linewidth=3.2, label="Fast 24 \u00b5m/s (overshoot)")
    ax_b.plot(x_nm[: col_cbf_lo + 1], cbf_nm[row_lo, : col_cbf_lo + 1], color=C_BLUE, linewidth=3.2, label="Causal CBF (0.19 nm RMSE)")
    ax_b.scatter([x_nm[col_fast_lo]], [fast_nm[row_lo, col_fast_lo]], s=130, color=C_CORAL, edgecolor=C_BLACK, zorder=6)
    ax_b.scatter([x_nm[col_cbf_lo]], [cbf_nm[row_lo, col_cbf_lo]], s=130, color=C_BLUE, edgecolor=C_BLACK, zorder=7)

    ax_b.set_xlim(0, 256)
    ax_b.set_ylim(-1.2, 6.2)
    ax_b.set_xticks([0, 64, 128, 192, 256])
    ax_b.set_yticks([0, 2, 4, 6])
    ax_b.tick_params(labelsize=18)
    ax_b.set_xlabel("Fast-Axis Scan Position X (nm)", fontsize=20, labelpad=4)
    ax_b.set_ylabel("Height (nm)", fontsize=20, labelpad=6)
    ax_b.legend(loc="upper center", ncol=3, frameon=True, facecolor=C_BG, edgecolor=C_BLACK, fontsize=17)

    _draw_footer(fig, g_frac, 3)
    out = _fig_to_rgb(fig)
    plt.close(fig)
    return out


def _render_act4(local_f: int, n_f: int, g_frac: float) -> bytes:
    """Act 4: Animated 90,753x Active FIM Uncertainty Collapse + 3-Mode True Physical Speedup Bars."""
    u = local_f / max(float(n_f - 1), 1.0)
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)

    fig.text(
        0.04,
        0.935,
        "4. Active Uncertainty Collapse and Three-Mode Speedup",
        fontsize=34,
        color=C_BLACK,
        va="center",
    )
    fig.text(
        0.04,
        0.888,
        "D-optimal active probing under a 20 nN wear cap  \u00b7  Verified CBF speedup across all three AFM modes",
        fontsize=21,
        color=C_SUB,
        va="center",
    )

    # LEFT PANEL: Animated 2D (log10 E*, log10 w) Confidence Ellipse Collapsing 90,753x
    ax_e = fig.add_axes([0.075, 0.24, 0.39, 0.56])
    ax_e.grid(True, linestyle="--", color=C_GRID, linewidth=1.0)
    ax_e.spines["top"].set_visible(False)
    ax_e.spines["right"].set_visible(False)

    shrink = _smoothstep((u - 0.16) / 0.48)
    # Passive rigid-Si ellipse: unidentifiable along diagonal (major=1.15, minor=0.38)
    # Active D-optimal ellipse: razor-tight (8.7% E*, 6.4% w -> ~0.075, 0.058 decades)
    theta = np.linspace(0, 2.0 * np.pi, 240)
    rot = math.radians(32.0)

    def _ell(a: float, b: float) -> Tuple[np.ndarray, np.ndarray]:
        ex = a * np.cos(theta)
        ey = b * np.sin(theta)
        rx = ex * math.cos(rot) - ey * math.sin(rot)
        ry = ex * math.sin(rot) + ey * math.cos(rot)
        return rx, ry

    px, py = _ell(1.12, 0.36)
    ax_e.plot(px, py, color=C_CORAL, linestyle="--", linewidth=2.8, label=r"Passive 0.5 nN (cond = $1.0\times 10^6$)")
    ax_e.fill(px, py, color=C_CORAL, alpha=0.10)

    cur_a = 1.12 * (1.0 - shrink) + 0.085 * shrink
    cur_b = 0.36 * (1.0 - shrink) + 0.062 * shrink
    ax_x, ax_y = _ell(cur_a, cur_b)
    ax_e.fill(ax_x, ax_y, color=C_PURPLE, alpha=0.28)
    ax_e.plot(ax_x, ax_y, color=C_PURPLE, linewidth=3.6, label="Active 19.9 nN probe (cond = 11.0)")
    ax_e.scatter([0.0], [0.0], s=110, color=C_BLACK, marker="+", linewidths=2.6, zorder=6)

    cond_val = 10.0 ** (6.0 * (1.0 - shrink) + math.log10(11.05) * shrink)
    cond_str = f"{cond_val:,.0f}" if cond_val >= 100 else f"{cond_val:.1f}"
    ax_e.text(
        0.04,
        0.96,
        f"Jacobian cond(J): {cond_str}\nReduction: 90,753\u00d7  |  E* CRLB: 8.7%",
        transform=ax_e.transAxes,
        va="top",
        fontsize=18,
        color=C_BLACK,
        bbox={"boxstyle": "square,pad=0.35", "facecolor": C_BG, "edgecolor": C_BLACK, "linewidth": 1.4},
    )
    if u > 0.25:
        ax_e.text(
            0.96,
            0.05,
            "Vetoed: 35 nN (> 20 nN wear cap)\nSelected: 19.9 nN safe force curve",
            transform=ax_e.transAxes,
            ha="right",
            va="bottom",
            fontsize=17,
            color=C_BLACK,
            bbox={"boxstyle": "square,pad=0.32", "facecolor": C_PANEL, "edgecolor": C_CORAL, "linewidth": 1.8},
        )

    ax_e.set_xlim(-1.4, 1.4)
    ax_e.set_ylim(-1.35, 1.35)
    ax_e.set_xticks([-1, 0, 1])
    ax_e.set_yticks([-1, 0, 1])
    ax_e.tick_params(labelsize=19)
    ax_e.set_title("Active FIM Uncertainty Collapse (95% CI)", fontsize=24, pad=12)
    ax_e.set_xlabel("Log10 Modulus Error  \u0394log10(E*)", fontsize=20)
    ax_e.set_ylabel("Log10 Adhesion Error  \u0394log10(w)", fontsize=20)
    ax_e.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=1, frameon=True, facecolor=C_BG, edgecolor=C_BLACK, fontsize=17)

    # RIGHT PANEL: Sharp-Rectangle Grouped Bar Chart (3 AFM Modes from parameter_sweeps.json!)
    ax_m = fig.add_axes([0.555, 0.24, 0.405, 0.56])
    ax_m.grid(True, axis="y", linestyle="--", color=C_GRID, linewidth=1.0)
    ax_m.set_axisbelow(True)
    ax_m.spines["top"].set_visible(False)
    ax_m.spines["right"].set_visible(False)

    modes = ["Contact", "Tapping", "WaveMode"]
    const_rmse = _G["mode_const_rmse"]
    cbf_rmse = _G["mode_cbf_rmse"]
    speedups = _G["mode_speedups"]

    bf = _smoothstep((u - 0.30) / 0.35)
    x = np.arange(3)
    w = 0.34
    b1 = ax_m.bar(
        x - w / 2,
        [v * bf for v in const_rmse],
        width=w,
        color=C_CORAL,
        edgecolor=C_BLACK,
        linewidth=1.6,
        label="Constant 40 \u00b5m/s",
    )
    b2 = ax_m.bar(
        x + w / 2,
        [v * bf for v in cbf_rmse],
        width=w,
        color=C_BLUE,
        edgecolor=C_BLACK,
        linewidth=1.6,
        label="Causal CBF (0% parachuting)",
    )

    if bf > 0.35:
        for i in range(3):
            ax_m.text(
                x[i] - w / 2,
                const_rmse[i] * bf + 0.12,
                f"{const_rmse[i]:.2f}",
                ha="center",
                va="bottom",
                fontsize=19,
                color=C_BLACK,
            )
            ax_m.text(
                x[i] + w / 2,
                cbf_rmse[i] * bf + 0.12,
                f"{cbf_rmse[i]:.2f} nm\n({speedups[i]:.1f}\u00d7)",
                ha="center",
                va="bottom",
                fontsize=19,
                color=C_BLUE,
            )

    ax_m.set_ylim(0, 6.0)
    ax_m.set_yticks([0, 1, 2, 3, 4, 5, 6])
    ax_m.set_xticks(x)
    ax_m.set_xticklabels(modes, fontsize=22)
    ax_m.tick_params(axis="y", labelsize=19)
    ax_m.set_title("Three-Mode Tracking Error & True Speedup", fontsize=24, pad=12)
    ax_m.set_ylabel("Tracking RMSE (nm)", fontsize=20)
    ax_m.legend(loc="upper right", frameon=True, facecolor=C_BG, edgecolor=C_BLACK, fontsize=18)

    _draw_footer(fig, g_frac, 4)
    out = _fig_to_rgb(fig)
    plt.close(fig)
    return out


def _render_act5(local_f: int, n_f: int, g_frac: float) -> bytes:
    """Act 5: Crisp Pure-White Studio Reproducibility Outro."""
    u = local_f / max(float(n_f - 1), 1.0)
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    a1 = _smoothstep(u / 0.25)
    a2 = _smoothstep((u - 0.15) / 0.25)
    a3 = _smoothstep((u - 0.30) / 0.25)

    ax.text(0.50, 0.80, "ChronoAFM", ha="center", va="center", fontsize=54, color=C_BLACK, alpha=a1)
    ax.text(0.50, 0.715, AUTHOR_LINE, ha="center", va="center", fontsize=24, color=C_SUB, alpha=a1)

    # Command box with thin crisp pure-black border
    ax.add_patch(
        mpatches.Rectangle((0.12, 0.54), 0.76, 0.10, facecolor=C_PANEL, edgecolor=C_BLACK, linewidth=1.8, alpha=a2)
    )
    ax.text(
        0.50,
        0.59,
        "PYTHONPATH=src uv run python examples/run_closed_loop_demo.py",
        ha="center",
        va="center",
        fontsize=24,
        family="monospace",
        color=C_BLACK,
        alpha=a2,
    )

    cards = [
        ("40 Real Scans", "Held-out Diana: 0.36\u00b0 Bode\n\u221259.6% blind T\u2192R error", C_PURPLE),
        ("9.87\u00d7 / 6.9\u20137.4\u00d7", "Causal CBF speedup\n0% parachuting  \u00b7  \u221240% peak force", C_BLUE),
        ("43 / 43 Tests", "Pure CPU execution (5.5 s)\nOpen source  \u00b7  MIT License", C_CORAL),
    ]
    for i, (big, sub, col) in enumerate(cards):
        x0 = 0.08 + i * 0.295
        ax.add_patch(mpatches.Rectangle((x0, 0.23), 0.255, 0.22, facecolor=C_BG, edgecolor=C_BLACK, linewidth=1.6, alpha=a3))
        ax.add_patch(mpatches.Rectangle((x0, 0.438), 0.255, 0.012, facecolor=col, edgecolor="none", alpha=a3))
        ax.text(x0 + 0.1275, 0.375, big, ha="center", va="center", fontsize=30, color=C_BLACK, alpha=a3)
        ax.text(x0 + 0.1275, 0.29, sub, ha="center", va="center", fontsize=19, color=C_SUB, alpha=a3, linespacing=1.45)

    _draw_footer(fig, g_frac, 5)
    out = _fig_to_rgb(fig)
    plt.close(fig)
    return out


def _render_frame_job(task: Tuple[int, int, int, float]) -> Tuple[int, bytes]:
    global_idx, act_num, local_f, act_n, g_frac = task[0], task[1], task[2], task[3], task[4]
    if act_num == 1:
        raw = _render_act1(local_f, act_n, g_frac)
    elif act_num == 2:
        raw = _render_act2(local_f, act_n, g_frac)
    elif act_num == 3:
        raw = _render_act3(local_f, act_n, g_frac)
    elif act_num == 4:
        raw = _render_act4(local_f, act_n, g_frac)
    else:
        raw = _render_act5(local_f, act_n, g_frac)
    return global_idx, raw


def _probe_duration(path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        text=True,
    ).strip()
    return float(out)


def _synthesize_narration(tmp_dir: Path) -> Tuple[Path, List[Dict[str, Any]], float]:
    """Generate per-act narration with macOS `say -v Daniel -r 180` and concatenate cleanly."""
    wav_paths: List[Path] = []
    act_meta: List[Dict[str, Any]] = []
    sil_wav = tmp_dir / "silence_065.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "0.65", "-c:a", "pcm_s16le", str(sil_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    intro_sil = tmp_dir / "silence_200.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "1.4", "-c:a", "pcm_s16le", str(intro_sil)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    concat_list: List[Path] = []
    cursor = 0.0
    for idx, act in enumerate(NARRATION_ACTS, start=1):
        aiff = tmp_dir / f"act{idx}.aiff"
        wav = tmp_dir / f"act{idx}.wav"
        subprocess.run(["say", "-v", "Daniel", "-r", "180", "-o", str(aiff), act["text"]], check=True)
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(aiff), "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", str(wav)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        speech_dur = _probe_duration(wav)
        if idx == 1:
            # 1.4 s clean breathing lead-in over the opening title card
            concat_list.append(intro_sil)
            concat_list.append(wav)
            concat_list.append(sil_wav)
            act_dur = 1.4 + speech_dur + 0.65
        else:
            concat_list.append(wav)
            concat_list.append(sil_wav)
            act_dur = speech_dur + 0.65

        act_meta.append(
            {
                "act": idx,
                "title": act["title"],
                "start_s": round(cursor, 2),
                "duration_s": round(act_dur, 2),
                "speech_s": round(speech_dur, 2),
                "narration": act["text"],
            }
        )
        cursor += act_dur
        wav_paths.append(wav)

    list_txt = tmp_dir / "audio_list.txt"
    list_txt.write_text("\n".join(f"file '{p}'" for p in concat_list) + "\n")
    full_audio = tmp_dir / "full_narration.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_txt), "-c:a", "pcm_s16le", str(full_audio)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    total_dur = _probe_duration(full_audio)
    return full_audio, act_meta, total_dur


def main() -> None:
    t0 = time.perf_counter()
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    out_mp4 = SUBMISSION_DIR / "demo_2min.mp4"
    script_json = SUBMISSION_DIR / "video_script.json"

    # Load verified real outputs from disk
    pc = np.load(OUTPUTS_DIR / "physics_curves.npz")
    hero = np.load(OUTPUTS_DIR / "holdout_hero_diana.npz")
    ps = json.loads((OUTPUTS_DIR / "parameter_sweeps.json").read_text())
    hl = ps["sweep_c_speed_gain_cbf"]["cbf_highlights_at_v40"]

    bode = _compute_diana_bode_from_npz(hero["raw_trace_m"], hero["raw_retrace_m"], dx=2.0e-9, v=4.0e-6)
    diana_wafer_nm = _line_level(hero["raw_trace_m"])[::2, ::2] * 1e9  # 250x250 crisp wafer

    hero_h_nm = hero["hero_wafer_height_m"] * 1e9
    hero_fast_nm = hero["fast_trace_m"] * 1e9
    hero_cbf_nm = hero["cbf_trace_m"] * 1e9
    hero_fast_f = hero["fast_peak_force_n"] * 1e9
    hero_cbf_f = hero["cbf_peak_force_n"] * 1e9
    hero_cbf_v = hero["cbf_scan_speed_m_s"] * 1e6

    fast_err_hi = sp_ndi.zoom(np.abs(hero["fast_trace_error_m"]) * 1e9, (3.0, 3.0), order=1)
    cbf_err_hi = sp_ndi.zoom(np.abs(hero["cbf_trace_error_m"]) * 1e9, (3.0, 3.0), order=1)
    cbf_spd_hi = sp_ndi.zoom(hero_cbf_v, (3.0, 3.0), order=1)

    payload: Dict[str, Any] = {
        "tap_z_app": pc["z_tapping_app"] * 1e9,
        "tap_z_ret": pc["z_tapping_ret"] * 1e9,
        "tap_phi_app": pc["phase_tapping_app"],
        "tap_phi_ret": pc["phase_tapping_ret"],
        "tap_amp_app": pc["amp_tapping_app"] * 1e9,
        "tap_amp_ret": pc["amp_tapping_ret"] * 1e9,
        "wm_t_us": pc["wm_time_s"] * 1e6,
        "wm_f_nn": pc["wm_force_N"] * 1e9,
        "wm_zt_nm": pc["wm_z_tip_m"] * 1e9,
        "diana_wafer_nm": diana_wafer_nm,
        "bode_f_obs": bode["f_obs"],
        "bode_ph_obs": bode["ph_obs"],
        "bode_f_smooth": bode["f_smooth"],
        "bode_ph_naive": bode["ph_naive"],
        "bode_ph_creep": bode["ph_creep"],
        "hero_h_nm": hero_h_nm,
        "hero_fast_nm": hero_fast_nm,
        "hero_cbf_nm": hero_cbf_nm,
        "hero_fast_f": hero_fast_f,
        "hero_cbf_f": hero_cbf_f,
        "hero_cbf_v": hero_cbf_v,
        "fast_err_hi": fast_err_hi,
        "cbf_err_hi": cbf_err_hi,
        "cbf_spd_hi": cbf_spd_hi,
        "mode_const_rmse": [hl["contact"]["const_rmse_nm"], hl["tapping"]["const_rmse_nm"], hl["wavemode"]["const_rmse_nm"]],
        "mode_cbf_rmse": [hl["contact"]["cbf_rmse_nm"], hl["tapping"]["cbf_rmse_nm"], hl["wavemode"]["cbf_rmse_nm"]],
        "mode_speedups": [hl["contact"]["cbf_speedup_vs_2ums"], hl["tapping"]["cbf_speedup_vs_2ums"], hl["wavemode"]["cbf_speedup_vs_2ums"]],
    }

    with tempfile.TemporaryDirectory(prefix="afm207_vid_") as td:
        tmp_dir = Path(td)
        audio_wav, act_meta, total_dur = _synthesize_narration(tmp_dir)
        print(f"Synthesized Daniel narration: {total_dur:.2f} s across 5 acts")

        # Build frame schedule strictly synchronized to narration
        tasks: List[Tuple[int, int, int, int, float]] = []
        frame_counts = [max(10, int(round(a["duration_s"] * FPS))) for a in act_meta]
        total_frames = sum(frame_counts)
        g_idx = 0
        for act_i, n_f in enumerate(frame_counts, start=1):
            for lf in range(n_f):
                tasks.append((g_idx, act_i, lf, n_f, g_idx / max(total_frames - 1, 1)))
                g_idx += 1

        print(f"Rendering {total_frames} frames ({total_frames / FPS:.2f} s @ {FPS} fps) across 8 workers...")
        ff_cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W_VID}x{H_VID}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-i",
            str(audio_wav),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
        ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert ff_proc.stdin is not None

        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=10, initializer=_init_worker, initargs=(payload,)) as pool:
            for idx_done, raw_bytes in pool.imap(_render_frame_job, tasks, chunksize=12):
                ff_proc.stdin.write(raw_bytes)
                if (idx_done + 1) % 500 == 0 or (idx_done + 1) == total_frames:
                    print(f"  encoded {idx_done + 1}/{total_frames} frames ({time.perf_counter() - t0:.1f}s)")

        ff_proc.stdin.close()
        stderr_out = ff_proc.stderr.read().decode("utf-8", errors="ignore") if ff_proc.stderr else ""
        rc = ff_proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}):\n{stderr_out[-1200:]}")

    final_dur = _probe_duration(out_mp4)
    meta = {
        "challenge": "c2_07_afm_digital_twin",
        "title": "ChronoAFM: Physics-Based Closed-Loop AFM Digital Twin",
        "author": "Evan McCulley",
        "voice": "macOS say -v Daniel -r 180",
        "resolution": f"{W_VID}x{H_VID}",
        "fps": FPS,
        "duration_s": round(final_dur, 2),
        "acts": act_meta,
    }
    script_json.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"DONE: {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB, {final_dur:.2f} s) in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
