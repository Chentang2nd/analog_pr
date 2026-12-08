"""Analytical Nonlinear Global Placer + Exact Symmetry/Well-Aware Legalizer (`PlacePR`).

Reproduces PANDA's MAGICAL-style Augmented-Lagrangian nonlinear global placement (`placepr.json`):
- Smooth pin-offset-aware Log-Sum-Exp Wirelength (`LSEWL`)
- Smooth $C^1$ bell-shaped pairwise overlap potential (`useOverlap`) with `pmos_expansion`
- Differentiable reflection & self-symmetry penalty (`useSym`) across learnable `axis_x`
- `Adam` (`adamLR`, `adamBeta1`, `adamBeta2`) AND `Armijo` backtracking line-search optimizers
- Exact 5-nm grid, zero-overlap, 0-nm symmetry-error, well-separated legalizer (`legalize_placement`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .db import Box, PlaceHierDB, mirror_partner_orientation


@dataclass
class AnalyticalPlacementReport:
    """Telemetry from `AnalyticalPlacer.run()` + `legalize_placement()`."""

    optimizer: str
    iterations_run: int
    initial_lsewl: float
    final_lsewl: float
    initial_ovl_ratio: float
    final_ovl_ratio: float
    initial_sym_err: float
    final_sym_err: float
    final_lambda_ovl: float
    final_lambda_sym: float
    legalized_hpwl_nm: int
    legalized_area_um2: float
    history_tail: List[Dict[str, float]] = field(default_factory=list)


class AnalyticalPlacer:
    """MAGICAL-style Augmented-Lagrangian nonlinear global placer + exact analog legalizer."""

    def __init__(
        self,
        db: PlaceHierDB,
        channel_spacing_nm: int = 800,
        origin_nm: int = 1000,
    ) -> None:
        self.db = db
        self.channel_spacing_nm = max(400, db.rules.snap_up(channel_spacing_nm))
        self.origin_nm = db.rules.snap_up(origin_nm)
        self.well_extra_nm = db.rules.snap_up(
            max(
                db.place_cfg.pmos_expansion,
                2 * db.rules.nw_od_nm + db.rules.spacing_nm.get("NW", {}).get("NW", 470),
            )
        )

        self.insts = db.ordered_instances()
        self.n = len(self.insts)
        self.name_to_idx = {inst.instance_name: idx for idx, inst in enumerate(self.insts)}

        # Precompute dimensions, polarities, pin offsets, and symmetry pairs
        self.w = np.array([float(inst.width) for inst in self.insts], dtype=np.float64)
        self.h = np.array([float(inst.height) for inst in self.insts], dtype=np.float64)
        self.pol = np.array(
            [
                1 if db.rules.is_pmos(inst.model_name) else (-1 if db.rules.is_nmos(inst.model_name) else 0)
                for inst in self.insts
            ],
            dtype=np.int32,
        )

        # Build net pin incidence tables: (inst_idx, dx_from_bl, dy_from_bl) + sensitivity weights
        self.net_pins: List[List[Tuple[int, float, float]]] = []
        self.net_weights: List[float] = []
        for net in db.nets.values():
            if net.is_power or net.is_ground:
                continue
            if len(net.pin_indices) < 2:
                continue
            w_net = float(net.weight) if net.weight > 0.0 else 0.0
            if w_net <= 0.0:
                continue
            entries: List[Tuple[int, float, float]] = []
            for pidx in net.pin_indices:
                pin = db.pins[pidx]
                i_idx = self.name_to_idx[pin.instance_name]
                inst = self.insts[i_idx]
                pboxes = inst.transformed_port_boxes().get(pin.port_name, [])
                if pboxes:
                    cx = sum(s[2].center[0] for s in pboxes) / len(pboxes)
                    cy = sum(s[2].center[1] for s in pboxes) / len(pboxes)
                    dx = float(cx - inst.x)
                    dy = float(cy - inst.y)
                else:
                    dx = 0.5 * float(inst.width)
                    dy = 0.5 * float(inst.height)
                entries.append((i_idx, dx, dy))
            self.net_pins.append(entries)
            self.net_weights.append(w_net)

        # Symmetry pairs & spine normal devices
        self.sym_pairs: List[Tuple[int, int]] = []
        self.spine_normals: List[int] = []
        for sg in db.symmetry_groups:
            for lname, rname in sg.pairs:
                if lname in self.name_to_idx and rname in self.name_to_idx:
                    li, ri = self.name_to_idx[lname], self.name_to_idx[rname]
                    if li == ri:
                        self.spine_normals.append(li)
                    else:
                        self.sym_pairs.append((li, ri))
            for nname in sg.normals:
                if nname in self.name_to_idx:
                    self.spine_normals.append(self.name_to_idx[nname])

        # Symmetric pairwise collision target half-spans (D_x, D_y) for vectorized overlap evaluation
        self.dx_mat = np.zeros((self.n, self.n), dtype=np.float64)
        self.dy_mat = np.zeros((self.n, self.n), dtype=np.float64)
        for i in range(self.n):
            for j in range(i + 1, self.n):
                extra = float(self.well_extra_nm) if (self.pol[i] != 0 and self.pol[j] != 0 and self.pol[i] != self.pol[j]) else 0.0
                pad_x = float(self.channel_spacing_nm)
                pad_y = float(self.channel_spacing_nm) + extra
                dx_ij = 0.5 * (self.w[i] + self.w[j]) + pad_x
                dy_ij = 0.5 * (self.h[i] + self.h[j]) + pad_y
                self.dx_mat[i, j] = dx_ij
                self.dx_mat[j, i] = dx_ij
                self.dy_mat[i, j] = dy_ij
                self.dy_mat[j, i] = dy_ij
        self._pair_scale = self.dx_mat * self.dy_mat
        self._inv_dx = np.where(self.dx_mat > 0.0, 1.0 / np.where(self.dx_mat > 0.0, self.dx_mat, 1.0), 0.0)
        self._inv_dy = np.where(self.dy_mat > 0.0, 1.0 / np.where(self.dy_mat > 0.0, self.dy_mat, 1.0), 0.0)
        self._inv_dx2 = self._inv_dx * self._inv_dx
        self._inv_dy2 = self._inv_dy * self._inv_dy

    def _pack_state(self) -> np.ndarray:
        """Pack `[x_0..x_{N-1}, y_0..y_{N-1}, axis_x]` into a 1D float64 vector."""
        xs = np.array([float(inst.x) for inst in self.insts], dtype=np.float64)
        ys = np.array([float(inst.y) for inst in self.insts], dtype=np.float64)
        if self.db.symmetry_axis_x != 0:
            ax = float(self.db.symmetry_axis_x)
        elif self.n > 0:
            ax = float(np.mean(xs + 0.5 * self.w))
        else:
            ax = 2000.0
        return np.concatenate([xs, ys, np.array([ax], dtype=np.float64)])

    def _compute_lsewl_and_grad(
        self, x: np.ndarray, y: np.ndarray, gamma_nm: float
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        gx = np.zeros_like(x)
        gy = np.zeros_like(y)
        total = 0.0
        inv_g = 1.0 / max(10.0, gamma_nm)
        g = max(10.0, gamma_nm)

        for entries, net_w in zip(self.net_pins, self.net_weights):
            idxs = [e[0] for e in entries]
            px = np.array([x[e[0]] + e[1] for e in entries], dtype=np.float64)
            py = np.array([y[e[0]] + e[2] for e in entries], dtype=np.float64)

            # Log-sum-exp max(px) - min(px) with shift stability
            mx_hi = float(np.max(px))
            ex_hi = np.exp((px - mx_hi) * inv_g)
            sx_hi = float(np.sum(ex_hi))
            lse_xmax = mx_hi + g * np.log(sx_hi)

            mx_lo = float(np.max(-px))
            ex_lo = np.exp((-px - mx_lo) * inv_g)
            sx_lo = float(np.sum(ex_lo))
            lse_xmin = -(mx_lo + g * np.log(sx_lo))

            my_hi = float(np.max(py))
            ey_hi = np.exp((py - my_hi) * inv_g)
            sy_hi = float(np.sum(ey_hi))
            lse_ymax = my_hi + g * np.log(sy_hi)

            my_lo = float(np.max(-py))
            ey_lo = np.exp((-py - my_lo) * inv_g)
            sy_lo = float(np.sum(ey_lo))
            lse_ymin = -(my_lo + g * np.log(sy_lo))

            total += net_w * ((lse_xmax - lse_xmin) + (lse_ymax - lse_ymin))

            wx = net_w * ((ex_hi / sx_hi) - (ex_lo / sx_lo))
            wy = net_w * ((ey_hi / sy_hi) - (ey_lo / sy_lo))
            for k, i_idx in enumerate(idxs):
                gx[i_idx] += wx[k]
                gy[i_idx] += wy[k]

        # Gentle rail orientation potential so PMOS stays above NMOS in standalone analytical mode
        if self.n >= 2:
            span_scale = 0.05 * float(max(1, len(self.net_pins)))
            for i in range(self.n):
                if self.pol[i] > 0:
                    # PMOS prefers higher y
                    total += -span_scale * 0.02 * y[i]
                    gy[i] += -span_scale * 0.02
                elif self.pol[i] < 0:
                    # NMOS prefers lower y
                    total += span_scale * 0.02 * y[i]
                    gy[i] += span_scale * 0.02

        return float(total), gx, gy

    def _compute_overlap_and_grad(
        self, x: np.ndarray, y: np.ndarray
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """Vectorized smooth $C^1$ quartic bell potential $\\phi(u) = (1 - u^2)^2$ for $|u| < 1$."""
        if self.n < 2:
            return 0.0, np.zeros_like(x), np.zeros_like(y)

        cx = x + 0.5 * self.w
        cy = y + 0.5 * self.h
        ddx = cx[:, None] - cx[None, :]
        ddy = cy[:, None] - cy[None, :]
        mask = (self.dx_mat > 0.0) & (np.abs(ddx) < self.dx_mat) & (np.abs(ddy) < self.dy_mat)
        if not np.any(mask):
            return 0.0, np.zeros_like(x), np.zeros_like(y)

        ux = np.where(mask, ddx * self._inv_dx, 0.0)
        uy = np.where(mask, ddy * self._inv_dy, 0.0)
        one_ux2 = np.where(mask, 1.0 - ux * ux, 0.0)
        one_uy2 = np.where(mask, 1.0 - uy * uy, 0.0)
        phix = one_ux2 * one_ux2
        phiy = one_uy2 * one_uy2

        total_ovl = 0.5 * float(np.sum(self._pair_scale * phix * phiy))
        dphix_ddx = -4.0 * ddx * self._inv_dx2 * one_ux2
        dphiy_ddy = -4.0 * ddy * self._inv_dy2 * one_uy2
        df_dx = np.where(mask, self._pair_scale * dphix_ddx * phiy, 0.0)
        df_dy = np.where(mask, self._pair_scale * phix * dphiy_ddy, 0.0)
        gx = np.sum(df_dx, axis=1)
        gy = np.sum(df_dy, axis=1)
        return total_ovl, gx, gy

    def _compute_sym_and_grad(
        self, x: np.ndarray, y: np.ndarray, axis_x: float
    ) -> Tuple[float, np.ndarray, np.ndarray, float]:
        gx = np.zeros_like(x)
        gy = np.zeros_like(y)
        g_ax = 0.0
        total_sym = 0.0

        for li, ri in self.sym_pairs:
            rx = (x[li] + 0.5 * self.w[li]) + (x[ri] + 0.5 * self.w[ri]) - 2.0 * axis_x
            ry = y[li] - y[ri]
            total_sym += rx * rx + ry * ry
            gx[li] += 2.0 * rx
            gx[ri] += 2.0 * rx
            g_ax += -4.0 * rx
            gy[li] += 2.0 * ry
            gy[ri] += -2.0 * ry

        for mi in self.spine_normals:
            rm = (x[mi] + 0.5 * self.w[mi]) - axis_x
            total_sym += 0.5 * rm * rm
            gx[mi] += rm
            g_ax += -rm

        return float(total_sym), gx, gy, float(g_ax)

    def _project_symmetry_subspace(self, vec: np.ndarray) -> np.ndarray:
        """Proximal hard reflection projection maintaining 0-nm symmetry error across iterations."""
        out = vec.copy()
        ax = float(out[2 * self.n])
        min_half_gap = 0.5 * float(self.channel_spacing_nm)
        for li, ri in self.sym_pairs:
            cl = float(out[li]) + 0.5 * float(self.w[li])
            cr = float(out[ri]) + 0.5 * float(self.w[ri])
            half_dist = max(0.5 * float(self.w[li]) + min_half_gap, 0.5 * (abs(cr - ax) + abs(ax - cl)))
            y_avg = 0.5 * (float(out[self.n + li]) + float(out[self.n + ri]))
            out[li] = ax - half_dist - 0.5 * float(self.w[li])
            out[ri] = ax + half_dist - 0.5 * float(self.w[ri])
            out[self.n + li] = y_avg
            out[self.n + ri] = y_avg
        for mi in self.spine_normals:
            out[mi] = ax - 0.5 * float(self.w[mi])
        return out

    def run(self, initialize_spread: bool = False) -> AnalyticalPlacementReport:
        """Execute MAGICAL-style Augmented-Lagrangian global optimization + exact legalization."""
        cfg = self.db.place_cfg
        if self.n == 0:
            return AnalyticalPlacementReport(
                optimizer=cfg.optimAlg,
                iterations_run=0,
                initial_lsewl=0.0,
                final_lsewl=0.0,
                initial_ovl_ratio=0.0,
                final_ovl_ratio=0.0,
                initial_sym_err=0.0,
                final_sym_err=0.0,
                final_lambda_ovl=0.0,
                final_lambda_sym=0.0,
                legalized_hpwl_nm=0,
                legalized_area_um2=0.0,
            )

        if initialize_spread:
            self._init_analytical_seed()

        z = self._pack_state()
        gamma_nm = max(50.0, 250.0 * float(cfg.initWLGamma))

        # Normalization factors matching native `Initialize LSEWL/Overlap/Symmetry factor`
        x0, y0, ax0 = z[: self.n], z[self.n : 2 * self.n], float(z[2 * self.n])
        w0, _, _ = self._compute_lsewl_and_grad(x0, y0, gamma_nm)
        o0, _, _ = self._compute_overlap_and_grad(x0, y0)
        s0, _, _, _ = self._compute_sym_and_grad(x0, y0, ax0)

        total_cell_area = float(np.sum(self.w * self.h))
        f_wl = 1.0 / max(w0, 1000.0)
        f_ovl = 1.0 / max(o0, 0.25 * total_cell_area, 1e5)
        f_sym = 1.0 / max(s0, 1e5)

        lam_ovl = 1.0 if cfg.useOverlap else 0.0
        lam_sym = 1.0 if cfg.useSym else 0.0
        mu_ovl = 2.0 if cfg.useOverlap else 0.0
        mu_sym = 2.0 if cfg.useSym else 0.0

        def _lagrangian_and_grad(vec: np.ndarray, cur_gamma: float) -> Tuple[float, np.ndarray, float, float, float]:
            vx = vec[: self.n]
            vy = vec[self.n : 2 * self.n]
            vax = float(vec[2 * self.n])

            if cfg.useLSEWL:
                wl, gwx, gwy = self._compute_lsewl_and_grad(vx, vy, cur_gamma)
            else:
                wl, gwx, gwy = 0.0, np.zeros_like(vx), np.zeros_like(vy)

            if cfg.useOverlap:
                ovl, gox, goy = self._compute_overlap_and_grad(vx, vy)
            else:
                ovl, gox, goy = 0.0, np.zeros_like(vx), np.zeros_like(vy)

            if cfg.useSym:
                sym, gsx, gsy, gsax = self._compute_sym_and_grad(vx, vy, vax)
            else:
                sym, gsx, gsy, gsax = 0.0, np.zeros_like(vx), np.zeros_like(vy), 0.0

            wl_n = wl * f_wl
            ovl_n = ovl * f_ovl
            sym_n = sym * f_sym

            obj = (
                wl_n
                + lam_ovl * ovl_n
                + 0.5 * mu_ovl * (ovl_n * ovl_n)
                + lam_sym * sym_n
                + 0.5 * mu_sym * (sym_n * sym_n)
            )
            c_ovl = (lam_ovl + mu_ovl * ovl_n) * f_ovl
            c_sym = (lam_sym + mu_sym * sym_n) * f_sym

            grad_x = gwx * f_wl + c_ovl * gox + c_sym * gsx
            grad_y = gwy * f_wl + c_ovl * goy + c_sym * gsy
            grad_ax = c_sym * gsax
            grad = np.concatenate([grad_x, grad_y, np.array([grad_ax], dtype=np.float64)])
            return float(obj), grad, float(wl), float(ovl / max(1.0, total_cell_area)), float(np.sqrt(max(0.0, sym)))

        # Adam state
        m_adam = np.zeros_like(z)
        v_adam = np.zeros_like(z)
        lr = float(cfg.adamLR)
        b1 = float(cfg.adamBeta1)
        b2 = float(cfg.adamBeta2)
        eps = 1e-8
        use_adam = cfg.optimAlg.lower() == "adam"

        init_loss, _, init_wl, init_ovl_r, init_sym_e = _lagrangian_and_grad(z, gamma_nm)
        best_z = z.copy()
        best_metric = float("inf")
        history: List[Dict[str, float]] = []
        iters_done = 0

        for it in range(1, max(1, cfg.maxIters) + 1):
            iters_done = it
            loss, grad, cur_wl, cur_ovl_r, cur_sym_e = _lagrangian_and_grad(z, gamma_nm)
            gnorm = float(np.linalg.norm(grad))
            if gnorm > 1.0:
                grad_clipped = grad / gnorm
            else:
                grad_clipped = grad

            if use_adam:
                m_adam = b1 * m_adam + (1.0 - b1) * grad_clipped
                v_adam = b2 * v_adam + (1.0 - b2) * (grad_clipped * grad_clipped)
                m_hat = m_adam / (1.0 - b1 ** it)
                v_hat = v_adam / (1.0 - b2 ** it)
                z = z - lr * m_hat / (np.sqrt(v_hat) + eps)
            else:
                # Armijo backtracking line-search along steepest descent `-grad_clipped`
                alpha = float(cfg.initAlpha)
                d = -grad_clipped
                slope = float(np.dot(grad, d))
                c1 = min(0.5, max(1e-4, 1.0 - float(cfg.lsConst1)))
                while alpha > float(cfg.minAlpha):
                    cand = z + alpha * d
                    cand_loss, _, _, _, _ = _lagrangian_and_grad(cand, gamma_nm)
                    if cand_loss <= loss + c1 * alpha * slope:
                        break
                    alpha *= float(cfg.multipAlpha)
                z = z + alpha * d

            if cfg.useSym:
                z = self._project_symmetry_subspace(z)

            # Evaluate projected state for accurate tracking & early-stop
            _, _, cur_wl, cur_ovl_r, cur_sym_e = _lagrangian_and_grad(z, gamma_nm)
            feas_metric = cur_wl * f_wl + 20.0 * max(0.0, cur_ovl_r - cfg.thresOVL) + 0.01 * cur_sym_e
            if feas_metric < best_metric:
                best_metric = feas_metric
                best_z = z.copy()

            if it % cfg.updateInterval == 0:
                gamma_nm = max(25.0, gamma_nm * float(cfg.softZeta))
                if cfg.useOverlap:
                    lam_ovl = min(float(cfg.maxLambda), lam_ovl + float(cfg.hardEta) * mu_ovl * max(0.0, cur_ovl_r))
                    if cur_ovl_r > cfg.thresOVL:
                        mu_ovl = min(float(cfg.maxLambda), mu_ovl * (1.0 + float(cfg.hardEta)))
                if cfg.useSym:
                    sym_ratio = (cur_sym_e * cur_sym_e) * f_sym
                    lam_sym = min(float(cfg.maxLambda), lam_sym + float(cfg.hardEta) * mu_sym * sym_ratio)
                    if sym_ratio > cfg.thresSYM:
                        mu_sym = min(float(cfg.maxLambda), mu_sym * (1.0 + float(cfg.hardEta)))

            if it <= 3 or it % 25 == 0 or it == cfg.maxIters:
                history.append(
                    {
                        "iter": float(it),
                        "lsewl": round(cur_wl, 2),
                        "ovl_ratio": round(cur_ovl_r, 5),
                        "sym_err_nm": round(cur_sym_e, 2),
                        "lambda_ovl": round(lam_ovl, 4),
                    }
                )

            # Early convergence check once constraints are well within thresholds
            if it >= 40 and cur_ovl_r <= cfg.thresOVL * 0.25 and cur_sym_e <= 5.0 and gnorm < 1e-3:
                break

        _, _, final_wl, final_ovl_r, final_sym_e = _lagrangian_and_grad(best_z, gamma_nm)

        # Write continuous global placement back and run exact symmetry/well-aware legalizer
        self._unpack_continuous_and_legalize(best_z)
        leg_hpwl = self._compute_exact_hpwl_nm()
        leg_bb = self.db.compute_core_bbox()

        return AnalyticalPlacementReport(
            optimizer=cfg.optimAlg,
            iterations_run=iters_done,
            initial_lsewl=round(init_wl, 2),
            final_lsewl=round(final_wl, 2),
            initial_ovl_ratio=round(init_ovl_r, 5),
            final_ovl_ratio=round(final_ovl_r, 5),
            initial_sym_err=round(init_sym_e, 2),
            final_sym_err=round(final_sym_e, 2),
            final_lambda_ovl=round(lam_ovl, 4),
            final_lambda_sym=round(lam_sym, 4),
            legalized_hpwl_nm=leg_hpwl,
            legalized_area_um2=round(leg_bb.area / 1e6, 4),
            history_tail=history[-6:],
        )

    def _init_analytical_seed(self) -> None:
        """Initialize symmetrical jittered center positions for standalone `analytical` mode."""
        vertical = self.db.shared_cfg.symisland_is_vertical
        ax = 5000.0
        paired = set()
        for k, (li, ri) in enumerate(self.sym_pairs):
            paired.add(li)
            paired.add(ri)
            l_inst = self.insts[li]
            r_inst = self.insts[ri]
            l_inst.rotate_time = 0
            l_inst.mirror_flag = 1 if vertical else 0
            r_rot, r_mir = mirror_partner_orientation(l_inst.rotate_time, l_inst.mirror_flag, vertical)
            r_inst.rotate_time = r_rot
            r_inst.mirror_flag = r_mir
            y_seed = (1500.0 if self.pol[li] < 0 else 4500.0) + 400.0 * k
            offset = 600.0 + 250.0 * (k % 2)
            r_inst.x = int(ax + offset)
            l_inst.x = int(ax - offset - l_inst.width)
            l_inst.y = int(y_seed)
            r_inst.y = int(y_seed)

        for m_k, mi in enumerate(self.spine_normals):
            paired.add(mi)
            m_inst = self.insts[mi]
            m_inst.rotate_time = 0
            m_inst.mirror_flag = 0
            m_inst.x = int(ax - 0.5 * m_inst.width)
            m_inst.y = 500 if self.pol[mi] < 0 else (6200 + 400 * m_k)

        for idx, inst in enumerate(self.insts):
            if idx not in paired:
                inst.x = int(ax + 2500 + 300 * idx)
                inst.y = int(1500 + 600 * idx)
            self.w[idx] = float(inst.width)
            self.h[idx] = float(inst.height)
        self.db.symmetry_axis_x = int(ax)

    def _unpack_continuous_and_legalize(self, vec: np.ndarray) -> None:
        """Legalize continuous coordinates onto 5-nm grid with 0 overlap, 0-nm symmetry error, and well separation."""
        cx_cont = vec[: self.n] + 0.5 * self.w
        cy_cont = vec[self.n : 2 * self.n] + 0.5 * self.h
        ax_cont = float(vec[2 * self.n])
        self.legalize_placement(cx_cont, cy_cont, ax_cont)

    def legalize_placement(
        self,
        cx_target: Optional[np.ndarray] = None,
        cy_target: Optional[np.ndarray] = None,
        axis_x_target: Optional[float] = None,
        use_cpsat: bool = True,
    ) -> Box:
        """Exact analog legalizer guaranteeing:
        1. Zero device overlap + `channel_spacing_nm` routing channels
        2. Exact 0-nm reflection symmetry across integer-grid `symmetry_axis_x`
        3. Contiguous PMOS / NMOS well separation (`well_extra_nm`)
        4. Manufacturing grid alignment (`mfg_grid_nm = 5 nm`) & positive origin (`origin_nm = 1000 nm`).
        """
        if cx_target is None:
            cx_target = np.array([float(inst.x) + 0.5 * float(inst.width) for inst in self.insts], dtype=np.float64)
        if cy_target is None:
            cy_target = np.array([float(inst.y) + 0.5 * float(inst.height) for inst in self.insts], dtype=np.float64)
        if axis_x_target is None:
            axis_x_target = float(self.db.symmetry_axis_x) if self.db.symmetry_axis_x else float(np.mean(cx_target))

        if use_cpsat and self.n > 0:
            from .cpsat_placer import CPSATPlacer

            cp_legalizer = CPSATPlacer(
                self.db,
                channel_spacing_nm=self.channel_spacing_nm,
                origin_nm=self.origin_nm,
            )
            cp_bb = cp_legalizer.legalize(cx_target, cy_target, axis_x_target, max_time_sec=3.0)
            if cp_bb is not None:
                return cp_bb

        rules = self.db.rules
        vertical = self.db.shared_cfg.symisland_is_vertical
        sp_x = self.channel_spacing_nm
        sp_y = self.channel_spacing_nm
        half_sp_x = rules.snap_up(sp_x // 2)
        well_gap = max(sp_y, self.well_extra_nm)

        axis_x = 0  # Pack relative to local symmetry axis `x = 0`, then shift to `origin_nm`
        placed_xy: Dict[int, Tuple[int, int]] = {}
        assigned = set()

        # Organize symmetric units into polarity bands: NMOS (-1) bottom -> neutral (0) -> PMOS (+1) top
        # Each unit is either ("pair", li, ri, y_avg, half_dist, pol) or ("spine", mi, mi, y_avg, 0.0, pol)
        units_by_pol: Dict[int, List[Tuple[str, int, int, float, float]]] = {-1: [], 0: [], 1: []}

        for li, ri in self.sym_pairs:
            assigned.add(li)
            assigned.add(ri)
            l_inst = self.insts[li]
            r_inst = self.insts[ri]
            r_rot, r_mir = mirror_partner_orientation(l_inst.rotate_time, l_inst.mirror_flag, vertical)
            r_inst.rotate_time = r_rot
            r_inst.mirror_flag = r_mir
            y_avg = 0.5 * (float(cy_target[li]) + float(cy_target[ri]))
            h_dist = 0.5 * (abs(float(cx_target[li]) - axis_x_target) + abs(float(cx_target[ri]) - axis_x_target))
            pol = int(self.pol[li])
            units_by_pol[pol].append(("pair", li, ri, y_avg, h_dist))

        for mi in self.spine_normals:
            assigned.add(mi)
            pol = int(self.pol[mi])
            units_by_pol[pol].append(("spine", mi, mi, float(cy_target[mi]), 0.0))

        y_cursor = 0
        prev_band_has_items = False

        for pol in (-1, 0, 1):
            band = sorted(units_by_pol[pol], key=lambda item: item[3])
            if not band:
                continue
            if prev_band_has_items:
                y_cursor = rules.snap_up(y_cursor + well_gap)

            # Group adjacent `"pair"` units with similar target `y` into up to 2 pairs per row
            idx_b = 0
            first_in_band = True
            while idx_b < len(band):
                kind, u1, v1, y1, d1 = band[idx_b]
                if not first_in_band:
                    y_cursor = rules.snap_up(y_cursor + sp_y)
                first_in_band = False

                if kind == "spine":
                    m_inst = self.insts[u1]
                    mw, mh = m_inst.physical_size()
                    # Ensure `mw // 2` is grid-aligned (PCells on 5nm grid have even 10nm widths like 1650 -> 825)
                    mx = axis_x - rules.snap(mw // 2)
                    placed_xy[u1] = (mx, y_cursor)
                    y_cursor = rules.snap_up(y_cursor + mh)
                    idx_b += 1
                else:
                    row_pairs = [(u1, v1, d1)]
                    h1 = self.insts[v1].height
                    if idx_b + 1 < len(band) and band[idx_b + 1][0] == "pair":
                        _, u2, v2, y2, d2 = band[idx_b + 1]
                        # Merge into a 2-pair row when continuous optimizer placed them in a close y-band
                        if abs(y2 - y1) <= 0.65 * max(h1, self.insts[v2].height):
                            row_pairs.append((u2, v2, d2))
                            idx_b += 1
                    idx_b += 1

                    # Sort pairs from inner (closest to symmetry axis) to outer
                    row_pairs.sort(key=lambda t: t[2])
                    rx_cursor = axis_x + half_sp_x
                    row_max_h = 0
                    for li, ri, _ in row_pairs:
                        r_inst = self.insts[ri]
                        rw, rh = r_inst.physical_size()
                        rx = rules.snap_up(rx_cursor)
                        lx = 2 * axis_x - rx - rw
                        placed_xy[ri] = (rx, y_cursor)
                        placed_xy[li] = (lx, y_cursor)
                        rx_cursor = rx + rw + sp_x
                        row_max_h = max(row_max_h, rh)
                    y_cursor = rules.snap_up(y_cursor + row_max_h)

            prev_band_has_items = True

        # Place any remaining ungrouped external devices (`external_nodes_index_`) in polarity-separated flank columns
        ext_indices = [i for i in range(self.n) if i not in assigned]
        if ext_indices:
            if placed_xy:
                cur_xmax = max(placed_xy[k][0] + self.insts[k].width for k in placed_xy)
                ext_x_base = rules.snap_up(cur_xmax + max(sp_x, well_gap))
            else:
                ext_x_base = 0
            ext_sorted = sorted(ext_indices, key=lambda k: (int(self.pol[k]), float(cy_target[k]), float(cx_target[k])))
            ey_cursor = 0
            prev_pol: Optional[int] = None
            col_w = 0
            col_x = ext_x_base
            max_col_h = max(6000, y_cursor)
            for k in ext_sorted:
                inst = self.insts[k]
                iw, ih = inst.physical_size()
                ipol = int(self.pol[k])
                gap = 0 if prev_pol is None else (well_gap if ipol != prev_pol else sp_y)
                if prev_pol is not None and ey_cursor + gap + ih > max_col_h:
                    col_x = rules.snap_up(col_x + col_w + max(sp_x, well_gap))
                    ey_cursor = 0
                    col_w = 0
                    gap = 0
                ey = rules.snap_up(ey_cursor + gap)
                placed_xy[k] = (col_x, ey)
                ey_cursor = ey + ih
                col_w = max(col_w, iw)
                prev_pol = ipol

        # Shift all coordinates & `symmetry_axis_x` by integer grid delta so `min_x == origin_nm, min_y == origin_nm`
        min_x = min(xy[0] for xy in placed_xy.values())
        min_y = min(xy[1] for xy in placed_xy.values())
        dx = rules.snap(self.origin_nm - min_x)
        dy = rules.snap(self.origin_nm - min_y)

        for idx, (px, py) in placed_xy.items():
            self.insts[idx].x = px + dx
            self.insts[idx].y = py + dy
        self.db.symmetry_axis_x = axis_x + dx
        return self.db.compute_core_bbox()

    def _compute_exact_hpwl_nm(self) -> int:
        total = 0
        for net in self.db.nets.values():
            if net.is_power or net.is_ground or len(net.pin_indices) < 2:
                continue
            xs: List[int] = []
            ys: List[int] = []
            for pidx in net.pin_indices:
                pin = self.db.pins[pidx]
                inst = self.db.instances[pin.instance_name]
                pboxes = inst.transformed_port_boxes().get(pin.port_name, [])
                if pboxes:
                    cx = sum(s[2].center[0] for s in pboxes) // len(pboxes)
                    cy = sum(s[2].center[1] for s in pboxes) // len(pboxes)
                else:
                    cx, cy = inst.bbox.center
                xs.append(cx)
                ys.append(cy)
            total += (max(xs) - min(xs)) + (max(ys) - min(ys))
        return total
