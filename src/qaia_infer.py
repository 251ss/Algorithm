from __future__ import annotations

import json
import math
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

import qaia_models as qm

LENGTHS = (648, 1296, 1944, 3888)
RATES = (0.5, 2.0 / 3.0, 0.75)
BANDS = (('rw6', 'rw7', 'rw8', 'rw9'), ('rw5', 'rw7', 'rw9'), ('rw7',))
BAND_LIMITS = ((6.5, 7.5, 8.5), (6.0, 8.0), ())
BASE_CONFIG_KEYS = tuple((n, round(n * rate), band) for n in LENGTHS
                    for rate, bands in zip(RATES, BANDS) for band in bands)
CONFIG_KEYS = tuple((*key, half) for key in BASE_CONFIG_KEYS for half in ('low', 'high'))
SCHEMA = (11, 'DULQALogBarrier', 50, 6, 'float16')
SCHEMA_FIELDS = ('schema_version', 'decoder', 'n_steps', 'max_initial_states', 'float_dtype')


def choose_config(n: int, k: int, mean_rw: float, snr: float | None = None) -> tuple[int, int, str, str]:
    rate = k / n
    ri = min(range(len(RATES)), key=lambda i: abs(RATES[i] - rate))
    length = min(LENGTHS, key=lambda size: abs(size - n))
    band = BANDS[ri][sum(mean_rw > edge for edge in BAND_LIMITS[ri])]
    snr32 = float(np.float32(snr)) if snr is not None else math.nan
    half = "high" if math.isfinite(snr32) and snr32 > qm.snr_reference(RATES[ri]) else "low"
    return length, round(length * RATES[ri]), band, half


CLASS_FIELDS = ("dt", "alpha", "xi", "mu", "nu", "beta", "Gamma", "rho", "kappa_gate", "theta_q", "eta_nag",
                "c_curv", "c_pre", "gamma_ema", "kappa_opp")
PARAM_FIELDS = (*CLASS_FIELDS, "gamma", "lambda0", "eta", "tau", "omega", *qm.ADAPTIVE_FIELDS, "qam_lsb", "qam_msb")
SCALAR_FIELDS = ("c0", "sigma_x0", "sigma_y0", "kappa0", "snr_c0", "kappa_q", "use_ladder", "n_info_blocks", "pert_floor", "qam_sel", "ensemble_mode", "cons_alpha", "sigma_r")



def params_from_model(model: qm.DULQALogBarrier, *, qam=False) -> dict[str, Any]:
    """Export trained parameters as inference-ready float32 values (all transforms applied)."""
    with torch.no_grad():
        sx, sy, kappa = model.initial_perturbation()
        out: dict[str, Any] = {
            "dt": F.softplus(model.dt_raw).cpu().numpy().astype(np.float32),
            "alpha": F.softplus(model.alpha_raw).cpu().numpy().astype(np.float32),
            "xi": F.softplus(model.xi_raw).cpu().numpy().astype(np.float32),
            "mu": torch.sigmoid(model.mu_raw).cpu().numpy().astype(np.float32),
            "nu": model.nu.cpu().numpy().astype(np.float32),
            "gamma": model.gamma.cpu().numpy().astype(np.float32),
            "lambda0": F.softplus(model.lambda0_raw).cpu().numpy().astype(np.float32),
            "eta": model.eta.cpu().numpy().astype(np.float32),
            "beta": F.softplus(model.beta_raw).cpu().numpy().astype(np.float32),
            "tau": (0.99 * torch.sigmoid(model.tau_raw)).cpu().numpy().astype(np.float32),
            "omega": model.omega.cpu().numpy().astype(np.float32),
            "theta_q": model.theta_q.cpu().numpy().astype(np.float32),
            "c_curv": model.c_curv.clamp(-1.5, 1.5).cpu().numpy().astype(np.float32),
            "c_pre": F.softplus(model.c_pre_raw).cpu().numpy().astype(np.float32),
            "gamma_ema": model.gamma_ema_raw.sigmoid().cpu().numpy().astype(np.float32),
            "qam_lsb": model.qam_lsb_raw.sigmoid().cpu().numpy() if qam else np.zeros(model.n_steps, np.float32),
            "qam_msb": (.35 * model.qam_msb_raw.sigmoid()).cpu().numpy() if qam else np.zeros(model.n_steps, np.float32),
            "qam_sel": np.float32(0.),
            "ensemble_mode": np.float32(0.),
            "cons_alpha": np.float32(0.),
            "sigma_r": np.float32(0.),
            "use_ladder": np.float32(model.use_ladder),
            "n_info_blocks": np.float32(model.n_info_blocks),
            "pert_floor": np.float32(model.pert_floor),
            "eta_nag": model.eta_nag.cpu().numpy().astype(np.float32),
            "kappa_q": np.float32(F.softplus(model.kappa_q_raw).item()),
            "Gamma": model.Gamma.cpu().numpy().astype(np.float32),
            "rho": torch.sigmoid(model.rho_raw).cpu().numpy().astype(np.float32),
            "kappa_gate": (0.95 * torch.sigmoid(model.kappa_gate_raw)).cpu().numpy().astype(np.float32),
            "kappa_opp": (0.95 * torch.sigmoid(model.kappa_opp_raw)).cpu().numpy().astype(np.float32),
            "c0": np.float32(model.c0.detach().cpu().item()),
            "sigma_x0": np.float32(sx.item()),
            "sigma_y0": np.float32(sy.item()),
            "kappa0": np.float32(kappa.item()),
            **{name: getattr(model, name).detach().cpu().numpy().astype(np.float32)
               for name in qm.ADAPTIVE_FIELDS},
            "snr_c0": np.float32(model.snr_c0.detach().cpu().item()),
        }
    validate_params(out, model.n_steps)
    return out


def validate_params(params: Mapping[str, Any], n_steps: int = 50, *, quantized: bool = False) -> None:
    for name in PARAM_FIELDS:
        if name not in params:
            raise ValueError(f"missing parameter field {name}")
        arr = np.asarray(params[name], dtype=np.float32)
        expected = (n_steps, 2) if name in CLASS_FIELDS else (n_steps,)
        if arr.shape != expected:
            raise ValueError(f"{name} has shape {arr.shape}, expected {expected}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} contains non-finite values")
    upper = lambda v: np.float32(np.float16(v) if quantized else v)
    for name in ("kappa_gate", "kappa_opp"):
        vals = np.asarray(params[name], dtype=np.float32)
        if np.any((vals < 0.) | (vals > upper(.95))):
            raise ValueError(f"{name} must preserve a nonzero check channel")
    if np.any((np.asarray(params["tau"]) < 0) | (np.asarray(params["tau"]) > upper(0.99))):
        raise ValueError("tau exceeds the log-barrier limit")
    for name, low, high in (("omega", 0., .98), ("theta_q", -.5, .90), ("eta_nag", 0., 1.),
                            ("c_curv", -1.5, 1.5), ("gamma_ema", 0., 1.),
                            ("qam_lsb", 0., 1.), ("qam_msb", 0., .35)):
        arr = np.asarray(params[name])
        if np.any((arr < np.float32(low)) | (arr > upper(high))):
            raise ValueError(f"{name} must be in [{low}, {high}]")
    for name in SCALAR_FIELDS:
        if name not in params or not math.isfinite(float(params[name])):
            raise ValueError(f"missing or non-finite scalar {name}")
    if np.any(np.asarray(params["c_pre"]) < 0.0) or float(params["use_ladder"]) not in (0.0, 1.0):
        raise ValueError("invalid preconditioner or ladder switch")
    if float(params["n_info_blocks"]) not in (0, 4, 5, 6, 7, 8) or not 0 <= float(params["pert_floor"]) <= .5:
        raise ValueError("invalid colored-block count or perturbation floor")
    if not 0. <= float(params["qam_sel"]) <= 1.:
        raise ValueError("qam_sel must be in [0, 1]")
    if float(params["ensemble_mode"]) not in (0., 1., 2.) or float(params["cons_alpha"]) not in (0., .25):
        raise ValueError("invalid ensemble or consensus setting")
    if np.float32(params["sigma_r"]) not in (0., np.float32(.12), upper(.12)):
        raise ValueError("sigma_r must be 0 or 0.12")
    if float(params["kappa_q"]) <= 0:
        raise ValueError("kappa_q must be positive")
    if float(params["sigma_x0"]) < 0 or float(params["sigma_y0"]) < 0:
        raise ValueError("initial perturbation scales must be nonnegative")


def _tensor_params(params: Mapping[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: torch.as_tensor(params[name], dtype=torch.float32, device=device) for name in (*PARAM_FIELDS, *SCALAR_FIELDS)}


def qam_enabled(params):
    return bool(np.any(params["qam_msb"]) or np.any(params["qam_lsb"]) or params["qam_sel"])


def lane_temperature(mode, lane, snr, reference):
    raw = ((np.float32(snr) - np.float32(reference)) * np.float32(.5)
           if snr is not None and math.isfinite(snr) else np.float32(0.))
    if mode == 2 and lane == 5:
        return max(np.float32(-2.), min(np.float32(.10), raw))
    delta = max(np.float32(-2.), min(np.float32(2.), raw))
    shifts = ((0., -.12, .12, -.24, .24, 0.) if mode == 1 else (0., -.15, .15, -.25, .25, 0.))
    return max(np.float32(-2.), min(np.float32(2.), delta + np.float32(shifts[lane] if mode else 0.)))


def select_ensemble(x, unsat, bicm, joint, qam_sel, cons_alpha, valid=None):
    if isinstance(qam_sel, torch.Tensor) or qam_sel:
        channel = (1. - qam_sel) * bicm + qam_sel * joint
        if valid is not None:
            channel = torch.where(valid & (qam_sel > 0.), channel, bicm)
    else:
        channel = bicm
    best_s = (-channel + 200. * unsat).argmin(dim=1)
    best = x[torch.arange(len(x), device=x.device), best_s]
    if cons_alpha:
        minimum = unsat.amin(dim=1, keepdim=True)
        w = (-cons_alpha * (unsat - minimum)).double().exp().float()
        accum = torch.zeros_like(best)
        for s in range(x.shape[1]):
            accum = accum + w[:, s:s+1] * qm.phi_pade(2. * x[:, s])
        best = torch.where(minimum > 0., accum, best)
    return (~(best >= 0.)).to(torch.uint8)


def qam_available(params, n, snr):
    if not qam_enabled(params) or n % 2 or snr is None or not math.isfinite(snr):
        return False
    with np.errstate(over='ignore', under='ignore', divide='ignore'):
        var = .5 * np.exp((-math.log(10.) / 10.) * snr)
        return bool(var > 0. and np.isfinite(var) and np.isfinite(np.float32(-.2 / var)))


@torch.inference_mode()
def decode(
    r: torch.Tensor, graph: qm.SparseParityGraph, params: Mapping[str, Any],
    *, S: int = 6, seed: int = 0x9E3779B97F4A7C15, snr: float | None = None,
    noise: tuple[torch.Tensor, torch.Tensor] | None = None, low_params=None,
) -> torch.Tensor:
    """CPU reference and tensor inference; each trajectory starts from the channel."""
    if not 1 <= S <= 6:
        raise ValueError("S must be in [1, 6]")
    if r.ndim != 2 or r.shape[1] != graph.N:
        raise ValueError(f"r must have shape (B,{graph.N})")
    if not len(r):
        return torch.empty_like(r, dtype=torch.uint8)
    r = r.float()
    snr = None if snr is None else float(np.float32(snr))
    if low_params is None:
        low_params = params.get('low_params')
    params = quantize_params(params)
    mode, alpha = int(params['ensemble_mode']), float(params['cons_alpha'])
    if mode == 2 and (snr is None or not math.isfinite(snr)):
        mode = 0
    rescue = mode == 2 and S == 6
    if rescue and low_params is None:
        raise ValueError('mode 2 requires the paired low schedule')
    low = quantize_params(low_params) if rescue else params
    if S > 1 and noise is None:
        noise = qm.xorshift64_noise(len(r), 6 if mode else S, graph.N, seed=seed, device=r.device)
    reference = qm.snr_reference((graph.N - graph.M) / graph.N)
    use_joint = float(params['qam_sel']) > 0.
    def build(bank, lane):
        p = _tensor_params(bank, r.device)
        blocks = int(bank['n_info_blocks'])
        qam = qam_available(bank, graph.N, snr)
        plan = qm.make_block_plan(graph, blocks, fast=qam, lane_id=lane) if blocks else None
        return dict(p=p, qam_enabled=qam, block_plan=plan, use_ladder=bool(bank['use_ladder']),
                    sigma_r=.12 if bank['sigma_r'] else 0.)
    plans = [build(low if rescue and s == 5 else params, s) for s in range(S)] if mode else [build(params, 0)]
    def tile(llr, perturb):
        if not mode:
            return decode_tensors(llr, graph, S=S, snr=snr, noise=perturb, cons_alpha=alpha, **plans[0])
        terminal = []
        for s, plan in enumerate(plans):
            pair = None if not s else tuple(z[:, s-1:s] for z in perturb)
            terminal.append(decode_tensors(llr, graph, S=1, snr=snr, noise=pair, lane=s,
                            delta=lane_temperature(mode, s, snr, reference), terminal=True,
                            score_joint=use_joint, **plan))
        x, u, bicm, joint, valid = (torch.cat(t, dim=1) for t in zip(*terminal, strict=True))
        return select_ensemble(x, u, bicm, joint, float(params['qam_sel']), alpha, valid)
    size = 64 if r.device.type == 'cpu' else len(r)
    return torch.cat([tile(r[i:i+size], None if noise is None else tuple(z[i:i+size] for z in noise))
                      for i in range(0, len(r), size)])


@torch.inference_mode()
def decode_tensors(r, graph, p, *, S, snr, noise, use_ladder=False, block_plan=None, qam_enabled=False,
                   lane=0, delta=None, terminal=False, score_joint=False, cons_alpha=0., sigma_r=0.):
    B, d = r.shape
    rate = (d - graph.M) / d
    rms = torch.sqrt(torch.mean(r * r, dim=-1, keepdim=True) + 1e-6)
    r_tilde = r / rms
    if r.device.type == "cpu" and snr is not None:
        # The Rust input scanner consumes the header as binary32.
        snr = float(np.float32(snr))
    qam = qm.qam_channel(r, rms, snr, S) if qam_enabled else None
    delta_snr = r.new_tensor(delta) if delta is not None else (torch.where(torch.isfinite(snr), ((snr - qm.snr_reference(rate)) * .5).clamp(-2., 2.), 0.)
                 if isinstance(snr, torch.Tensor) else r.new_tensor(qm.snr_offset(snr, qm.snr_reference(rate))))
    beta, alpha_mat, xi_deg, c0_eff = qm.adaptive_schedule(
        graph, delta_snr, **{name: p[name] for name in
                            ("beta", "alpha", "xi", "gamma", "c0", *qm.ADAPTIVE_FIELDS, "snr_c0")}
    )
    x0 = c0_eff * r_tilde
    channel_noise = None
    tilt = r.new_tensor(sigma_r) if sigma_r else None
    q = qm.phi_pade(p["kappa_q"] * r_tilde.abs())
    if S == 1:
        x = x0
        y = torch.zeros_like(x)
        if lane:
            eps, mom = (z[:, 0] for z in noise)
            if sigma_r:
                channel_noise = (tilt, 1. - q * q, eps)
            if use_ladder:
                factor = qm.LADDER[lane - 1]
                eps, mom = eps * factor, mom * factor
            conf = qm.phi_pade(p['kappa0'] * r_tilde)
            floor = p['pert_floor']
            x = x + (p['sigma_x0'] * (floor + (1. - floor) * (1. - conf * conf))) * eps
            y = p['sigma_y0'] * mom
    else:
        eps, eta_noise = qm.initial_noise(r, S, *noise, use_ladder)
        if sigma_r:
            raw = torch.cat((torch.zeros_like(r[:, None]), noise[0]), dim=1).reshape(B*S, d)
            channel_noise = (tilt, (1. - q*q).repeat_interleave(S, dim=0), raw)
        conf = qm.phi_pade(p["kappa0"] * r_tilde).unsqueeze(1)
        floor = p["pert_floor"]
        low_conf = floor + (1.0 - floor) * (1.0 - conf * conf)
        x_pert = x0.unsqueeze(1) + p["sigma_x0"] * low_conf * eps
        x = torch.cat((x0.unsqueeze(1), x_pert), dim=1).reshape(B * S, d)
        y_pert = p["sigma_y0"] * eta_noise
        y = torch.cat((torch.zeros((B, 1, d), dtype=r.dtype, device=r.device), y_pert), dim=1).reshape(B * S, d)
        r_tilde = r_tilde.unsqueeze(1).expand(B, S, d).reshape(B * S, d)

    ct = graph.col_type
    dt_mat = p["dt"][:, ct]
    mu_mat = p["mu"][:, ct]
    nu_mat = p["nu"][:, ct]
    neg_gamma_field = -p["Gamma"][:, ct]
    rho = p["rho"][:, ct]
    kappa_gate = p["kappa_gate"][:, ct]
    kappa_opp = p["kappa_opp"][:, ct]
    eta_nag = p["eta_nag"][:, ct]
    xi_static = xi_deg[:, None, :] * (1.0 - p["theta_q"][:, ct][:, None, :] * q)
    lam_mat = p["lambda0"].unsqueeze(1) * qm.schedule_exp(p["eta"].unsqueeze(1) * (graph.row_weights.unsqueeze(0) - 7.0))

    c_curv, c_pre, gamma_ema = (p[name][:, ct] for name in ("c_curv", "c_pre", "gamma_ema"))
    if block_plan is not None:
        x = qm.colored_dynamics(x, y, r_tilde, block_plan, beta=beta, eta_nag=eta_nag,
                                dt=dt_mat, mu=mu_mat, nu=nu_mat, alpha=alpha_mat, rho=rho,
                                neg_gamma=neg_gamma_field, xi=xi_static, gate=kappa_gate, gate_opp=kappa_opp, c_curv=c_curv,
                                c_pre=c_pre, ema=gamma_ema, lam=lam_mat, tau=p["tau"], omega=p["omega"],
                                qam=qam, qam_msb=p["qam_msb"], qam_lsb=p["qam_lsb"], channel_noise=channel_noise)
    else:
        s_bar = torch.zeros_like(x)
        for t in range(50):
            s = qm.phi_pade(beta[t] * (x + eta_nag[t] * y))
            s2 = s * s
            e_excl, p_full = graph.check_products(s)
            tau_t = p["tau"][t]
            lam_tau = lam_mat[t].unsqueeze(0) * tau_t
            row_factor = lam_tau * (1.0 - p["omega"][t] * p_full) / (1.0 + tau_t * p_full)
            contrib = e_excl * row_factor.unsqueeze(-1)
            check_eff, s_bar = qm.curved_checks(graph, contrib, s, s_bar, c_curv[t], c_pre[t], gamma_ema[t])
            transverse = neg_gamma_field[t] * s * torch.sqrt(1.0 - 0.99 * s2)
            r_eff = qm.annealed_channel(r_tilde, channel_noise, t)
            channel = alpha_mat[t] * (1.0 - rho[t] * s2) * qm.qam_field(r_eff, s, qam, p["qam_msb"][t], p["qam_lsb"][t])
            check_gain = 1.0 - torch.where(s * check_eff >= 0., kappa_gate[t], kappa_opp[t]) * s2
            check_term = (xi_static[t, :, None, :] * check_gain.view(B, S, d)).view_as(x) * check_eff
            y = mu_mat[t] * y + dt_mat[t] * (transverse + channel + check_term)
            x = nu_mat[t] * x + y

    if S == 1 and not terminal:
        return (x < 0.0).to(torch.uint8)
    sigma = torch.where(x >= 0., torch.ones_like(x), -torch.ones_like(x))
    unsat = graph.count_unsat(x).view(B, S)
    bicm = (r_tilde * sigma).sum(dim=-1)
    if qam is None and score_joint:
        qam = qm.qam_channel(r, rms, snr, S)
    joint = bicm
    valid = torch.zeros_like(bicm, dtype=torch.bool)
    if qam is not None:
        u, bias, valid = qam
        valid = valid[:, 0]
        even, odd = sigma[:, ::2], sigma[:, 1::2]
        joint = (2. * ((2. * u * even + bias * odd) + u * even * odd)).sum(dim=-1)
    data = x.view(B, S, d), unsat, bicm.view(B, S), joint.view(B, S)
    mask = valid.view(B, S)
    return (*data, mask) if terminal else select_ensemble(*data, p['qam_sel'], cons_alpha, mask)


def dumps_compact(value: Any) -> str:
    """Write the shortest round-trippable float32 decimals without quoting them."""
    if isinstance(value, np.float32):
        if not np.isfinite(value):
            raise ValueError("non-finite float32 value")
        return str(value)
    if isinstance(value, (list, tuple, np.ndarray)):
        return "[" + ",".join(dumps_compact(x) for x in value) + "]"
    if isinstance(value, dict):
        return "{" + ",".join(json.dumps(k) + ":" + dumps_compact(v) for k, v in value.items()) + "}"
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def loads_params(text: str) -> dict[str, Any]:
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("parameter JSON root must be an object")
    return obj


def migrate_v10(values: Mapping[str, Any]) -> dict[str, Any]:
    return dict(values, kappa_opp=values['kappa_gate'], sigma_r=0.)


def quantize_params(values: Mapping[str, Any]) -> dict[str, Any]:
    params = dict(ensemble_mode=0., cons_alpha=0.) | dict(values)
    if 'kappa_opp' not in params and 'sigma_r' not in params:
        params = migrate_v10(params)
    # Validate before rounding so an invalid block count/floor cannot round into a valid one.
    validate_params(params, quantized=True)
    for name in PARAM_FIELDS:
        params[name] = np.asarray(params[name], dtype=np.float32).astype(np.float16).astype(np.float32)
    for name in SCALAR_FIELDS:
        params[name] = np.float32(np.float16(np.float32(params[name])))
    validate_params(params, quantized=True)
    return params


def migrate_v8(values: Mapping[str, Any]) -> dict[str, Any]:
    return dict(values, qam_lsb=np.zeros(50, np.float32), qam_msb=np.zeros(50, np.float32), qam_sel=0.)


def normalize_config(config: Mapping[str, Any]) -> dict[str, Any]:
    return quantize_params(config["params"])


def load_config(path: Any, N: int, K: int, mean_rw: float, snr: float | None = None) -> dict[str, Any]:
    """Load the half-precision schedule selected by geometry and measured SNR."""
    from pathlib import Path

    doc = loads_params(Path(path).read_text(encoding="utf-8"))
    if tuple(doc.get(name) for name in SCHEMA_FIELDS) not in (SCHEMA, (10, *SCHEMA[1:]), (9, *SCHEMA[1:])):
        raise ValueError("unsupported parameter file")
    key = choose_config(N, K, mean_rw, snr)
    match = [c for c in doc["configs"] if (c["N"], c["K"], c["band"], c["snr_band"]) == key]
    if len(match) != 1:
        raise ValueError(f"expected one schedule for {key}; found {len(match)}")
    params = normalize_config(match[0])
    if int(params['ensemble_mode']) == 2:
        low = next(c for c in doc['configs'] if (c['N'], c['K'], c['band'], c['snr_band']) == (*key[:3], 'low'))
        params['low_params'] = normalize_config(low)
    return params
