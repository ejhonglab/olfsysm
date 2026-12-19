"""Tests of the curve between the APL's potential and its inhibition (`fit_mb_model`'s
`apl_curve_claws` / `apl_curve_boutons` / `apl_curve_ref` / `apl_curve_n` /
`apl_curve_ceiling` / `apl_curve_thr`, olfsysm's `mp.kc.apl_curve_*`; off by default, on
Tom's word of 2026-12-18, for the KC-remapping queue's E191).

(a) Off (the default, or the curve's values set with both switches off), every output is
that of the build before the option (olfsysm cde8ac3), frozen in
test_data/apl_curve/off.npz, with 0 differing: the spike counts, the APL's potentials (bit
for bit) and, where tuned, the tuned threshold and APL weight scales, of the
one-row-per-KC hemibrain model at fixed parameters, and of a reduced hemibrain claw +
bouton model with connectome APL weights tuned with the APL driven by the claws
(`pn_claw_to_apl`), with both divisive gains, driven by KC spikes, split into the 529
coupled arbor units, and in units with both gains (for the claw + bouton models also each
claw's and bouton's drive summed over time, and each unit's potential so summed).
(b) At its linear setting (exponent 1, no ceiling, no threshold, the defaults) the curve
on at every site changes nothing: the same runs give the frozen outputs exactly, tuning
included.
(c) Each curve (powers 2 and 4, a Hill curve and a saturating one with a ceiling at twice
the reference, a threshold, and one combining an exponent, a ceiling and a threshold) at
the claws, the boutons and both, under one APL and in the units, and with each divisive
gain, gives the boutons, claws and APL potentials (each unit's) of a numpy integration of
olfsysm's steps from the PN rates with `apl_curve`, to 1e-9 of their largest value, and
they differ from the linear ones; the potentials stay non-negative. With the APL driven
by KC spikes the integration takes the saved spikes; in the one-row-per-KC model each
KC's potential follows its step with the curved inhibition.
(d) Through tuning: each curve, under one APL and in the units (and with both gains),
tunes to the target response rate, the tuned parameters fixed give the tuned outputs
again (`fit_mb_model` and the fixed-parameter simulator), and the same parameters without
the curve do not.
(e) `olfsysm.apl_curve(mp, A)` (the simulation's own function) and the numpy port agree,
every curve passes through the reference, the linear setting returns positive potentials
exactly; bad values are refused, in pyolfsysm and in olfsysm's own checks; output params
and model IDs carry the curve only with a switch on, and nothing (IDs, cache keys) changes
without it.

To re-freeze (only with a build whose outputs are known good, e.g. olfsysm cde8ac3, with
which it was frozen): `python test/test_apl_curve.py --freeze`. The freezing uses only what
cde8ac3's pyolfsysm has.
"""
from contextlib import contextmanager
from functools import lru_cache
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import olfsysm as osm
from pyolfsysm.mb_model import (fit_mb_model, megamat_orn_deltas, connectome_wPNKC,
    make_fixed_param_kc_simulator, fixed_params_to_fit_mb_model_kws, _get_fixed_params,
    format_model_params, onestep_lr_cache_key, glomerulus_col, KC_ID
)

pytestmark = pytest.mark.filterwarnings('ignore')

# (not from conftest, so that the file can also be run as a script, to freeze)
FROZEN = Path(__file__).resolve().parent / 'test_data' / 'apl_curve' / 'off.npz'

COMMON = dict(make_plots=False, silent=True)
# the one-row-per-KC hemibrain model (olfsysm's branch without claws), at
# test_kc_accommodation.py's fixed parameters
PERKC = dict(weight_divisor=20, fixed_thr=333.0, wAPLKC=2.6, **COMMON)
# a reduced hemibrain claw + bouton model (`reduced_wPNKC`), APL driven by the claws
BOUTON = dict(one_row_per_claw=True, prat_claws=True, prat_boutons=True,
    use_connectome_APL_weights=True, pn_claw_to_apl=True, **COMMON
)
# (divisive tuning needs more iterations, see `fit_mb_model`'s `apl_inh_divisive`; with
# both gains, the reduced model's tuning also needs a smaller learning rate, or a step
# makes wKCAPL_scale negative)
DIVISIVE = dict(apl_inh_divisive=True, bouton_inh_divisive=True, max_iters=1000,
    sp_lr_coeff=1.0
)
UNITS = dict(apl_unit_coupling=1.0)
N_ODORS = 4
# the tuned claw + bouton runs (kwargs beyond BOUTON)
TUNED: Dict[str, Dict[str, Any]] = dict(
    bouton=dict(),
    bouton_div=DIVISIVE,
    bouton_spiking=dict(pn_claw_to_apl=False),
    units=UNITS,
    units_div={**UNITS, **DIVISIVE},
)
RUN_NAMES = ('perkc',) + tuple(TUNED)

# olfsysm's dynamics, saved in every run here (the run variables size their buffers from
# these when created)
SAVE = dict(save_inh_sims=True, save_claw_sims=True, save_apl_unit_sims=True,
    save_spike_recordings=True, save_nves_sims=True
)


@lru_cache(maxsize=None)
def reduced_wPNKC() -> pd.DataFrame:
    """test_model_timing's reduced hemibrain claw + bouton wiring: the boutons of every
    3rd glomerulus, and the claws (from those) of every 4th KC."""
    wPNKC = connectome_wPNKC(prat_claws=True, prat_boutons=True)
    gloms = wPNKC.columns.get_level_values(glomerulus_col)
    wPNKC = wPNKC.loc[:, gloms.isin(gloms.unique()[::3])]
    wPNKC = wPNKC[(wPNKC != 0).any(axis='columns')]
    kc_ids = wPNKC.index.get_level_values(KC_ID)
    return wPNKC[kc_ids.isin(kc_ids.unique()[::4])]


def bouton_inputs(orn: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """The ORN input (its first `N_ODORS` odors, the wiring's glomeruli) and kwargs of the
    reduced claw + bouton model."""
    wPNKC = reduced_wPNKC().copy()
    gloms = wPNKC.columns.get_level_values(glomerulus_col)
    return orn[orn.index.isin(gloms)].iloc[:, :N_ODORS], dict(BOUTON, _wPNKC=wPNKC)


@contextmanager
def model_params(**kc_attrs):
    """`osm.ModelParams` (as `fit_mb_model` creates it) with `kc_attrs` set on `mp.kc`
    (e.g. `SAVE`, so the run variables have buffers for the dynamics)."""
    orig = osm.ModelParams

    class ModelParams(orig):
        def __init__(self):
            super().__init__()
            for k, v in kc_attrs.items():
                setattr(self.kc, k, v)

    osm.ModelParams = ModelParams
    try:
        yield
    finally:
        osm.ModelParams = orig


def run(orn: pd.DataFrame, kws: Dict[str, Any], kc_attrs: Optional[Dict[str, Any]] = None
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """`fit_mb_model(orn, **kws)` with the dynamics saved (and `kc_attrs` on `mp.kc`):
    spike counts, and params with 'mp' and 'rv'."""
    with model_params(**SAVE, **(kc_attrs or dict())):
        _, s, _, p = fit_mb_model(orn, return_olfsysm_vars=True, **kws)
    return s, p


def run_kws(name: str, orn: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """The ORN input and `fit_mb_model` kwargs of the run `name` (of `RUN_NAMES`)."""
    if name == 'perkc':
        return orn, dict(PERKC)
    sub, kws = bouton_inputs(orn)
    return sub, {**kws, **TUNED[name]}


def outputs(name: str, s: pd.DataFrame, p: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """The compared outputs of a run (see the module docstring, (a))."""
    rv = p['rv']
    out = {'spike_counts': s.to_numpy().astype(np.int32),
        'kc_ids': s.index.get_level_values(KC_ID).to_numpy(),
        'inh': np.stack([np.array(x) for x in rv.kc.inh_sims]),
    }
    if name != 'perkc':
        out['claw_sums'] = np.stack([np.asarray(x).sum(axis=1) for x in rv.kc.claw_sims])
        out['bouton_sums'] = np.stack([np.nansum(np.asarray(x), axis=1)
            for x in rv.pn.bouton_sims
        ])
        fixed = _get_fixed_params(p)
        out['tuned'] = np.array([float(np.asarray(fixed[k]).item()) for k in sorted(fixed)
            if np.ndim(fixed[k]) == 0
        ])
        out['tuned_names'] = np.array([k for k in sorted(fixed) if np.ndim(fixed[k]) == 0])
    if p['mp'].kc.n_apl_units > 1:
        out['unit_sums'] = np.stack([np.asarray(x).sum(axis=1)
            for x in rv.kc.apl_unit_inh_sims
        ])
    return out


def frozen_runs(orn: pd.DataFrame, kc_attrs: Optional[Dict[str, Any]] = None,
    extra=None) -> Dict[str, Dict[str, np.ndarray]]:
    """{name: outputs} of the frozen runs, with `kc_attrs` set on `mp.kc` and the kwargs
    `extra(name)` (a dict) passed to each."""
    out = dict()
    for name in RUN_NAMES:
        sub, kws = run_kws(name, orn)
        if extra is not None:
            kws.update(extra(name))
        s, p = run(sub, kws, kc_attrs)
        out[name] = outputs(name, s, p)
    return out


def freeze() -> None:
    """Writes `FROZEN` from this build's runs (without the option)."""
    orn = megamat_orn_deltas()
    arrays = dict()
    for name, out in frozen_runs(orn).items():
        for k, v in out.items():
            arrays[f'{name}__{k}'] = v
    bi = osm.build_info()
    meta = dict(olfsysm_commit=bi['git_hash'], git_dirty=bi['git_dirty'],
        cpp_dirty=bi['cpp_dirty'], source_sha256=bi['source_sha256'],
        build_host=bi['build_host'], odors=[str(c) for c in orn.columns]
    )
    arrays['meta'] = np.array(json.dumps(meta))
    FROZEN.parent.mkdir(exist_ok=True)
    np.savez_compressed(FROZEN, **arrays)
    print(f'wrote {FROZEN}: {meta}')


# ---------------------------------------------------------------------------------------
# (what follows needs the option, so is not used by `freeze`)

def _curve_api():
    from pyolfsysm import mb_model
    return mb_model


# the curves of the queue's E191 (`fit_mb_model` kwargs beyond the reference)
CURVES: Dict[str, Dict[str, float]] = dict(
    P2=dict(apl_curve_n=2.0),
    P4=dict(apl_curve_n=4.0),
    H=dict(apl_curve_n=4.0, apl_curve_ceiling=2.0),
    S=dict(apl_curve_ceiling=2.0),
    T=dict(apl_curve_thr=0.67),
    NCT=dict(apl_curve_n=3.0, apl_curve_ceiling=4.0, apl_curve_thr=0.2),
)
SITES: Dict[str, Dict[str, bool]] = dict(
    c=dict(apl_curve_claws=True),
    b=dict(apl_curve_boutons=True),
    cb=dict(apl_curve_claws=True, apl_curve_boutons=True),
)
GAINS: Dict[str, Dict[str, bool]] = dict(
    none=dict(),
    claws=dict(apl_inh_divisive=True),
    boutons=dict(bouton_inh_divisive=True),
)
# olfsysm's values with the curve off
CURVE_OFF = dict(apl_curve_claws=False, apl_curve_boutons=False, apl_curve_ref=0.0,
    apl_curve_n=1.0, apl_curve_ceiling=np.inf, apl_curve_thr=0.0
)
# relative tolerance of the numpy integration against olfsysm (of the largest value)
PORT_RTOL = 1e-9
# odors integrated in (c) (of the `N_ODORS` simulated)
PORT_ODORS = (0, 1)


@pytest.fixture(scope='module')
def orn():
    return megamat_orn_deltas()


@pytest.fixture(scope='module')
def frozen():
    with np.load(FROZEN, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    out = {name: dict() for name in RUN_NAMES}
    for k, v in arrays.items():
        if k != 'meta':
            name, var = k.split('__')
            out[name][var] = v
    return json.loads(str(arrays['meta'])), out


def n_diff(a: np.ndarray, b: np.ndarray) -> int:
    assert a.shape == b.shape
    return int((a != b).sum())


def check_against_frozen(frozen, runs, label: str) -> None:
    meta, expected = frozen
    assert meta['cpp_dirty'] == 0
    for name, out in runs.items():
        assert set(out) == set(expected[name]), name
        for k, v in out.items():
            e = expected[name][k]
            if k == 'spike_counts':
                print(f'{label}, {name}: {n_diff(v, e)}/{v.size} spike counts differ from '
                    f'{meta["olfsysm_commit"][:10]} ({int(v.sum())} spikes)'
                )
            assert np.array_equal(v, e), f'{label}, {name}: {k} differs'


def test_off_equals_frozen(orn, frozen):
    """(a) Unset, and with the curve's values set but both switches off, every run gives
    the frozen outputs exactly, with no curve parameter in the params."""
    mb = _curve_api()
    mp = osm.ModelParams()
    assert {k: getattr(mp.kc, k) for k in CURVE_OFF} == CURVE_OFF
    check_against_frozen(frozen, frozen_runs(orn), 'unset')

    values = dict(apl_curve_ref=3.0, apl_curve_n=4.0, apl_curve_ceiling=2.0,
        apl_curve_thr=0.3
    )
    check_against_frozen(frozen, frozen_runs(orn, kc_attrs=values), 'values, switches off')

    sub, kws = run_kws('bouton', orn)
    _, _, _, p = fit_mb_model(sub, **kws)
    assert not any(k in p for k in mb.APL_CURVE_PARAMS)


def test_linear_setting_equals_frozen(orn, frozen):
    """(b) Both switches on (the claws' alone without boutons) at the linear setting (the
    defaults, given or not), every run gives the frozen outputs exactly, tuning included,
    with the curve recorded in the params."""
    def extra(name):
        on = dict(apl_curve_claws=True, apl_curve_ref=5.3)
        if name != 'perkc':
            on['apl_curve_boutons'] = True
        return on

    check_against_frozen(frozen, frozen_runs(orn, extra=extra), 'linear, defaults unset')

    linear = dict(apl_curve_n=1.0, apl_curve_ceiling=np.inf, apl_curve_thr=0.0)
    check_against_frozen(frozen, frozen_runs(orn, extra=lambda n: {**extra(n), **linear}),
        'linear, defaults given'
    )
    sub, kws = run_kws('bouton', orn)
    _, _, _, p = fit_mb_model(sub, **kws, **extra('bouton'))
    assert {k: p[k] for k in p if k.startswith('apl_curve')} == extra('bouton')


# ---------------------------------------------------------------------------------------
# (c) the curve against a numpy integration of olfsysm's steps

def set_curve(mp, **kws) -> None:
    """Sets the curve's olfsysm parameters (`CURVE_OFF`, updated with `kws`) on `mp.kc`,
    and the divisive gains (off unless in `kws`)."""
    for k, v in {**CURVE_OFF, **{k: v for k, v in kws.items()
            if k.startswith('apl_curve')}}.items():
        setattr(mp.kc, k, v)
    mp.kc.apl_inh_divisive = bool(kws.get('apl_inh_divisive', False))
    mp.pn.bouton_inh_divisive = bool(kws.get('bouton_inh_divisive', False))


class Wiring:
    """The fixed pieces of olfsysm's KC layer for one run (sim_KC_layer), for `integrate`.
    """
    def __init__(self, mp, rv):
        assert mp.kc.wPNKC_one_row_per_claw and mp.pn.preset_wAPLPN
        assert mp.pn.preset_wPNAPL and mp.pn.bouton_ves_p == 0
        assert not (mp.kc.claw_dynamics or mp.kc.allow_net_inh_per_claw)
        assert mp.kc.claw_inh_pool == 0 and not mp.kc.use_kc_kc_inh
        self.W = np.asarray(rv.kc.wPNKC, dtype=float)
        self.wk = np.asarray(rv.kc.wAPLKC, dtype=float).ravel()
        self.wka = np.asarray(rv.kc.wKCAPL, dtype=float).ravel()
        self.wpn = np.asarray(rv.pn.wAPLPN, dtype=float).ravel()
        self.wpa = np.asarray(rv.pn.wPNAPL, dtype=float).ravel()
        btn_glom = np.full(self.wpn.size, -1)
        for g, btns in enumerate(rv.pn.pn_to_Btns):
            btn_glom[list(btns)] = g
        assert (btn_glom >= 0).all()
        self.btn_glom = btn_glom
        self.claw_to_kc = np.asarray(rv.kc.claw_to_kc)
        self.n = int(mp.kc.n_apl_units)
        if self.n > 1:
            self.Ukc = sparse.csr_matrix(rv.kc.wAPLKC_units)
            self.Uka = sparse.csr_matrix(rv.kc.wKCAPL_units)
            self.Upn = sparse.csr_matrix(rv.pn.wAPLPN_units)
            self.Upa = sparse.csr_matrix(rv.pn.wPNAPL_units)
            self.C = sparse.csr_matrix(rv.kc.apl_unit_coupling)
            self.csum = self.C @ np.ones(self.n)
        self.t0 = int(round((mp.time_start - mp.time_pre_start) / mp.time_dt))
        self.k = mp.time_dt / mp.kc.apl_taum
        self.k_is = mp.time_dt / mp.kc.tau_apl2kc
        ref_dt = mp.kc.apl_spike_ref_dt
        self.spike_drive = 1e4 * (ref_dt / mp.time_dt) if ref_dt > 0 else 1e4


def curve_of(mp):
    """The curve of `mp.kc.apl_curve_*` (the numpy port, `apl_curve`)."""
    mb = _curve_api()
    return lambda A: mb.apl_curve(A, ref=mp.kc.apl_curve_ref, n=mp.kc.apl_curve_n,
        ceiling=mp.kc.apl_curve_ceiling, thr=mp.kc.apl_curve_thr
    )


def integrate(mp, w: Wiring, pn: np.ndarray, spikes: Optional[np.ndarray] = None,
    nves: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """One odor's boutons, claws and APL potentials (units x steps) by olfsysm's steps
    (sim_KC_layer, pn_to_kc_drive_at_t), from its PN rates `pn` (glomeruli x steps), with
    the curve and divisive gains of `mp`. With the APL driven by KC spikes
    (`pn_claw_to_apl=False`), `spikes` and `nves` are the odor's saved spikes and
    vesicle fractions (KCs x steps), at the steps before."""
    curve = curve_of(mp)
    f_claws = curve if mp.kc.apl_curve_claws else (lambda A: A)
    f_boutons = curve if mp.kc.apl_curve_boutons else (lambda A: A)
    spiking = not mp.kc.pn_claw_to_apl
    if spiking:
        assert spikes is not None and nves is not None

    T = pn.shape[1]
    inh = np.zeros((w.n, T))
    Is = np.zeros((w.n, T))
    boutons = np.full((w.wpn.size, T), np.nan)
    claws = np.zeros((w.wk.size, T))
    for t in range(w.t0 + 1, T):
        A = inh[:, t - 1]
        if w.n > 1:
            kc_inh = w.wk * (w.Ukc @ f_claws(A))
            b_inh = w.wpn * (w.Upn @ f_boutons(A))
        else:
            kc_inh = w.wk * f_claws(A)[0]
            b_inh = w.wpn * f_boutons(A)[0]

        b = pn[w.btn_glom, t]
        if mp.pn.bouton_inh_divisive:
            b = b / (1.0 + np.maximum(b_inh, 0.0))
        else:
            b = b - b_inh
        b = np.maximum(b, 0.0)
        boutons[:, t] = b

        x = w.W @ b
        if mp.kc.apl_inh_divisive:
            x = x / (1.0 + np.maximum(kc_inh, 0.0))
        else:
            x = x - kc_inh
        x = np.maximum(x, 0.0)
        claws[:, t] = x

        prev = inh[:, t - 1]
        if spiking:
            act = nves[:, t - 1] * spikes[:, t - 1]
            claw_in = w.wka * act[w.claw_to_kc]
            if w.n > 1:
                dIs = -Is[:, t - 1] + w.spike_drive * (w.Uka @ claw_in)
            else:
                dIs = -Is[:, t - 1] + w.spike_drive * claw_in.sum()
            kc_drive = Is[:, t - 1]
            Is[:, t] = Is[:, t - 1] + dIs * w.k_is
        elif w.n > 1:
            kc_drive = w.Uka @ (w.wka * x)
        else:
            kc_drive = np.array([w.wka @ x])
        if w.n > 1:
            drive = kc_drive + w.Upa @ (w.wpa * b)
            d = (-prev + w.n * drive) + w.C @ prev - w.csum * prev
        else:
            d = -prev + kc_drive + np.array([w.wpa @ b])
        inh[:, t] = prev + d * w.k
    return dict(boutons=boutons, claws=claws, inh=inh)


def max_rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    a = np.nan_to_num(np.asarray(a, dtype=float))
    b = np.nan_to_num(np.asarray(b, dtype=float))
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


class Base:
    """A tuned run of the reduced claw + bouton model (`TUNED[name]`), its parameters then
    fixed: olfsysm's variables, the linear run's saved outputs and the reference (the
    mean APL potential over the units, the odors and the steps the odor is on)."""
    def __init__(self, orn, name: str):
        sub, kws = run_kws(name, orn)
        kws = {k: v for k, v in kws.items() if k not in DIVISIVE}
        s, p = run(sub, kws)
        self.sub, self.kws, self.s0, self.params = sub, kws, s, p
        self.mp, self.rv = p['mp'], p['rv']
        self.w = Wiring(self.mp, self.rv)
        self.pn = [np.array(x) for x in self.rv.pn.pn_sims]
        self.linear = self.saved()
        on = slice(int(round((self.mp.time_stim_start - self.mp.time_pre_start) /
            self.mp.time_dt)), int(round((self.mp.time_stim_end - self.mp.time_pre_start) /
            self.mp.time_dt))
        )
        self.ref = float(np.mean([x[0, on].mean() for x in self.linear['inh_mean']]))
        assert self.ref > 0

    def saved(self) -> Dict[str, Any]:
        # (copies: the arrays pybind11 returns can be views of olfsysm's buffers, which
        # the next run overwrites)
        rv = self.rv
        out = dict(claws=[np.array(x) for x in rv.kc.claw_sims],
            boutons=[np.array(x) for x in rv.pn.bouton_sims],
            inh_mean=[np.array(x) for x in rv.kc.inh_sims],
            spikes=[np.array(x) for x in rv.kc.spike_recordings],
            nves=[np.array(x) for x in rv.kc.nves_sims],
            spike_counts=np.array(rv.kc.spike_counts),
        )
        out['inh'] = ([np.array(x) for x in rv.kc.apl_unit_inh_sims]
            if self.mp.kc.n_apl_units > 1 else out['inh_mean']
        )
        return out

    def run_with(self, **kws) -> Dict[str, Any]:
        """olfsysm's outputs at the fixed parameters with the curve / gains of `kws`."""
        set_curve(self.mp, **kws)
        osm.run_KC_sims(self.mp, self.rv, False)
        out = self.saved()
        set_curve(self.mp)
        return out


@pytest.fixture(scope='module')
def base_one(orn):
    return Base(orn, 'bouton')


@pytest.fixture(scope='module')
def base_units(orn):
    return Base(orn, 'units')


@pytest.fixture(scope='module')
def base_spiking(orn):
    return Base(orn, 'bouton_spiking')


def check_port(base: Base, kws: Dict[str, Any], label: str) -> None:
    out = base.run_with(apl_curve_ref=base.ref, **kws)
    set_curve(base.mp, apl_curve_ref=base.ref, **kws)
    try:
        for i in PORT_ODORS:
            spiking = dict(spikes=out['spikes'][i], nves=out['nves'][i]) if (
                not base.mp.kc.pn_claw_to_apl) else dict()
            ported = integrate(base.mp, base.w, base.pn[i], **spiking)
            for k in ('boutons', 'claws', 'inh'):
                d = max_rel_diff(ported[k], out[k][i])
                assert d <= PORT_RTOL, f'{label}, odor {i}: {k} differ by {d:.3g}'
            assert np.array_equal(np.isnan(ported['boutons']), np.isnan(out['boutons'][i]))
            assert np.allclose(ported['inh'].mean(axis=0), out['inh_mean'][i][0],
                rtol=0, atol=PORT_RTOL * np.abs(out['inh_mean'][i]).max()
            )
            assert out['inh'][i].min() >= 0
            # (the curve does something here)
            assert max_rel_diff(out['claws'][i], base.linear['claws'][i]) > 1e-6, label
    finally:
        set_curve(base.mp)


@pytest.mark.parametrize('site', SITES)
@pytest.mark.parametrize('curve', CURVES)
@pytest.mark.parametrize('apl', ['one', 'units'])
def test_curve_matches_integration(apl, curve, site, request):
    """(c) Each curve at each site, under one APL and in the units (subtractive)."""
    base = request.getfixturevalue(f'base_{apl}')
    check_port(base, {**CURVES[curve], **SITES[site]}, f'{apl} {curve}-{site}')


@pytest.mark.parametrize('gain', ['claws', 'boutons'])
@pytest.mark.parametrize('curve, site', [('P4', 'cb'), ('S', 'cb'), ('H', 'c'),
    ('T', 'b')]
)
@pytest.mark.parametrize('apl', ['one', 'units'])
def test_curve_with_gain_matches_integration(apl, curve, site, gain, request):
    """(c) Curves with each divisive gain (the curved inhibition divides)."""
    base = request.getfixturevalue(f'base_{apl}')
    check_port(base, {**CURVES[curve], **SITES[site], **GAINS[gain]},
        f'{apl} {curve}-{site} {gain} divisive'
    )


@pytest.mark.parametrize('kws', [{**CURVES['P4'], **SITES['cb']},
    {**CURVES['S'], **SITES['c'], **GAINS['claws']}, {**CURVES['T'], **SITES['b']}],
    ids=['P4-cb', 'S-c-claws-divisive', 'T-b']
)
def test_curve_spiking_apl_matches_integration(base_spiking, kws):
    """(c) With the APL driven by KC spikes (`pn_claw_to_apl=False`), from the saved
    spikes."""
    check_port(base_spiking, kws, 'spiking')


def test_curve_perkc(orn):
    """(c) In the one-row-per-KC model (APL>KC inhibition, the claws' switch), each KC's
    potential takes its step with the curved inhibition (where it does not spike), the
    curve changes the spike counts, and at the linear setting nothing changes."""
    mb = _curve_api()
    sub = orn.iloc[:, :2]
    s0, p0 = run(sub, dict(PERKC), dict(save_vm_sims=True))
    mp, rv = p0['mp'], p0['rv']
    inh0 = np.array(rv.kc.inh_sims[0])
    t0 = int(round((mp.time_start - mp.time_pre_start) / mp.time_dt))
    ref = float(inh0[0, t0:].mean())

    s1, p1 = run(sub, dict(PERKC, apl_curve_claws=True, apl_curve_ref=ref,
        apl_curve_n=4.0, apl_curve_ceiling=2.0), dict(save_vm_sims=True)
    )
    assert not s1.equals(s0)
    mp, rv = p1['mp'], p1['rv']
    W = np.asarray(rv.kc.wPNKC, dtype=float)
    wk = np.asarray(rv.kc.wAPLKC, dtype=float).ravel()
    k = mp.time_dt / mp.kc.taum
    for i in range(2):
        pn = np.asarray(rv.pn.pn_sims[i])
        Vm = np.asarray(rv.kc.vm_sims[i])
        spikes = np.asarray(rv.kc.spike_recordings[i])
        inh = np.asarray(rv.kc.inh_sims[i])[0]
        f = mb.apl_curve(inh, ref=ref, n=4.0, ceiling=2.0)
        ts = np.arange(t0 + 1, pn.shape[1])
        pred = Vm[:, ts - 1] + (-Vm[:, ts - 1] + W @ pn[:, ts] - np.outer(wk, f[ts - 1])) * k
        quiet = spikes[:, ts] == 0
        d = np.abs(pred - Vm[:, ts])[quiet].max() / np.abs(Vm[:, ts]).max()
        assert d <= PORT_RTOL, d
        # (and not with the linear inhibition)
        lin = Vm[:, ts - 1] + (-Vm[:, ts - 1] + W @ pn[:, ts] - np.outer(wk, inh[ts - 1])) * k
        assert np.abs(lin - Vm[:, ts])[quiet].max() / np.abs(Vm[:, ts]).max() > 1e-6

    s2, _ = run(sub, dict(PERKC, apl_curve_claws=True, apl_curve_ref=ref))
    assert s2.equals(s0)


# ---------------------------------------------------------------------------------------
# (d) through tuning

def tuned_response_rate_ok(r: pd.DataFrame, p: Dict[str, Any]) -> bool:
    target = 0.1
    return abs(r.values.mean() - target) <= p['sp_acc'] * target + 1e-12


@pytest.mark.parametrize('apl, curve, site, gain', [
    ('one', 'P4', 'cb', 'none'), ('one', 'S', 'cb', 'none'), ('one', 'H', 'c', 'none'),
    ('one', 'T', 'b', 'none'), ('one', 'H', 'cb', 'both'),
    ('units', 'P4', 'cb', 'none'), ('units', 'S', 'b', 'none'),
    ('units', 'NCT', 'c', 'both'),
])
def test_curve_through_tuning(apl, curve, site, gain, request):
    """(d) A curve tunes to the target, its tuned parameters fixed give the same outputs
    (`fit_mb_model` and the fixed-parameter simulator), and without the curve they do
    not."""
    base = request.getfixturevalue(f'base_{apl}')
    curve_kws = {**CURVES[curve], **SITES[site], 'apl_curve_ref': base.ref}
    gain_kws = DIVISIVE if gain == 'both' else dict()
    kws = {**base.kws, **gain_kws}

    r, s, _, p = fit_mb_model(base.sub, **kws, **curve_kws)
    assert tuned_response_rate_ok(r, p), r.values.mean()
    assert {k: p[k] for k in p if k.startswith('apl_curve')} == curve_kws
    fixed = _get_fixed_params(p)
    # (apl_unit_coupling, if any, is among both)
    fixed_kws = {**{k: v for k, v in kws.items() if k not in ('max_iters', 'sp_lr_coeff')},
        **fixed_params_to_fit_mb_model_kws(fixed)
    }
    _, s_fixed, _, _ = fit_mb_model(base.sub, **{**fixed_kws, **curve_kws})
    assert s_fixed.equals(s)

    sim_kws = {k: v for k, v in kws.items() if k not in ('max_iters', 'sp_lr_coeff')}
    simulate, initial = make_fixed_param_kc_simulator(base.sub, initial_params=fixed,
        **sim_kws, **curve_kws
    )
    assert ('apl_unit_coupling' in initial) == (apl == 'units')
    _, s_sim = simulate(dict())
    assert s_sim.equals(s)

    _, s_linear, _, _ = fit_mb_model(base.sub, **fixed_kws)
    assert not s_linear.equals(s)


# ---------------------------------------------------------------------------------------
# (e) the function, checks, params and IDs

def test_olfsysm_curve_function():
    """(e) `olfsysm.apl_curve` against the numpy port, through the reference, the linear
    setting exact, any shape, and refused without valid values."""
    mb = _curve_api()
    rng = np.random.default_rng(0)
    ref = 3.7
    A = np.concatenate([[-1.0, -0.0, 0.0, ref, 1e-300, 1e300], rng.uniform(0, 20, 500)])
    mp = osm.ModelParams()
    with pytest.raises(ValueError, match='apl_curve_ref'):
        osm.apl_curve(mp, A)

    for name, kws in {'linear': dict(), **CURVES, 'n0.5': dict(apl_curve_n=0.5),
            'ceiling4/3': dict(apl_curve_ceiling=4 / 3)}.items():
        set_curve(mp, apl_curve_ref=ref, **kws)
        got = osm.apl_curve(mp, A)
        assert got.shape == A.shape
        assert np.array_equal(osm.apl_curve(mp, A.reshape(2, -1)), got.reshape(2, -1))
        expected = curve_of(mp)(A)
        assert np.allclose(got, expected, rtol=1e-14, atol=0), name
        assert (got >= 0).all() and (got[A <= 0] == 0).all()
        f_ref = osm.apl_curve(mp, np.array([ref]))[0]
        assert abs(f_ref - ref) <= 16 * np.spacing(ref), (name, f_ref)
        # (finite, and the ceiling bounds it)
        assert np.isfinite(got).all() or np.isinf(mp.kc.apl_curve_ceiling)
        assert (got <= mp.kc.apl_curve_ceiling * ref * (1 + 1e-12)).all()
        if name == 'linear':
            assert np.array_equal(got, np.maximum(A, 0))

    set_curve(mp, apl_curve_ref=ref, apl_curve_thr=0.5)
    got = osm.apl_curve(mp, np.array([0.5 * ref, 0.75 * ref, ref, 2 * ref]))
    assert np.allclose(got, [0.0, 0.5 * ref, ref, 3 * ref], rtol=1e-15)


@pytest.mark.parametrize('bad', [dict(apl_curve_ref=0.0), dict(apl_curve_ref=np.nan),
    dict(apl_curve_ref=-1.0), dict(apl_curve_n=0.0), dict(apl_curve_n=np.inf),
    dict(apl_curve_ceiling=1.0), dict(apl_curve_ceiling=np.nan),
    dict(apl_curve_thr=1.0), dict(apl_curve_thr=-0.1)], ids=format_model_params
)
def test_bad_values_refused(base_one, bad):
    """(e) olfsysm refuses bad values with a switch on (and the function always);
    pyolfsysm refuses them too."""
    mb = _curve_api()
    base = base_one
    kws = {'apl_curve_ref': base.ref, **bad}
    for site in SITES.values():
        set_curve(base.mp, **kws, **site)
        try:
            with pytest.raises(ValueError, match='apl_curve'):
                osm.run_KC_sims(base.mp, base.rv, False)
            with pytest.raises(ValueError, match='apl_curve'):
                osm.apl_curve(base.mp, np.ones(3))
        finally:
            set_curve(base.mp)
    with pytest.raises(ValueError, match='apl_curve'):
        mb.apl_curve_param_dict(apl_curve_claws=True, **kws)
    with pytest.raises(ValueError, match='apl_curve'):
        fit_mb_model(base.sub, **base.kws, apl_curve_claws=True, **kws)
    # (off, the values are not looked at)
    set_curve(base.mp, **kws)
    try:
        osm.run_KC_sims(base.mp, base.rv, False)
    finally:
        set_curve(base.mp)


def test_refused_without_requirements(orn):
    """(e) The boutons' switch needs APL>bouton weights (olfsysm) / `prat_boutons`
    (pyolfsysm); a value needs a switch on, and a switch the reference."""
    sub = orn.iloc[:, :2]
    with pytest.raises(ValueError, match='prat_boutons'):
        fit_mb_model(sub, **PERKC, apl_curve_boutons=True, apl_curve_ref=1.0)
    with pytest.raises(ValueError, match='require apl_curve_claws'):
        fit_mb_model(sub, **PERKC, apl_curve_n=2.0)
    with pytest.raises(ValueError, match='require apl_curve_ref'):
        fit_mb_model(sub, **PERKC, apl_curve_claws=True)

    _, p = run(sub, dict(PERKC))
    mp, rv = p['mp'], p['rv']
    set_curve(mp, apl_curve_boutons=True, apl_curve_ref=1.0)
    with pytest.raises(ValueError, match='preset_wAPLPN'):
        osm.run_KC_sims(mp, rv, False)


def test_params_and_ids(orn):
    """(e) Model IDs and LR cache keys do not change with the curve off (its kwargs at
    their defaults), and name it with a switch on."""
    mb = _curve_api()
    kws = dict(weight_divisor=20)
    off = dict(apl_curve_claws=False, apl_curve_boutons=False, apl_curve_ref=None,
        apl_curve_n=None, apl_curve_ceiling=None, apl_curve_thr=None
    )
    assert format_model_params({**kws, **off}) == format_model_params(kws)
    assert onestep_lr_cache_key({**kws, **off}) == onestep_lr_cache_key(kws)
    on = dict(apl_curve_claws=True, apl_curve_ref=3.0, apl_curve_n=4.0)
    assert 'apl-curve-claws_True' in format_model_params({**kws, **on})
    assert 'apl-curve-n_4' in format_model_params({**kws, **on})
    assert onestep_lr_cache_key({**kws, **on}) != onestep_lr_cache_key(kws)
    assert mb.apl_curve_param_dict() == dict()
    assert mb.apl_curve_param_dict(**on) == on


if __name__ == '__main__':
    if sys.argv[1:] == ['--freeze']:
        freeze()
    else:
        sys.exit(f'usage: {sys.argv[0]} --freeze')
