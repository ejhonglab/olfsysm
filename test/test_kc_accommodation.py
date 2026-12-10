"""Tests of threshold accommodation in the KCs (`fit_mb_model`'s `kc_accom_k` and
`kc_accom_tau`, olfsysm's `mp.kc.accom_k` / `mp.kc.accom_tau`; off by default, on Tom's
word of 2026-12-10, for the KC-remapping queue's E176).

(a) Off (the default, or `kc_accom_k=0.0` at any time constant), the spike counts are
those of the build before the option (olfsysm b1e89d7), frozen in
test_data/kc_accommodation/off.npz, with 0 differing: the one-row-per-KC hemibrain model
at fixed parameters with APL on, with APL off at a 2 s pulse, with a refractory period and
spike-frequency adaptation (the per-KC branch of olfsysm's spike check, which the option
also uses), and tuned (with its tuned threshold and APL weight); and the hemibrain bouton
model (the claw branch of olfsysm's `sim_KC_layer`), with and without adaptation.
(b) With k > 0, sustained firing to a long constant input (a 2 s odor pulse) falls over
time, and more for larger k, with APL off and with APL on; no KC x odor count rises with
k, and with APL off fewer KCs respond (it acts below threshold, so it changes which KCs
fire).
(c) The low-pass has the time constant it is named for: with APL's output at 0 (KCs
independent), every KC's first spike to the odor's step input is where a numpy port of
the rule puts it, from the KC's potential without spiking (which it follows until its
first spike), at time constants of 50, 150 and 500 ms; the port, given a planted unit
step, reaches 1 - 1/e at one time constant; and a time constant 1.5 times off puts some
first spikes elsewhere.
(d) The fixed-parameter simulator matches `fit_mb_model` with the option, in both KC
branches, and tuning runs with it on. (e) Bad values are refused, in pyolfsysm and in
olfsysm's own checks; model IDs and cache keys do not change without the option.

To re-freeze (only with a build whose outputs are known good, e.g. olfsysm b1e89d7, with
which it was frozen): `python test/test_kc_accommodation.py --freeze`. The freezing uses
only what b1e89d7's pyolfsysm has.
"""
import json
import math
from pathlib import Path
import sys
from typing import List, Tuple

import numpy as np
import pytest

import olfsysm as osm
from pyolfsysm.mb_model import (fit_mb_model, format_model_params,
    make_fixed_param_kc_simulator, megamat_orn_deltas, onestep_lr_cache_key, KC_ID
)

pytestmark = pytest.mark.filterwarnings('ignore')

# (not from conftest, so that the file can also be run as a script, to freeze)
FROZEN = Path(__file__).resolve().parent / 'test_data' / 'kc_accommodation' / 'off.npz'

COMMON = dict(make_plots=False, silent=True)
# the one-row-per-KC hemibrain model (olfsysm's branch without claws)
PERKC_KWS = dict(weight_divisor=20, **COMMON)
PERKC_FIXED = dict(fixed_thr=333.0, wAPLKC=2.6)
PERKC_TUNED = dict(target_sparsity=0.1)
# the hemibrain bouton model (claws and boutons; test_kckc_negative.py's)
BOUTON_KWS = dict(one_row_per_claw=True, prat_claws=True, prat_boutons=True,
    multibouton_claws='first', use_connectome_APL_weights=True, pn_claw_to_apl=True,
    n_spikes_for_response=2, **COMMON
)
BOUTON_FIXED = dict(fixed_thr=275.0, wAPLKC=0.13)
N_BOUTON_ODORS = 4
# E176's long pulse (s), and the end of the simulation after it
LONG_PULSE = dict(time_stim_end=2.0, time_end=2.25)
# a refractory period and spike-frequency adaptation (the per-KC spike check)
SPIKING = dict(kc_refractory_period=3e-3, kc_adapt_inc=0.3, kc_adapt_tau=0.2)

RUN_KWS = dict(
    perkc=dict(**PERKC_FIXED, **PERKC_KWS),
    perkc_off_long=dict(**{**PERKC_FIXED, 'wAPLKC': 0.0}, **LONG_PULSE, **PERKC_KWS),
    perkc_spiking=dict(**PERKC_FIXED, **SPIKING, **PERKC_KWS),
    tuned=dict(**PERKC_TUNED, **PERKC_KWS),
    bouton=dict(**BOUTON_FIXED, **BOUTON_KWS),
    bouton_spiking=dict(**BOUTON_FIXED, **SPIKING, **BOUTON_KWS),
)

# the per-KC model's threshold for (b) and (c): low enough that some KCs fire through
# the whole 2 s pulse without accommodation
SUSTAINED_THR = 150.0
# (b)'s windows (s from odor onset): the onset, and the last half second of the pulse
EARLY = (0.0, 0.5)
LATE = (1.5, 2.0)
KS = (0.0, 0.1, 0.3, 1.0)
# E176's time constants (s)
TAUS = (0.05, 0.15, 0.5)
# relative tolerance of (c)'s port against olfsysm (both should be exact on builds
# without fused multiply-adds; this allows for builds with them)
PORT_RTOL = 1e-9


def run_orn(orn, name):
    return orn.iloc[:, :N_BOUTON_ODORS] if name.startswith('bouton') else orn


def frozen_runs(orn, **kws):
    """{name: (spike counts, param_dict)} of the frozen runs (`RUN_KWS`), with `kws`
    passed to each."""
    out = dict()
    for name, run_kws in RUN_KWS.items():
        _, s, _, p = fit_mb_model(run_orn(orn, name), **run_kws, **kws)
        out[name] = (s, p)
    return out


def freeze() -> None:
    """Writes `FROZEN` from this build's runs (without the option)."""
    orn = megamat_orn_deltas()
    arrays = dict()
    for name, (s, p) in frozen_runs(orn).items():
        arrays[name] = s.to_numpy().astype(np.int32)
        arrays[f'{name}_kc_ids'] = s.index.get_level_values(KC_ID).to_numpy()
        if name == 'tuned':
            arrays['tuned_thr'] = np.asarray(p['fixed_thr'], dtype=np.float64)
            arrays['tuned_wAPLKC'] = np.asarray(p['wAPLKC'], dtype=np.float64)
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

ACCOM_PARAMS = ('kc_accom_k', 'kc_accom_tau')


@pytest.fixture(scope='module')
def orn():
    return megamat_orn_deltas()


@pytest.fixture(scope='module')
def frozen():
    with np.load(FROZEN, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def n_diff(a: np.ndarray, b: np.ndarray) -> int:
    assert a.shape == b.shape
    return int((a != b).sum())


def check_against_frozen(frozen, runs, label: str) -> None:
    meta = json.loads(str(frozen['meta']))
    assert meta['git_dirty'] == 0 and meta['cpp_dirty'] == 0
    for name, (s, p) in runs.items():
        assert np.array_equal(s.index.get_level_values(KC_ID).to_numpy(),
            frozen[f'{name}_kc_ids']
        )
        n = n_diff(s.to_numpy(), frozen[name])
        print(f'{label}, {name}: {n}/{s.size} spike counts differ from '
            f'{meta["olfsysm_commit"][:10]} ({int(s.to_numpy().sum())} spikes)'
        )
        assert n == 0
        if name == 'tuned':
            assert np.array_equal(np.asarray(p['fixed_thr'], dtype=np.float64),
                frozen['tuned_thr']
            )
            assert np.array_equal(np.asarray(p['wAPLKC'], dtype=np.float64),
                frozen['tuned_wAPLKC']
            )


def test_off_equals_frozen(orn, frozen):
    """(a) Unset, every run gives the frozen spike counts exactly (0 differing), on the
    same KCs (and the tuned run its tuned threshold and APL weight), with no
    accommodation parameter in the params; with `kc_accom_k=0.0` (at the default time
    constant and at 0.5 s) the same, with the parameters recorded."""
    assert osm.ModelParams().kc.accom_k == 0.0
    runs = frozen_runs(orn)
    check_against_frozen(frozen, runs, 'unset')
    for _, p in runs.values():
        assert not any(k in p for k in ACCOM_PARAMS)

    for kws in (dict(kc_accom_k=0.0), dict(kc_accom_k=0.0, kc_accom_tau=0.5)):
        runs = frozen_runs(orn, **kws)
        check_against_frozen(frozen, runs, str(kws))
        for _, p in runs.values():
            assert all(type(p[k]) is float and p[k] == v for k, v in kws.items())


def _window_counts(st, window: Tuple[float, float]) -> int:
    return int(st['time_s'].between(*window, inclusive='left').sum())


def test_sustained_firing_falls(orn):
    """(b) With k > 0, sustained firing to the 2 s pulse falls over time (the late
    window's spikes, against the onset window's, fall below those without
    accommodation), more for larger k, with APL off and with APL on; no KC x odor count
    rises with k; with APL off, the KCs that respond with accommodation are among those
    that respond without it, and fewer."""
    simulate, initial = make_fixed_param_kc_simulator(orn,
        initial_params=dict(fixed_thr=SUSTAINED_THR, wAPLKC_scale=PERKC_FIXED['wAPLKC']),
        **LONG_PULSE, **PERKC_KWS
    )
    apl_off = {k: 0.0 for k in initial if k != 'fixed_thr'}
    for apl, params in (('APL off', apl_off), ('APL on', dict())):
        counts = dict()
        late_shares = dict()
        lates = dict()
        for k in KS:
            _, counts[k], st = simulate(params, spike_times=True,
                kc_spiking=dict(kc_accom_k=k, kc_accom_tau=0.15)
            )
            early = _window_counts(st, EARLY)
            lates[k] = _window_counts(st, LATE)
            late_shares[k] = lates[k] / early
            print(f'{apl}, kc_accom_k={k}: largest count {counts[k].values.max():.0f}, '
                f'response rate {(counts[k] > 0).mean().mean():.3f}, spikes at '
                f'{EARLY[0]}-{EARLY[1]} s {early}, at {LATE[0]}-{LATE[1]} s {lates[k]} '
                f'({late_shares[k]:.4f} of the onset\'s)'
            )
        # (the premise: without accommodation some KCs fire through the pulse)
        assert lates[0.0] > 1000
        for k0, k1 in zip(KS[:-1], KS[1:]):
            assert late_shares[k1] < late_shares[k0]
            assert lates[k1] < lates[k0]
            assert (counts[k1].values <= counts[k0].values).all()
        assert late_shares[0.3] < late_shares[0.0] / 2
        if apl == 'APL off':
            responders = {k: counts[k].values > 0 for k in KS}
            for k in KS[1:]:
                assert not (responders[k] & ~responders[0.0]).any()
                assert responders[k].sum() < responders[0.0].sum()


def low_pass(V: np.ndarray, rest: np.ndarray, tau: float, dt: float, start: int
    ) -> np.ndarray:
    """A numpy port of olfsysm's accommodation variable: (KCs x steps) `u`, from
    (KCs x steps) potentials `V` and each KC's rest. `u` is 0 up to step `start` (the
    first step simulated), then
    `u[t] = d * u[t-1] + (1 - d) * max(V[t-1] - rest, 0)`, `d = exp(-dt / tau)`."""
    # (math.exp, as olfsysm's std::exp: both the C library's)
    d = math.exp(-dt / tau)
    g = 1.0 - d
    u = np.zeros(V.shape)
    for t in range(start + 1, V.shape[1]):
        u[:, t] = d * u[:, t - 1] + g * np.maximum(V[:, t - 1] - rest, 0.0)
    return u


def first_crossings(V: np.ndarray, thr: np.ndarray, start: int) -> np.ndarray:
    """First step after `start` at which each KC's potential exceeds its threshold
    (`thr`, KCs x steps), or the number of steps if never."""
    crossed = V[:, start + 1:] > thr[:, start + 1:]
    first = np.argmax(crossed, axis=1) + start + 1
    first[~crossed.any(axis=1)] = V.shape[1]
    return first


def first_spikes(spikes: np.ndarray) -> np.ndarray:
    """First step of each KC's spikes (KCs x steps), or the number of steps if none."""
    spiked = spikes > 0
    first = np.argmax(spiked, axis=1)
    first[~spiked.any(axis=1)] = spikes.shape[1]
    return first


def test_first_spikes_follow_the_low_pass(orn):
    """(c) With APL's output at 0, each KC's potential is its potential without
    spiking until its first spike, so its first spike under accommodation is the first
    step at which that potential exceeds `thr + k * u`, with `u` the port's low-pass of
    it: olfsysm puts every first spike there (all KCs, 3 odors, the 3 time constants and
    two k), and a time constant 1.5 times off would put some elsewhere. The port's
    response to a planted unit step reaches 1 - 1/e at one time constant."""
    sub = orn.iloc[:, :3]
    _, _, _, p = fit_mb_model(sub, return_olfsysm_vars=True, fixed_thr=SUSTAINED_THR,
        wAPLKC=0.0, **PERKC_KWS
    )
    mp, rv = p['mp'], p['rv']
    dt = mp.time_dt
    start = int(round((mp.time_start - mp.time_pre_start) / dt))
    thr = np.array(rv.kc.thr, copy=True)
    rest = np.array(rv.kc.spont_in, copy=True)[:, 0]
    assert thr.shape == (len(rest), 1)
    mp.kc.save_vm_sims = True
    mp.kc.save_spike_recordings = True

    # the potential without spiking (thresholds out of reach)
    rv.kc.thr = np.full_like(thr, 1e12)
    osm.run_KC_sims(mp, rv, False)
    assert not np.array(rv.kc.spike_counts).any()
    free: List[np.ndarray] = [np.array(x, copy=True) for x in rv.kc.vm_sims]
    rv.kc.thr = thr
    thr = thr[:, 0]
    # (the potential just before odor onset, against rest: the depolarization the
    # low-pass sees before the odor)
    onset = int(round((mp.time_stim_start - mp.time_pre_start) / dt))
    pre = max(float((V[:, start:onset] - rest[:, None]).max()) for V in free)
    print(f'largest potential above rest before odor onset: {pre:.3g} (thresholds are '
        f'{float((thr - rest).min()):.4g} or more above rest)'
    )

    def predicted(V, k, tau, rtol=0.0):
        u = low_pass(V, rest, tau, dt, start)
        return first_crossings(V, (thr[:, None] + k * u) * (1 + rtol), start)

    def outside(actual, V, k, tau) -> np.ndarray:
        """Whether each first spike is outside where the port puts it (as early as a
        threshold lower by `PORT_RTOL`, as late as a higher one)."""
        return ((actual < predicted(V, k, tau, -PORT_RTOL)) |
            (actual > predicted(V, k, tau, PORT_RTOL))
        )

    n_checked = 0
    for k in (0.3, 1.0):
        for tau in TAUS:
            mp.kc.accom_k = k
            mp.kc.accom_tau = tau
            try:
                osm.run_KC_sims(mp, rv, False)
            finally:
                mp.kc.accom_k = 0.0
            # (one copy of all the recordings; each access of the property copies them)
            recordings = rv.kc.spike_recordings
            n_off = {1.5: 0, 1 / 1.5: 0}
            for i, V in enumerate(free):
                actual = first_spikes(np.asarray(recordings[i]))
                assert not outside(actual, V, k, tau).any()
                assert (actual == predicted(V, k, tau)).mean() > 0.999
                n_checked += int((actual < V.shape[1]).sum())
                without = first_crossings(V, np.broadcast_to(thr[:, None], V.shape),
                    start
                )
                # (never earlier than without accommodation, and some later or never)
                assert (actual >= without).all()
                assert (actual > without).any()
                for factor in n_off:
                    n_off[factor] += int(outside(actual, V, k, tau * factor).sum())
            print(f'kc_accom_k={k}, kc_accom_tau={tau}: first spikes elsewhere with a '
                f'time constant 1.5x off: {n_off[1.5]}, 1/1.5x off: {n_off[1 / 1.5]}'
            )
            assert n_off[1.5] > 0 and n_off[1 / 1.5] > 0
    print(f'{n_checked} first spikes where the port puts them')
    assert n_checked > 1000

    # the port's response to a planted unit step (from rest, at step 10) is
    # 1 - exp(-n dt / tau) after n steps: 1 - 1/e at one time constant
    for tau in TAUS:
        n = int(round(tau / dt))
        V = np.zeros((1, 10 + n + 2))
        V[0, 10:] = 1.0
        u = low_pass(V, np.zeros(1), tau, dt, 0)
        assert u[0, 10] == 0.0
        assert np.isclose(u[0, 10 + n], 1 - math.exp(-n * dt / tau), rtol=1e-12)
        assert np.isclose(u[0, 10 + n], 1 - 1 / math.e, rtol=1e-12)


def test_simulator_and_tuning(orn):
    """(d) The fixed-parameter simulator's per-simulation `kc_spiking` accommodation
    matches `fit_mb_model` with it (both KC branches, and with adaptation), the initial
    call's restored after; tuning runs with it on, to the same response rate, and the
    simulator reproduces those tuned outputs."""
    sub = orn.iloc[:, :N_BOUTON_ODORS]
    accom = dict(kc_accom_k=0.3, kc_accom_tau=0.15)
    # (with adaptation too only in the per-KC model: the spike check is the same code
    # in both branches)
    for name, kws, fixed, extra in (('perkc', PERKC_KWS, PERKC_FIXED, dict()),
            ('perkc', PERKC_KWS, PERKC_FIXED, SPIKING),
            ('bouton', BOUTON_KWS, BOUTON_FIXED, dict())):
        _, s0, _, _ = fit_mb_model(sub, **extra, **fixed, **kws)
        r1, s1, _, p1 = fit_mb_model(sub, **accom, **extra, **fixed, **kws)
        assert all(type(p1[k]) is float and p1[k] == v for k, v in accom.items())
        print(f'{name}, {extra}: {int(s0.values.sum())} spikes without accommodation, '
            f'{int(s1.values.sum())} with {accom}'
        )
        # (with APL on)
        assert s1.values.sum() < s0.values.sum()

        simulate, _ = make_fixed_param_kc_simulator(sub, initial_params=dict(
            fixed_thr=fixed['fixed_thr'], wAPLKC_scale=fixed['wAPLKC']), **extra, **kws
        )
        r2, s2 = simulate(dict(), kc_spiking=accom)
        assert s2.equals(s1) and r2.equals(r1)
        # (the initial call's restored after the simulation)
        assert simulate(dict())[1].equals(s0)

    # tuning (the initial call) with it on: threshold picking does not see it, APL
    # tuning does
    simulate, initial = make_fixed_param_kc_simulator(orn, **accom, **PERKC_TUNED,
        **PERKC_KWS
    )
    responses, _ = simulate(dict())
    r0, _, _, p0 = fit_mb_model(orn, **PERKC_TUNED, **PERKC_KWS)
    print(f'tuned with {accom}: {initial}, response rate {responses.mean().mean():.4f}; '
        f'without: fixed_thr {p0["fixed_thr"]:.4g}, wAPLKC {p0["wAPLKC"]:.4g}, response '
        f'rate {r0.mean().mean():.4f}'
    )
    assert initial['fixed_thr'] == p0['fixed_thr']
    assert abs(responses.mean().mean() - r0.mean().mean()) < 0.02


def test_invalid(orn):
    """(e) Bad values are refused by pyolfsysm (ValueError naming the parameter), with
    `n_claws_active_to_spike` too, and by olfsysm's own check, which leaves the outputs
    unchanged."""
    sub = orn.iloc[:, :2]
    for bad in (dict(kc_accom_k=-0.1), dict(kc_accom_k=np.nan),
            dict(kc_accom_k=np.inf), dict(kc_accom_k=0.1, kc_accom_tau=0.0),
            dict(kc_accom_k=0.1, kc_accom_tau=-1.0),
            dict(kc_accom_k=0.1, kc_accom_tau=np.nan),
            # (requires kc_accom_k)
            dict(kc_accom_tau=0.2)
        ):
        with pytest.raises(ValueError, match='kc_accom'):
            fit_mb_model(sub, **bad, **PERKC_FIXED, **PERKC_KWS)

    with pytest.raises(ValueError, match='n_claws_active_to_spike'):
        fit_mb_model(sub, one_row_per_claw=True, prat_claws=True,
            use_connectome_APL_weights=True, n_claws_active_to_spike=2, kc_accom_k=0.1,
            **COMMON
        )

    simulate, _ = make_fixed_param_kc_simulator(sub, initial_params=dict(
        fixed_thr=PERKC_FIXED['fixed_thr'], wAPLKC_scale=PERKC_FIXED['wAPLKC']),
        **PERKC_KWS
    )
    for bad in (dict(kc_accom_k=-1.0), dict(kc_accom_k=0.1, kc_accom_tau=0.0)):
        with pytest.raises(ValueError):
            simulate(dict(), kc_spiking=bad)
    with pytest.raises(ValueError):
        simulate(dict(), kc_spiking=dict(accom_k=0.1))

    _, s, _, p = fit_mb_model(sub, return_olfsysm_vars=True, **PERKC_FIXED, **PERKC_KWS)
    mp, rv = p['mp'], p['rv']
    counts = np.array(rv.kc.spike_counts, copy=True)
    for attr, value in (('accom_k', -1.0), ('accom_k', np.nan), ('accom_tau', 0.0),
            ('accom_tau', np.nan)):
        if attr == 'accom_tau':
            # (only checked w/ accommodation on)
            mp.kc.accom_k = 0.1
        setattr(mp.kc, attr, value)
        try:
            with pytest.raises(ValueError, match=attr):
                osm.run_KC_sims(mp, rv, False)
        finally:
            mp.kc.accom_k = 0.0
            mp.kc.accom_tau = 0.15
    mp.kc.accom_k = 0.1
    mp.kc.n_claws_active_to_spike = 2
    try:
        with pytest.raises(ValueError,
                match='check_kc_spiking.*n_claws_active_to_spike <= 0'):
            osm.run_KC_sims(mp, rv, False)
    finally:
        mp.kc.accom_k = 0.0
        mp.kc.n_claws_active_to_spike = -1
    osm.run_KC_sims(mp, rv, False)
    assert np.array_equal(np.array(rv.kc.spike_counts), counts)


def test_model_id():
    """(e) Model IDs and LR cache keys only change when accommodation parameters are
    passed (including 0.0), and differ between values."""
    kws = dict(weight_divisor=20)
    none_kws = {**kws, **{k: None for k in ACCOM_PARAMS}}
    assert format_model_params(none_kws) == format_model_params(kws)
    assert onestep_lr_cache_key(none_kws) == onestep_lr_cache_key(kws)

    variants = (dict(), dict(kc_accom_k=0.0), dict(kc_accom_k=0.1),
        dict(kc_accom_k=0.3), dict(kc_accom_k=0.3, kc_accom_tau=0.05),
        dict(kc_accom_k=0.3, kc_accom_tau=0.5),
        dict(kc_accom_k=0.3, kc_adapt_inc=0.3)
    )
    ids = {format_model_params({**kws, **x}) for x in variants}
    assert len(ids) == len(variants)
    lr_keys = {onestep_lr_cache_key({**kws, **x}) for x in variants}
    assert len(lr_keys) == len(variants)


if __name__ == '__main__':
    if sys.argv[1:] == ['--freeze']:
        freeze()
    else:
        sys.exit(f'usage: {sys.argv[0]} --freeze')
