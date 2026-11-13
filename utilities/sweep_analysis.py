"""Read and plot a group-finding parameter sweep written by ``run_group_scan.py --sweep``.

A sweep directory holds ``sweep.json`` plus one subdirectory per point, each with ``summary.json``
and ``diag.npz``. Every point was scanned from the SAME forest read, so the epoch/redshift grid is
shared and the curves are directly comparable.

    import sweep_analysis as sa
    sw = sa.load_sweep('/flare/Abacus/ajohnson/group_scan/..._group_batch1')
    print(sa.sensitivity_table(sw).to_string(index=False))
    sa.plot_response(sw); sa.plot_fsat_z(sw); sa.plot_ever(sw); sa.plot_suppressed(sw)

Definitions follow run_group_scan.py: f_sat is the ORBITING fraction of alive MAPs
(central + infalling + orbiting; absorbed tracks excluded), and f_lowlim is the lower-limit share
OF THE ORBITING SET (not of alive MAPs).

CAREFUL -- summary.json mixes two denominators. ``n_central``/``n_infalling``/``n_orbiting``
exclude absorbed tracks, but ``n_ever_satellite`` is summed over EVERY track, absorbed included
(an absorbed track keeps the flag). Dividing it by the alive count gives ratios above 1 -- up to
1.16 on this sweep -- so f_ever here uses alive + absorbed, i.e. every track in existence at that
epoch. f_sat and f_ever are therefore fractions of different populations; don't subtract them.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---- palette -------------------------------------------------------------------------------- #
# Validated with the dataviz skill's validate_palette.py. Ordered parameter values take the
# one-hue ORDINAL ramp (<=5 steps: the documented blue ramp cannot place 6 steps >=0.06 apart in
# OKLCH L, which is why the mass_factor family is shown as a response curve rather than 6 series).
# Comparison redshifts take the first 3 CATEGORICAL slots, which validate on the all-pairs list.
MODE = 'light'
_P = {
    'light': dict(surface='#fcfcfb', ink='#0b0b0b', ink2='#52514e', grid='#dededa',
                  cat=('#2a78d6', '#eb6834', '#1baf7a'),
                  ordinal=('#86b6ef', '#5598e7', '#2a78d6', '#1c5cab', '#104281'),
                  seq='#2a78d6', ref='#52514e'),
    'dark':  dict(surface='#1a1a19', ink='#f0efec', ink2='#c3c2b7', grid='#3a3a38',
                  cat=('#3987e5', '#d95926', '#199e70'),
                  ordinal=('#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95'),
                  seq='#3987e5', ref='#c3c2b7'),
}
# Comparison redshifts (the nearest epoch is used; the grid is ~100 epochs from z=5 to z=0).
ZCOMP = (1.0, 0.5, 0.25)


def pal():
    return _P[MODE]


def _style(ax, xlabel, ylabel, title=None):
    """Recessive grid and axes; text in ink tokens, never a series color."""
    p = pal()
    ax.set_facecolor(p['surface'])
    ax.grid(True, color=p['grid'], lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(p['grid'])
    ax.tick_params(colors=p['ink2'], labelsize=9)
    ax.set_xlabel(xlabel, color=p['ink2'], fontsize=10)
    ax.set_ylabel(ylabel, color=p['ink2'], fontsize=10)
    if title:
        ax.set_title(title, color=p['ink'], fontsize=11, loc='left')
    return ax


# ---- loading -------------------------------------------------------------------------------- #
def load_sweep(path, fiducial='fiducial'):
    """Load every point of a sweep directory.

    Returns a dict with 'z' (the shared redshift grid), 'fiducial' (its name), 'knob' (name -> the
    one parameter that differs from the fiducial, or None for the fiducial itself) and 'points'
    (name -> dict of params, curves and diag arrays). Raises if the points disagree on the grid --
    that would mean they did not come from one forest read.
    """
    path = Path(path)
    names = [p['name'] for p in json.loads((path / 'sweep.json').read_text())]
    pts, z = {}, None
    for n in names:
        s = json.loads((path / n / 'summary.json').read_text())
        d = dict(np.load(path / n / 'diag.npz'))
        zi = np.asarray(s['redshift'], float)
        if z is None:
            z = zi
        elif not np.array_equal(z, zi):
            raise ValueError(f"point {n} has a different redshift grid; points must share one forest read")
        cen, inf, orb = (np.asarray(s[k], float) for k in ('n_central', 'n_infalling', 'n_orbiting'))
        ab = np.asarray(s['n_absorbed'], float)
        alive = np.maximum(cen + inf + orb, 1)
        exist = np.maximum(cen + inf + orb + ab, 1)   # ever_satellite's own denominator
        pts[n] = dict(params=s['params'], n_tracks=s['n_tracks'], min_mult=s.get('min_mult'),
                      scan_seconds=s['scan_seconds'], alive=alive, exist=exist,
                      fsat=orb / alive, f_ever=np.asarray(s['n_ever_satellite'], float) / exist,
                      f_lowlim=np.asarray(s['n_lower_limit'], float) / np.maximum(orb, 1),
                      n_orbiting=orb, n_absorbed=ab,
                      diag={k: v for k, v in d.items() if k != 'redshift'}, checks=s['checks'])
    fid = fiducial if fiducial in pts else names[0]
    base = pts[fid]['params']
    knob = {}
    for n, p in pts.items():
        diff = [k for k, v in p['params'].items() if base[k] != v]
        if n == fid:
            knob[n] = None
        elif len(diff) == 1:
            knob[n] = diff[0]
        else:                      # a multi-knob point is its own family, labelled by every diff
            knob[n] = '+'.join(sorted(diff)) if diff else None
    return dict(path=path, z=z, fiducial=fid, points=pts, knob=knob, order=names)


def epoch_at(z, ztarget):
    """Index of the epoch nearest ``ztarget`` on the shared grid."""
    return int(np.argmin(np.abs(np.asarray(z) - ztarget)))


def families(sw):
    """knob name -> [point names] (the fiducial is a member of every family, as its baseline)."""
    out = {}
    for n in sw['order']:
        k = sw['knob'][n]
        if k is not None:
            out.setdefault(k, []).append(n)
    return out


def numeric_families(sw):
    """The families whose knob takes a number, so a response curve means something.

    A categorical knob (ever_rule: 'or' / 'primary') has no x-axis to plot against -- read it from
    sensitivity_table / plot_ever instead.
    """
    out = {}
    for kn, names in families(sw).items():
        vals = [sw['points'][n]['params'][kn] for n in names] + [sw['points'][sw['fiducial']]['params'][kn]]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            out[kn] = names
    return out


def knob_values(sw, names, knob):
    """The varied parameter's value for each of ``names`` (the fiducial included)."""
    return np.array([sw['points'][n]['params'][knob] for n in names], float)


# ---- the table ------------------------------------------------------------------------------ #
def sensitivity_table(sw, ztarget=0.25):
    """Per-point f_sat / f_ever / f_lowlim at ``ztarget`` with the shift from the fiducial.

    Sorted by knob family, then by the varied parameter's value, so the response reads down
    each block. ``d_fsat`` is the number the sweep exists to measure.
    """
    k = epoch_at(sw['z'], ztarget)
    fid = sw['points'][sw['fiducial']]
    rows = []
    for n in sw['order']:
        p, kn = sw['points'][n], sw['knob'][n]
        rows.append(dict(point=n, knob=kn or '(fiducial)',
                         value=p['params'][kn] if kn and kn in p['params'] else np.nan,
                         f_sat=p['fsat'][k], d_fsat=p['fsat'][k] - fid['fsat'][k],
                         f_ever=p['f_ever'][k], d_f_ever=p['f_ever'][k] - fid['f_ever'][k],
                         f_lowlim=p['f_lowlim'][k], scan_s=round(p['scan_seconds'])))
    df = pd.DataFrame(rows)
    return df.sort_values(['knob', 'value'], na_position='first').round(4).reset_index(drop=True)


def sensitivity_ranking(sw, ztarget=0.25):
    """Per knob: the full span of f_sat across its swept values -- which knob matters most."""
    k = epoch_at(sw['z'], ztarget)
    rows = []
    for kn, names in families(sw).items():
        allnames = sorted(set(names) | {sw['fiducial']})
        f = np.array([sw['points'][n]['fsat'][k] for n in allnames])
        e = np.array([sw['points'][n]['f_ever'][k] for n in allnames])
        rows.append(dict(knob=kn, n_points=len(allnames), f_sat_span=f.max() - f.min(),
                         f_sat_min=f.min(), f_sat_max=f.max(), f_ever_span=e.max() - e.min()))
    return pd.DataFrame(rows).sort_values('f_sat_span', ascending=False).round(4).reset_index(drop=True)


# ---- figures -------------------------------------------------------------------------------- #
def plot_response(sw, zcomp=ZCOMP, logx=('mass_factor',), save=None):
    """f_sat vs the varied parameter, one panel per knob, one line per comparison redshift.

    The response curve -- not 6 f_sat(z) series -- is the form here: the curves for different
    parameter values are near-parallel, so the decision input is the amplitude shift, and the
    panel's x-axis is the knob itself.
    """
    p, fams = pal(), numeric_families(sw)
    # ONE shared y-axis: the figure's job is comparing sensitivity ACROSS knobs, and per-panel
    # autoscaling makes a 0.003 span look like a 0.037 one.
    fig, axes = plt.subplots(1, len(fams), figsize=(4.3 * len(fams), 3.6),
                             facecolor=p['surface'], squeeze=False, sharey=True)
    for ax, (kn, names) in zip(axes[0], fams.items()):
        allnames = sorted(set(names) | {sw['fiducial']},
                          key=lambda n: sw['points'][n]['params'][kn])
        x = knob_values(sw, allnames, kn)
        for i, zt in enumerate(zcomp):
            k = epoch_at(sw['z'], zt)
            y = [sw['points'][n]['fsat'][k] for n in allnames]
            ax.plot(x, y, '-o', lw=2, ms=8, color=p['cat'][i % 3], zorder=3,
                    markeredgecolor=p['surface'], markeredgewidth=2, label=f'z = {sw["z"][k]:.2f}')
            ax.annotate(f'z={sw["z"][k]:.2f}', (x[-1], y[-1]), xytext=(6, 0),
                        textcoords='offset points', color=p['ink2'], fontsize=9, va='center')
        fx = sw['points'][sw['fiducial']]['params'][kn]
        ax.axvline(fx, color=p['ref'], lw=1, ls=(0, (4, 3)), zorder=1)
        ax.annotate('fiducial', (fx, ax.get_ylim()[1]), xytext=(4, -10), textcoords='offset points',
                    color=p['ink2'], fontsize=8.5, rotation=90, va='top')
        if kn in logx:
            ax.set_xscale('log'); ax.set_xticks(x); ax.set_xticklabels([f'{v:g}' for v in x])
        _style(ax, kn, 'f_sat  (orbiting / alive)' if ax is axes[0][0] else '', kn)
        ax.margins(x=0.18)
    fig.suptitle('Satellite fraction response to each swept parameter', color=p['ink'],
                 fontsize=12.5, x=0.005, ha='left')
    fig.tight_layout()
    return _finish(fig, save)


def plot_fsat_z(sw, knobs=None, save=None):
    """f_sat(z) for the fiducial and the extremes of each knob -- does the knob shift the
    amplitude or change the shape? At most 3 series per panel (fiducial + 2 extremes)."""
    p = pal()
    fams = numeric_families(sw)
    knobs = knobs or [k for k in fams if len(set(fams[k]) | {sw['fiducial']}) > 2]
    fig, axes = plt.subplots(1, len(knobs), figsize=(4.3 * len(knobs), 3.6),
                             facecolor=p['surface'], squeeze=False, sharey=True)
    for ax, kn in zip(axes[0], knobs):
        allnames = sorted(set(fams[kn]) | {sw['fiducial']},
                          key=lambda n: sw['points'][n]['params'][kn])
        show = [allnames[0], sw['fiducial'], allnames[-1]]
        for i, n in enumerate(dict.fromkeys(show)):
            ax.plot(sw['z'], sw['points'][n]['fsat'], lw=2, color=p['cat'][i % 3], zorder=3,
                    label=f'{kn} = {sw["points"][n]["params"][kn]:g}'
                          + (' (fid)' if n == sw['fiducial'] else ''))
        ax.invert_xaxis()
        _style(ax, 'redshift', 'f_sat  (orbiting / alive)' if ax is axes[0][0] else '', kn)
        leg = ax.legend(frameon=False, fontsize=8.5, loc='upper left')
        for t in leg.get_texts():
            t.set_color(p['ink2'])
    fig.suptitle('f_sat(z): the knobs shift amplitude, not shape', color=p['ink'],
                 fontsize=12.5, x=0.005, ha='left')
    fig.tight_layout()
    return _finish(fig, save)


def plot_ever(sw, knobs=('f_min', 'ever_rule'), save=None):
    """f_ever(z), one panel per knob that actually moves it.

    Each knob gets its own panel: mixing an ordered family (f_min, one-hue ordinal ramp) and a
    nominal one (ever_rule, categorical) on a single axis makes neither readable, and the curves
    sit close enough that an overplotted series disappears entirely.
    """
    p, fams = pal(), families(sw)
    knobs = [k for k in knobs if k in fams]
    fig, axes = plt.subplots(1, len(knobs), figsize=(4.8 * len(knobs), 3.9),
                             facecolor=p['surface'], squeeze=False, sharey=True)
    for ax, kn in zip(axes[0], knobs):
        names = sorted(set(fams[kn]) | {sw['fiducial']}, key=lambda n: str(sw['points'][n]['params'][kn]))
        numeric = all(isinstance(sw['points'][n]['params'][kn], (int, float)) for n in names)
        if numeric:
            names = sorted(names, key=lambda n: sw['points'][n]['params'][kn])
        ramp = p['ordinal']
        for i, n in enumerate(names):
            v = sw['points'][n]['params'][kn]
            # Ordered family -> ordinal ramp indexed by RANK (never reuse a step); nominal -> slots.
            col = ramp[round(i * (len(ramp) - 1) / max(len(names) - 1, 1))] if numeric else p['cat'][i % 3]
            lab = f'{kn} = {v:g}' if numeric else f'{kn} = {v}'
            ax.plot(sw['z'], sw['points'][n]['f_ever'], lw=2.6 if n == sw['fiducial'] else 2,
                    color=col, zorder=4 if n == sw['fiducial'] else 3,
                    label=lab + (' (fid)' if n == sw['fiducial'] else ''))
        ax.invert_xaxis()
        _style(ax, 'redshift',
               'f_ever  (ever_satellite / tracks in existence)' if ax is axes[0][0] else '', kn)
        leg = ax.legend(frameon=False, fontsize=9, loc='upper left')
        for t in leg.get_texts():
            t.set_color(p['ink2'])
    fig.suptitle('ever_satellite reaches ~0.7-0.8 of all tracks by z=0 under the OR rule',
                 color=p['ink'], fontsize=12.5, x=0.005, ha='left')
    fig.tight_layout()
    return _finish(fig, save)


def plot_suppressed(sw, save=None):
    """Total suppressed pericentre flips vs n_settle -- the size of the known n_settle bias.
    Magnitude, so one hue; the fiducial bar is labelled rather than recoloured by rank."""
    p = pal()
    fams = families(sw)
    names = sorted(set(fams.get('n_settle', [])) | {sw['fiducial']},
                   key=lambda n: sw['points'][n]['params']['n_settle'])
    if not names:
        return None
    x = [sw['points'][n]['params']['n_settle'] for n in names]
    y = [sw['points'][n]['diag']['n_suppressed_flips'].sum() for n in names]
    fig, ax = plt.subplots(figsize=(6.0, 3.8), facecolor=p['surface'])
    bars = ax.bar([str(v) for v in x], y, color=p['seq'], width=0.62, zorder=3)
    for n, b, v in zip(names, bars, y):
        ax.annotate(f'{v:,}', (b.get_x() + b.get_width() / 2, v), xytext=(0, 4),
                    textcoords='offset points', ha='center', color=p['ink2'], fontsize=9)
        if n == sw['fiducial']:
            ax.annotate('fiducial', (b.get_x() + b.get_width() / 2, 0), xytext=(0, 10),
                        textcoords='offset points', ha='center', color=p['surface'], fontsize=8.5)
    _style(ax, 'n_settle  (epochs of suppression)', 'suppressed pericentre flips (all epochs)',
           'The n_settle bias, in flips never tested')
    ax.margins(y=0.16)
    fig.tight_layout()
    return _finish(fig, save)


def _finish(fig, save):
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150, facecolor=pal()['surface'], bbox_inches='tight')
        print('wrote', save)
    return fig
