#!/usr/bin/env python3
"""Trace a fixed FV3 column through two adjacent get_rrfs_da_cycle.sh restores.

    python3 trace_rrfs_column.py 2024050611 --plot

Requires numpy and netCDF4. Only --plot requires matplotlib. Reads six columns
from two experiments. The first forecast INPUT can include other updates after
DA. Its subsequent forecast is the next cycle's bk_ restart. Confirm the run
actually used that forecast without fallback. This is a fixed grid location,
not a drifting sounding or a trajectory following the air.
"""
import argparse
import csv
from datetime import datetime, timedelta
import os
from pathlib import Path

import numpy as np
from netCDF4 import Dataset


GRID = '/lfs/h1/ops/prod/packages/rrfs.v1.0.29/fix/gsi/RRFS_NA_3km/fv3_grid_spec'
SYSTEMS = ('GSI', 'JEDI')
STAGES = ('background', 'forecast_INPUT', 'next_background')
FIELDS = ('pressure_hPa', 'T_K', 'q_gkg', 'RH_water_pct', 'liq_wat_gkg', 'rainwat_gkg')


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cycle', help='First cycle YYYYMMDDHH UTC')
    p.add_argument('--root', type=Path, default=Path('/lfs/h2/emc/ptmp') / os.environ.get('USER', '') / 'rrfs_da',
                   help='Parent of both YYYYMMDDHH restore directories')
    p.add_argument('--grid', type=Path, default=GRID, help='Shared FV3 grid specification')
    p.add_argument('--gsi', default='det_na3km_3dvar_gsi_baseline002')
    p.add_argument('--jedi', default='det_na3km_3dvar_jedi_baseline002')
    p.add_argument('--lat', type=float, default=17.5384, help='Degrees north (default Belize 78583 at 850 hPa)')
    p.add_argument('--lon', type=float, default=-88.3239, help='Degrees east')
    p.add_argument('--ptop-pa', type=float, default=212.636993, help='Model top in Pa for midpoint pressures')
    p.add_argument('-o', '--out', type=Path, help='Output directory (default current directory)')
    p.add_argument('--plot', action='store_true', help='Also save a PNG of the lower troposphere')
    a = p.parse_args()
    try:
        a.start = datetime.strptime(a.cycle, '%Y%m%d%H')
    except ValueError:
        p.error('Expected a valid YYYYMMDDHH cycle')
    if len(a.cycle) != 10 or not a.cycle.isdigit():
        p.error('Expected YYYYMMDDHH')
    if not (-90 <= a.lat <= 90 and -180 <= a.lon <= 360 and 0 < a.ptop_pa < 100000):
        p.error('Check latitude, longitude and top pressure')
    if a.gsi == a.jedi or any(Path(n).name != n or n in ('', '..') for n in (a.gsi, a.jedi)):
        p.error('Use two different experiment directory names')
    return a


def check_time(path, expected):
    current = None
    for line in path.read_text().splitlines():
        row = line.split()
        if len(row) >= 6 and all(x.isdigit() for x in row[:6]):
            current = datetime(*map(int, row[:6]))
    if current != expected:
        raise ValueError(f'{path} has time {current}, expected {expected} UTC')


def inputs(a):
    times = (a.start, a.start, a.start + timedelta(hours=1))
    files = {}
    for system, exp in zip(SYSTEMS, (a.gsi, a.jedi)):
        for stage, time, prefix in zip(STAGES, times, ('bk_', '', 'bk_')):
            folder = a.root / time.strftime('%Y%m%d%H') / exp / 'INPUT'
            check_time(folder / (prefix + 'coupler.res'), time)
            core = folder / (prefix + 'fv_core.res.tile1.nc')
            tracer = folder / (prefix + 'fv_tracer.res.tile1.nc')
            if not core.is_file():
                raise ValueError(f'Missing {core}')
            if not tracer.is_file():
                raise ValueError(f'Missing {tracer}. Both restores need tracers. Omit CORE_ONLY.')
            files[system, stage] = (core, tracer)
    for stage in STAGES:
        if files['GSI', stage][1].samefile(files['JEDI', stage][1]):
            raise ValueError(f'Both experiments point to the same {stage} tracer file')
    return times, files


def nearest(a):
    """Find the closest grid center by spherical distance in bounded memory."""
    def degrees(var, rows):
        values = np.ma.asarray(var[rows, :], dtype=float).filled(np.nan)
        return np.degrees(values) if 'rad' in getattr(var, 'units', '').lower() else values

    best = None
    with Dataset(str(a.grid)) as grid:
        lat, lon = grid['grid_latt'], grid['grid_lont']
        shape = lat.shape
        if len(shape) != 2 or lon.shape != shape:
            raise ValueError('Expected two matching 2-D FV3 grid arrays')
        for offset in range(0, shape[0], 256):
            rows = slice(offset, offset + 256)
            y, x = degrees(lat, rows), degrees(lon, rows)
            h = (np.sin(np.radians(y - a.lat) / 2)**2 +
                 np.cos(np.radians(a.lat)) * np.cos(np.radians(y)) *
                 np.sin(np.radians(x - a.lon) / 2)**2)
            h[~np.isfinite(h) | (np.abs(y) > 90)] = np.inf
            r, c = np.unravel_index(h.argmin(), h.shape)
            if best is None or h[r, c] < best[0]:
                best = (h[r, c], offset + r, c, y[r, c], (x[r, c] + 180) % 360 - 180)
    if best is None or not np.isfinite(best[0]):
        raise ValueError('No valid grid coordinates')
    h, j, i, lat, lon = best
    km = 12742 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    if km > 10:
        raise ValueError(f'Nearest point is {km:.1f} km away. Check the NA3km grid and coordinates.')
    return shape, j, i, lat, lon, km


def rh(p, t, q):
    """Approximate RH over liquid water from hPa, K and specific humidity in g/kg."""
    q = q / 1000.
    e = p * q / (0.622 + 0.378 * q)
    es = 6.112 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    return 100 * e / es


def read_column(paths, shape, j, i, ptop):
    def column(ds, key):
        v = ds[key]
        if v.shape[-2:] != shape or not (v.ndim == 3 or (v.ndim == 4 and v.shape[0] == 1)):
            raise ValueError(f'{ds.filepath()} {key} has unexpected dimensions {v.shape}, grid {shape}')
        values = np.ma.asarray(v[..., j, i], dtype=float).filled(np.nan).reshape(-1)
        if not np.isfinite(values).all() or np.any(np.abs(values) > 1.e10):
            raise ValueError(f'Missing or invalid {key} in {ds.filepath()} at ({j}, {i})')
        return values

    with Dataset(str(paths[0])) as core, Dataset(str(paths[1])) as tracer:
        dp, t = column(core, 'delp'), column(core, 'T')
        q, cloud, rain = [1000 * column(tracer, name) for name in ('sphum', 'liq_wat', 'rainwat')]
    if any(v.size != dp.size for v in (t, q, cloud, rain)) or dp.size < 46:
        raise ValueError(f'Inconsistent or insufficient levels in {paths}')
    if np.any(dp <= 0) or np.any(t <= 0):
        raise ValueError(f'Invalid layer thickness or temperature in {paths[0]}')
    p = (ptop + np.cumsum(dp) - 0.5 * dp) / 100.
    return np.column_stack((p, t, q, rh(p, t, q), cloud, rain))


def at850(profile):
    p = profile[:, 0]
    if not p[0] <= 850 <= p[-1]:
        return None
    t, q, cloud, rain = [np.interp(np.log(850.), np.log(p), profile[:, k]) for k in (1, 2, 4, 5)]
    return np.array([850., t, q, rh(850., t, q), cloud, rain])


def report(profiles, times):
    print('Pressure in hPa, temperature in K, RH over water in %, q/cloud/rain in g/kg.')
    print('L46 counts from the top. 850 hPa uses log-pressure interpolation of midpoint values.')
    print('Forecast INPUT may include updates after DA. Positive gaps mean JEDI is moister.')
    for label, select in [('L46', lambda x: x[45]), ('850 hPa', at850)]:
        print(f'\n{label}')
        print('Valid UTC     State             Run        p       T       q     RH   cloud    rain')
        gaps = []
        for stage, time in zip(STAGES, times):
            pair = [select(profiles[s, stage]) for s in SYSTEMS]
            for system, values in zip(SYSTEMS, pair):
                desc = f'{time:%Y%m%d %HZ}  {stage:<16}  {system:<4}'
                if values is None:
                    print(desc, '  outside column')
                else:
                    p, t, q, r, c, w = values
                    print(f'{desc} {p:7.2f} {t:7.2f} {q:7.3f} {r:6.1f} {c:7.4f} {w:7.4f}')
            if all(row is not None for row in pair):
                gaps.append(pair[1][2] - pair[0][2])
        if len(gaps) == 3:
            print('JEDI - GSI q (g/kg)    ' + '  ->  '.join(f'{x:+.3f}' for x in gaps))
            print(f'Change in signed gap    background to INPUT {gaps[1]-gaps[0]:+.3f}'
                  f'    INPUT to next background {gaps[2]-gaps[1]:+.3f}')


def save_csv(path, a, profiles, times, point):
    j, i, lat, lon, km = point
    with path.open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['system', 'experiment', 'stage', 'valid_utc', 'j', 'i', 'lat', 'lon',
                      'distance_km', 'level_from_top', *FIELDS])
        for stage, time in zip(STAGES, times):
            for s, exp in zip(SYSTEMS, (a.gsi, a.jedi)):
                for k, row in enumerate(profiles[s, stage], 1):
                    out.writerow([s, exp, stage, time.strftime('%Y-%m-%dT%H:%M:%SZ'),
                                  j, i, lat, lon, km, k, *row])
    print('Saved', path)


def plot(path, profiles, times, point):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    j, i, lat, lon, km = point
    fig, axes = plt.subplots(3, 3, figsize=(13, 9), sharey=True, sharex='row')
    fig.subplots_adjust(top=.84, bottom=.10, left=.09, right=.97, hspace=.40, wspace=.09)
    fig.suptitle(f'FV3 moisture profiles     |     {times[0]:%d %b %Y}     |     '
                 f'{lat:.3f}°, {lon:.3f}°', fontsize=17, y=.975)
    labels = ('Specific humidity (g/kg)', 'RH over water (%)', 'Cloud liquid water (g/kg)')
    for col, (stage, time) in enumerate(zip(STAGES, times)):
        title = ('Background', 'Forecast INPUT', 'One-hour forecast')[col]
        axes[0, col].set_title(f'{time:%H} UTC   {title}', fontsize=13, pad=10)
        for row, field in enumerate((2, 3, 4)):
            ax = axes[row, col]
            for s, color, style in [('GSI', '#125589', '-'), ('JEDI', '#be4e13', '--')]:
                x = profiles[s, stage]
                mask = x[:, 0] >= 675
                ax.plot(x[mask, field], x[mask, 0], style, color=color, lw=2, label=s)
            ax.axhline(850, color='#5e6d7e', lw=1, ls=':')
            ax.grid(alpha=.18)
            ax.tick_params(labelbottom=True)
            if col == 0:
                ax.set_ylabel('Pressure (hPa)')
            if col == 1:
                ax.set_xlabel(labels[row])
    axes[0, 0].set_ylim(max(1020, max(x[-1, 0] for x in profiles.values()) + 5), 700)
    axes[1, 0].set_xlim(0, max(105, axes[1, 0].get_xlim()[1]))
    axes[2, 0].set_xlim(0, max(0.001, axes[2, 0].get_xlim()[1]))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center',
               bbox_to_anchor=(.5, .947), ncol=2, frameon=False)
    fig.text(.5, .02, f'Grid cell (j, i) = ({j}, {i})   •   {km:.2f} km from target   •   '
             'Dotted line at 850 hPa   •   INPUT includes any post-analysis updates', ha='center')
    fig.savefig(str(path), dpi=175)
    plt.close(fig)
    print('Saved', path)


def main():
    a = arguments()
    times, files = inputs(a)
    shape, *point = nearest(a)
    j, i, lat, lon, km = point
    print(f'Grid (j, i) = ({j}, {i}) at {lat:.6f}, {lon:.6f}  ({km:.2f} km from target)')
    profiles = {key: read_column(paths, shape, j, i, a.ptop_pa) for key, paths in files.items()}
    if len({x.shape for x in profiles.values()}) != 1:
        raise ValueError('Different level counts across states')
    report(profiles, times)
    folder = a.out or Path.cwd()
    folder.mkdir(parents=True, exist_ok=True)
    base = folder / f'column_{a.cycle}_j{j}_i{i}'
    save_csv(base.with_suffix('.csv'), a, profiles, times, point)
    if a.plot:
        plot(base.with_suffix('.png'), profiles, times, point)


if __name__ == '__main__':
    try:
        main()
    except (OSError, KeyError, ValueError, RuntimeError, ImportError) as error:
        raise SystemExit(f'Column trace failed: {error}')
