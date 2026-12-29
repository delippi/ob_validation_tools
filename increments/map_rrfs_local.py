#!/usr/bin/env python3
"""Compare two adjacent get_rrfs_da_cycle.sh restores over a small FV3 region.

    python3 map_rrfs_local.py 2024050611
    python3 map_rrfs_local.py 2024050611 --levels 46 --width-km 150 -o zoom

Requires numpy, netCDF4 and matplotlib. Uses cached coastlines if available.
The first background is the previous F001 restart. Forecast INPUT can include
updates after DA. The following bk_ is the next valid hour's background.
Check that the cycles used those restarts without fallback. All panels show
states at the same model level, not constant pressure or analysis increments.
"""
import argparse
import csv
from datetime import datetime, timedelta
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from netCDF4 import Dataset
import numpy as np


GRID = '/lfs/h1/ops/prod/packages/rrfs.v1.0.29/fix/gsi/RRFS_NA_3km/fv3_grid_spec'
STAGES = ('Background', 'Forecast INPUT', 'Next background')
SYSTEMS = ('GSI', 'JEDI')
FIELDS = {
    'sphum': ('Specific humidity', 'g/kg', 'viridis'),
    'T': ('Temperature', 'K', 'inferno'),
    'liq_wat': ('Cloud liquid water', 'g/kg', 'Blues'),
    'rainwat': ('Rainwater', 'g/kg', 'PuBuGn'),
    'wind': ('Horizontal wind speed', 'm/s', 'YlGnBu'),
}
KM = np.pi * 6371. / 180


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cycle', help='First cycle YYYYMMDDHH UTC')
    p.add_argument('--root', type=Path, default=Path('/lfs/h2/emc/ptmp') / os.environ.get('USER', '') / 'rrfs_da',
                   help='Directory containing both restored YYYYMMDDHH directories')
    p.add_argument('--grid', type=Path, default=GRID, help='Shared fv3_grid_spec')
    p.add_argument('--gsi', default='det_na3km_3dvar_gsi_baseline002')
    p.add_argument('--jedi', default='det_na3km_3dvar_jedi_baseline002')
    p.add_argument('--lat', type=float, default=17.5384, help='Degrees north (default 78583 near 850 hPa)')
    p.add_argument('--lon', type=float, default=-88.3239, help='Degrees east')
    p.add_argument('--levels', nargs='+', type=int, default=[45, 46], help='FV3 levels, 1 at model top')
    p.add_argument('--width-km', type=float, default=300., help='Full side length of the square map')
    p.add_argument('-o', '--out', type=Path, help='Output directory (default local_CYCLE_jROW_iCOL)')
    a = p.parse_args()
    try:
        a.start = datetime.strptime(a.cycle, '%Y%m%d%H')
    except ValueError:
        p.error('Invalid UTC cycle')
    if len(a.cycle) != 10 or not a.cycle.isdigit():
        p.error('Use YYYYMMDDHH')
    if not (-90 < a.lat < 90 and -180 <= a.lon <= 360 and 0 < a.width_km <= 2000):
        p.error('Check coordinates and local map width (0 to 2000 km)')
    if a.gsi == a.jedi or any(Path(n).name != n or n in ('', '..') for n in (a.gsi, a.jedi)):
        p.error('Use two distinct experiment directory names')
    if min(a.levels) < 1:
        p.error('Levels start at 1')
    a.levels = list(dict.fromkeys(a.levels))
    a.times = (a.start, a.start, a.start + timedelta(hours=1))
    return a


def inputs(a):
    files = []
    seen = set()
    for name in (a.gsi, a.jedi):
        for time, prefix in zip(a.times, ('bk_', '', 'bk_')):
            folder = a.root / time.strftime('%Y%m%d%H') / name / 'INPUT'
            clock = folder / (prefix + 'coupler.res')
            current = None
            for line in clock.read_text().splitlines():
                row = line.split()
                if len(row) >= 6 and all(x.isdigit() for x in row[:6]):
                    current = datetime(*map(int, row[:6]))
            if current != time:
                raise ValueError(f'{clock} has time {current}, expected {time} UTC')
            pair = []
            for kind in ('core', 'tracer'):
                path = folder / f'{prefix}fv_{kind}.res.tile1.nc'
                if not path.is_file():
                    raise ValueError(f'Missing {path}. Both restores need core and tracer files.')
                stat = path.stat()
                identity = (stat.st_dev, stat.st_ino)
                if identity in seen:
                    raise ValueError(f'Repeated input file {path}')
                seen.add(identity)
                pair.append(path)
            files.append(pair)
    return files


def xy(a, lat, lon):
    # Local equirectangular axes in km, north up. Wrap at the dateline.
    return (KM * np.cos(np.radians(a.lat)) * ((lon - a.lon + 180) % 360 - 180),
            KM * (lat - a.lat))


def region(a):
    """Scan grid coordinates in strips. Read only the selected model window."""
    def degrees(v, sl):
        z = np.ma.asarray(v[sl], dtype=float).filled(np.nan)
        return np.degrees(z) if 'rad' in getattr(v, 'units', '').lower() else z

    with Dataset(str(a.grid)) as d:
        lat, lon = d['grid_latt'], d['grid_lont']
        if len(lat.shape) != 2 or lat.shape != lon.shape:
            raise ValueError('Expected matching 2-D grid_latt and grid_lont')
        ny, nx = lat.shape
        top, left, bottom, right = ny, nx, 0, 0
        for start in range(0, ny, 256):
            sl = slice(start, start + 256)
            x, y = xy(a, degrees(lat, sl), degrees(lon, sl))
            jj, ii = np.where(np.maximum(abs(x), abs(y)) <= a.width_km / 2)
            if jj.size:
                top, left = min(top, start + jj.min()), min(left, ii.min())
                bottom, right = max(bottom, start + jj.max()), max(right, ii.max())
        if bottom <= top or right <= left:
            raise ValueError('No usable grid window. Check location and width.')
        if top == 0 or left == 0 or bottom == ny-1 or right == nx-1:
            print('WARNING: window reaches the model edge. Uncovered areas are gray.')
        rows = slice(max(0, top-1), min(ny, bottom+2))
        cols = slice(max(0, left-1), min(nx, right+2))
        x, y = xy(a, degrees(lat, (rows, cols)), degrees(lon, (rows, cols)))
    if not np.isfinite(x + y).all():
        raise ValueError('Missing coordinates in map window')
    mask = np.maximum(abs(x), abs(y)) <= a.width_km / 2
    distance = np.hypot(x, y)
    center = np.unravel_index(np.where(mask, distance, np.inf).argmin(), x.shape)
    if distance[center] > 10:
        raise ValueError('Target too far from nearest grid cell. Check coordinates and grid.')
    return (ny, nx), rows, cols, x, y, mask, center


def coastlines(a):
    """Use local Natural Earth files only. Never request a download on WCOSS2."""
    try:
        import cartopy
        import shapefile
    except ImportError:
        return []
    for scale in ('10m', '50m', '110m'):
        for key in ('pre_existing_data_dir', 'data_dir'):
            root = cartopy.config.get(key)
            if not root:
                continue
            path = Path(root) / 'shapefiles/natural_earth/physical' / f'ne_{scale}_coastline.shp'
            if not path.is_file():
                continue
            lines = []
            with shapefile.Reader(str(path)) as src:
                for shape in src.iterShapes():
                    lon, lat = np.asarray(shape.points).T[:2]
                    x, y = xy(a, lat, lon)
                    for lo, hi in zip(shape.parts, list(shape.parts[1:]) + [len(x)]):
                        if np.any(np.maximum(abs(x[lo:hi]), abs(y[lo:hi])) < a.width_km):
                            lines.append(np.column_stack([x[lo:hi], y[lo:hi]]))
            return lines
    return []


def wind_basis(x, y):
    # Estimate local grid-axis directions from adjacent cell centers. The FV3
    # D-grid components are projections onto the two local directions.
    xi, yi = np.gradient(x, axis=1), np.gradient(y, axis=1)
    xj, yj = np.gradient(x, axis=0), np.gradient(y, axis=0)
    di, dj = np.hypot(xi, yi), np.hypot(xj, yj)
    if np.any(di * dj == 0):
        raise ValueError('Repeated grid points')
    xi, yi, xj, yj = xi/di, yi/di, xj/dj, yj/dj
    det = xi*yj - yi*xj
    if np.min(abs(det)) < 0.1:
        raise ValueError('Degenerate local grid directions')
    return yj/det, -yi/det, -xj/det, xi/det


def read_fields(a, files, shape, rows, cols, x, y):
    ny, nx = shape
    b11, b12, b21, b22 = wind_basis(x, y)
    nz = None

    def slab(ds, key, k):
        v = ds[key]
        dy, dx = int(key == 'u'), int(key == 'v')
        expected = (nz, ny+dy, nx+dx)
        if v.shape not in (expected, (1,) + expected):
            raise ValueError(f'{ds.filepath()} {key} shape {v.shape}, expected {expected} with optional time')
        sl = (k, slice(rows.start, rows.stop+dy), slice(cols.start, cols.stop+dx))
        z = np.ma.asarray(v[sl if v.ndim == 3 else (0,) + sl], dtype=float).filled(np.nan)
        z[abs(z) > 1.e10] = np.nan
        if dy:
            return (z[:-1, :] + z[1:, :]) / 2
        if dx:
            return (z[:, :-1] + z[:, 1:]) / 2
        return z

    data = {level: [] for level in a.levels}
    for corepath, tracerpath in files:
        print('Reading', corepath, flush=True)
        with Dataset(str(corepath)) as core, Dataset(str(tracerpath)) as tracer:
            if 'ua_anl' in core.variables or 'va_anl' in core.variables:
                raise ValueError(f'Unfinished wind conversion in {corepath}')
            if nz is None:
                nz = core['T'].shape[-3]
                if max(a.levels) > nz:
                    raise ValueError(f'FV3 levels must be in 1..{nz}')
            for level in a.levels:
                k = level - 1
                fields = {name: 1000 * slab(tracer, name, k) for name in ('sphum', 'liq_wat', 'rainwat')}
                fields['T'] = slab(core, 'T', k)
                u, v = slab(core, 'u', k), slab(core, 'v', k)
                fields['east'] = b11*u + b12*v
                fields['north'] = b21*u + b22*v
                fields['wind'] = np.hypot(fields['east'], fields['north'])
                data[level].append(fields)
    return data


def panels(states, key):
    g, j = np.split(np.stack([s[key] for s in states]), 2)
    return np.stack((g, j, j-g))


def stats(a, level, key, values, mask, center):
    # Use the same set of valid cells for every stage of this field.
    valid = mask & np.isfinite(values).all(axis=(0, 1))
    if not valid[center]:
        raise ValueError(f'Missing {key} at target L{level}')
    for r, label in enumerate(('GSI', 'JEDI', 'JEDI-GSI')):
        for c, stage in enumerate(STAGES):
            z = values[r, c]
            sample = z[valid]
            yield dict(level=level, field=key, units=FIELDS[key][1], system=label,
                       stage=stage, valid_utc=a.times[c].strftime('%Y-%m-%dT%H:%M:%SZ'),
                       target_lat=a.lat, target_lon=a.lon, width_km=a.width_km,
                       target=z[center], cells=sample.size, mean=sample.mean(),
                       rms=np.sqrt(np.mean(sample**2)), minimum=sample.min(), maximum=sample.max(),
                       p95_absolute=np.percentile(abs(sample), 95))


def draw(a, level, key, states, values, x, y, mask, center, coast):
    from matplotlib.collections import LineCollection
    from matplotlib import patheffects
    title, units, cmap = FIELDS[key]
    raw = values[:2, :, mask]
    lo, hi = np.nanpercentile(raw, [0.5, 99.5])
    if key in ('liq_wat', 'rainwat', 'wind'):
        lo = 0.
    else:
        lo = min(lo, values[:2, :, center[0], center[1]].min())
    # Retain sparse clouds, isolated rain and extremes at the sounding.
    hi = max(hi, np.nanmax(raw) * 0.15, values[:2, :, center[0], center[1]].max())
    if hi - lo < 1.e-6:
        if key in ('T', 'sphum'):
            lo, hi = lo - .5, hi + .5
        else:
            hi = lo + (0.001 if units == 'g/kg' else 1.)
    diff = abs(values[2, :, mask])
    limit = max(np.nanpercentile(diff, 99.5), np.nanmax(diff) * 0.15,
                abs(values[2, :, center[0], center[1]]).max(), 0.0001)
    fig = plt.figure(figsize=(12, 11))
    ink = '#18314b'
    fig.text(.08, .956, f'{title}   /   FV3 level {level}', fontsize=21, weight='bold', color=ink)
    fig.text(.08, .926, f'{a.start:%d %b %Y} UTC     •     Target {a.lat:.4f}°, {a.lon:.4f}°'
             f'     •     {a.width_km:g} × {a.width_km:g} km     •     North up', fontsize=12, color=ink)
    half = a.width_km / 2
    if key == 'wind':
        east, north = panels(states, 'east'), panels(states, 'north')
        step = max(1, round(np.sqrt(mask.sum())/10))
        sel = np.s_[step//2::step, step//2::step]
        speed = np.hypot(east, north)
        refs = [max(.1, np.round(np.nanpercentile(s[:, :, mask], 95), 1))
                for s in (speed[:2], speed[2:])]
    for r, system in enumerate(('GSI', 'JEDI', 'JEDI − GSI')):
        bottom = .634 - r*.27
        fig.text(.048, bottom+.118, system, rotation=90, ha='center', va='center',
                 fontsize=14, weight='bold', color=ink)
        for c, stage in enumerate(STAGES):
            ax = fig.add_axes([.09 + c*.252, bottom, .218, .238])
            ax.set_facecolor('#e0e4eb')
            z = values[r, c]
            im = ax.pcolormesh(x, y, z, shading='auto', cmap=cmap if r < 2 else 'RdBu_r',
                               vmin=lo if r < 2 else -limit, vmax=hi if r < 2 else limit)
            if coast:
                ax.add_collection(LineCollection(coast, colors='#334155', linewidths=.65))
            if key == 'wind':
                ref = refs[int(r == 2)]
                arrows = ax.quiver(x[sel], y[sel], east[r,c][sel], north[r,c][sel],
                                   angles='xy', scale_units='width', scale=ref*12, width=.006,
                                   color=ink, edgecolor='white', linewidth=.45, pivot='middle',
                                   minlength=0)
                if r != 1 and c == 2:
                    ax.quiverkey(arrows, .86, bottom+.272, ref, f'{ref:g} m/s', coordinates='figure',
                                 labelpos='E', fontproperties={'size': 10})
            ax.plot(0, 0, marker='+', ms=12, mew=1.8, color='black',
                    path_effects=[patheffects.withStroke(linewidth=4, foreground='white')])
            ax.set(xlim=(-half, half), ylim=(-half, half), aspect='equal')
            ticks = [-half*2/3, 0, half*2/3]
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.tick_params(labelsize=9, labelleft=c == 0, labelbottom=r == 2, length=3)
            if r == 0:
                label = '1 h forecast' if c == 2 else stage
                ax.set_title(f'{a.times[c]:%H} UTC    {label}', fontsize=12, weight='bold', pad=9, color=ink)
            ax.text(.03, .035, f'{z[center]:+.4g}' if r == 2 else f'{z[center]:.4g}',
                    transform=ax.transAxes, fontsize=10, weight='bold', color=ink,
                    bbox=dict(facecolor='white', alpha=.88, edgecolor='none', pad=2))
        if r != 1:
            bar = fig.colorbar(im, cax=fig.add_axes([.849, bottom+.012, .017, .213]), extend='both')
            bar.ax.tick_params(labelsize=9)
            bar.ax.set_title(units, fontsize=10, pad=10)
    fig.text(.08, .041, 'Axes in km east and north of target (+). Inset numbers give nearest-cell values.'
             '  GSI and JEDI share a scale.', fontsize=10, color=ink)
    note = ('Bottom row shows the speed difference in color and the vector difference with arrows. Note the separate arrow scale.'
            if key == 'wind' else 'Bottom row shows JEDI minus GSI. Forecast INPUT includes any post-analysis updates.')
    fig.text(.08, .019, note, fontsize=10, color=ink)
    fig.savefig(str(a.out / f'{key}_L{level}.png'), dpi=160)
    plt.close(fig)


def main():
    a = arguments()
    files = inputs(a)
    shape, rows, cols, x, y, mask, center = region(a)
    j, i = rows.start + center[0], cols.start + center[1]
    print(f'Target (j, i) = ({j}, {i}), {np.hypot(x[center], y[center]):.2f} km from requested location')
    data = read_fields(a, files, shape, rows, cols, x, y)
    coast = coastlines(a)
    if not coast:
        print('Using local distance axes without coastlines.')
    a.out = a.out or Path(f'local_{a.cycle}_j{j}_i{i}')
    a.out.mkdir(parents=True, exist_ok=True)
    records = []
    for level, states in data.items():
        for key in FIELDS:
            values = panels(states, key)
            records.extend(stats(a, level, key, values, mask, center))
            draw(a, level, key, states, values, x, y, mask, center, coast)
            if key == 'sphum':
                print(f'L{level} target q, JEDI - GSI (g/kg)    ' +
                      ' -> '.join(f'{v:+.3f}' for v in values[2, :, center[0], center[1]]))
    with (a.out / 'local_stats.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f'Saved {len(FIELDS)*len(data)} maps and local_stats.csv in {a.out}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise SystemExit(f'Local map failed: {exc}')
