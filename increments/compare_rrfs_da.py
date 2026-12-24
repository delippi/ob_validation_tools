#!/usr/bin/env python3
r"""Compare one hourly RRFS FV3 GSI/JEDI cycle. Run on WCOSS2 after both analyses.

  python3 compare_rrfs_da.py 2024050604 --gsi det_na3km_3dvar_gsi_baseline001 \
      --jedi det_na3km_3dvar_jedi_baseline001 -o fit04
  python3 compare_rrfs_da.py 2024050604 --increments --grid "$FIX_GSI/RRFS_NA_3km/fv3_grid_spec" -o maps04
  python3 compare_rrfs_da.py 2024050604 --increments-only --gsi-input /path/gsi/det/INPUT \
      --jedi-input /path/jedi/det/INPUT --grid /path/fv3_grid_spec --fields T q u v ps

Requires numpy, netCDF4 and matplotlib. Cartopy is optional. No online downloads.
By default read just the observation diagnostics. Use an empty output directory.
GSI adjusted departures and JEDI ombg/oman reflect each system's own operator and
corrections. The matched subset identifies reports, not identical corrected values.
Matches prefer the same rounded second, then allow a one-second difference
only if each report has a single remaining candidate in the other system.
Use --raw-pw to compare unadjusted GPS IPW for the same accepted reports.
This requires GSI unadjusted departures and JEDI ObsBias at both endpoints.
For a warm cycle compare paired files in the live stmp forecast INPUT directory.
Run after DA and before cleanup or other steps change those files. The full-cycle
update includes any intervening changes. This script does not isolate one sensor.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import csv
from datetime import datetime, timedelta, timezone
import gzip
import os
from pathlib import Path
import re
import sys

import netCDF4 as nc
import numpy as np

LABELS = {'T': 'Temperature', 'q': 'Specific humidity', 'u': 'Eastward wind',
          'v': 'Northward wind', 'ps': 'Station pressure', 'pw': 'GPS IPW'}
UNITS = {'T': 'K', 'q': 'g/kg', 'u': 'm/s', 'v': 'm/s', 'ps': 'hPa', 'pw': 'mm'}
JEDI = {'airTemperature': 'T', 'airTemperatureAt2M': 'T', 'specificHumidity': 'q',
        'specificHumidityAt2M': 'q', 'windEastward': 'u', 'windNorthward': 'v',
        'stationPressure': 'ps', 'totalPrecipitableWater': 'pw'}
GSI = {'t': ['T'], 'q': ['q'], 'uv': ['u', 'v'], 'ps': ['ps'], 'pw': ['pw']}
SYSTEMS = ('GSI', 'JEDI')
COLORS = ('#175c99', '#b94916')
INK = '#162e47'


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('cycle', help='UTC YYYYMMDDHH')
    for s in ('gsi', 'jedi'):
        parser.add_argument('--'+s, default='det_na3km_3dvar_'+s+'_baseline001',
                            help='WCOSS2 experiment name, local experiment root or analysis directory')
        parser.add_argument('--'+s+'-input', type=Path, help='warm-start det/INPUT with bk_ copies')
    parser.add_argument('-o', '--out', type=Path, help='new output directory')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--increments', action='store_true', help='also plot model updates')
    mode.add_argument('--increments-only', action='store_true', help='skip observation diagnostics')
    parser.add_argument('--grid', type=Path, help='shared fv3_grid_spec if INPUT lacks it')
    parser.add_argument('--fields', nargs='+', choices=['T', 'q', 'u', 'v', 'ps'],
                        default=['T', 'q', 'u', 'v'], help='ps sums delp over ALL levels and is expensive')
    parser.add_argument('--level', default='lowest', help='lowest or a 1-based FV3 level from top')
    parser.add_argument('--stride', type=int, default=4, help='sample every Nth model point (1 for full grid)')
    parser.add_argument('--types', nargs='+', type=int, help='restrict obs to these report types')
    parser.add_argument('--raw-pw', action='store_true',
                        help='show unadjusted GPS IPW departures with unchanged QC and other fields')
    parser.add_argument('--stats-only', action='store_true', help='write CSV and provenance without plotting')
    args = parser.parse_args()
    require(re.fullmatch(r'\d{10}', args.cycle), 'Expected a ten-digit cycle')
    args.dt = datetime.strptime(args.cycle, '%Y%m%d%H').replace(tzinfo=timezone.utc)
    args.title = args.dt.strftime('%d %b %Y   %H UTC')
    args.out = args.out or Path('rrfs_da_'+args.cycle)
    require(args.stride >= 1, 'Stride must be positive')
    if args.types:
        args.title += '   /   ' + ', '.join(map(str, args.types)) if len(args.types) <= 3 else '   /   Selected types'
    require(args.level == 'lowest' or int(args.level) >= 1, 'Invalid level')
    if args.grid or args.gsi_input or args.jedi_input:
        args.increments = True
    return args


def analysis_dir(run, args):
    day, hour = args.cycle[:8], args.cycle[8:]
    root = Path(run).expanduser()
    if not root.is_dir() and '/' not in run:
        stem = Path('ptmp') / os.environ['USER'] / 'ecflow_rrfs' / run
        root = Path('/lfs/h2/emc') / stem / stem / 'com/rrfs/v1.0'
    folder = root if root.name == 'analysis' else root / ('rrfs.'+day) / hour / 'analysis'
    require(folder.is_dir(), 'Missing analysis directory '+str(folder))
    check_path_cycle(folder, args)
    return folder


def check_path_cycle(path, args):
    match = re.search(r'rrfs\.(\d{8})/(\d{2})/', str(path.absolute())+'/')
    if match:
        require(''.join(match.groups()) == args.cycle, 'Cycle mismatch in '+str(path))


@contextmanager
def dataset(path, args):
    path = path.resolve(strict=True)
    print(path, file=args.log, flush=True)
    if path.suffix == '.gz':
        with gzip.open(path, 'rb') as stream:
            data = nc.Dataset('diagnostic', memory=stream.read())
    else:
        data = nc.Dataset(str(path), 'r')
    with data:
        yield data


def numbers(var, sl=slice(None)):
    a = np.ma.asarray(var[sl], dtype=np.float64).filled(np.nan)
    return np.where(abs(a) < 1.e10, a, np.nan)


def station_ids(var):
    a = var[:]
    if np.ma.isMaskedArray(a):
        a = a.filled(b' ' if a.dtype.kind == 'S' else '')
    if a.ndim == 2 and a.dtype.kind == 'S':
        a = np.ascontiguousarray(a).view('S%d' % a.shape[1]).reshape(-1)
    return np.char.strip(np.asarray(a, dtype='U')).astype('U32')


def collect(store, field, types, valid_b, valid_a, b, a, meta, args):
    # Apply the same finite, QC-passing sample to both departures in a system.
    for t in np.unique(types[np.isfinite(types)]):
        t = int(t)
        if args.types and t not in args.types:
            continue
        sel = types == t
        rec = store.setdefault((field, t), dict(nb=0, na=0, pairs=[], keys={}))
        rec['nb'] += int(np.count_nonzero(sel & valid_b))
        rec['na'] += int(np.count_nonzero(sel & valid_a))
        rows = np.flatnonzero(sel & valid_b & valid_a & np.isfinite(b) & np.isfinite(a))
        if not len(rows):
            continue
        rec['pairs'].append(np.stack([b[rows], a[rows]], axis=1))
        if meta is None:
            continue
        station, seconds, lat, lon, pressure, height = meta
        # Surface observer pressure may depend on the background. For profiles
        # include a vertical identifier. Exclude nonunique keys in either run.
        vertical = None
        if t in (126, 224, 227):
            vertical = height
        elif t // 100 in (1, 2) and t % 100 < 80 and field not in ('ps', 'pw'):
            vertical = pressure * 10  # tenths of a hPa
        keys = rec['keys']
        for i in rows:
            z = 0 if vertical is None else vertical[i]
            if not station[i] or not np.isfinite(seconds[i]+lat[i]+lon[i]+z):
                continue
            key = (station[i], round(seconds[i]), round(lat[i]*1000),
                   round((lon[i] % 360)*1000) % 360000, round(z))
            keys[key] = None if key in keys else (b[i], a[i])


def read_gsi(folder, args):
    store = {}
    for kind, fields in GSI.items():
        files = []
        for phase in ('ges', 'anl'):
            stem = 'diag_conv_%s_%s.%s' % (kind, phase, args.cycle)
            candidates = [folder/(stem+ext) for ext in ('.nc4', '.nc4.gz', '.nc', '.nc.gz')]
            found = [f for f in candidates if f.is_file()]
            require(len(found) <= 1, 'Ambiguous diagnostic '+stem)
            files.extend(found)
        if not files:
            print('No GSI '+kind+' diagnostics', file=args.log)
            continue
        require(len(files) == 2, 'Missing ges/anl partner for '+str(files[0]))
        with dataset(files[0], args) as bg, dataset(files[1], args) as an:
            for d in (bg, an):
                require(str(getattr(d, 'date_time', args.cycle)) == args.cycle,
                        'Wrong GSI date_time in '+str(files))
            # Pressure and adjusted temperature can change during GSI iterations.
            # Refuse to subtract different row populations or silently reorder them.
            for name in ('Observation_Type', 'Observation_Subtype', 'Station_ID',
                         'Time', 'Latitude', 'Longitude', 'Height'):
                x, y = bg[name][:], an[name][:]
                require(x.shape == y.shape and np.array_equal(np.ma.getmaskarray(x), np.ma.getmaskarray(y))
                        and np.ma.allequal(x, y),
                        'GSI ges/anl order differs for %s in %s' % (name, kind))
            t = numbers(bg['Observation_Type'])
            meta = (station_ids(bg['Station_ID']), numbers(bg['Time'])*3600,
                    numbers(bg['Latitude']), numbers(bg['Longitude']),
                    numbers(bg['Pressure']), numbers(bg['Height']))
            for field in fields:
                prefix = field+'_' if kind == 'uv' else ''
                treatment = 'unadjusted' if field == 'pw' and args.raw_pw else 'adjusted'
                name = prefix+'Obs_Minus_Forecast_'+treatment
                flags, departures = [], []
                for d in (bg, an):
                    use = numbers(d['Analysis_Use_Flag']) == 1
                    if 'Errinv_Final' in d.variables:
                        use &= numbers(d['Errinv_Final']) > 0
                    flags.append(use)
                    departures.append(numbers(d[name]) * (1000 if field == 'q' else 1))
                collect(store, field, t, *flags, *departures, meta, args)
    return store


def read_jedi(folder, args):
    store = {}
    seen = set()
    for path in sorted(folder.glob('jdiag_*.nc*')):
        if not path.name.endswith(('.nc', '.nc4', '.nc.gz', '.nc4.gz')):
            continue
        base = path.name.split('.nc')[0]
        require(base not in seen, 'Duplicate JEDI diagnostic for '+base)
        seen.add(base)
        with dataset(path, args) as d:
            if 'Location' in d.dimensions and not len(d.dimensions['Location']):
                continue
            if 'ombg' not in d.groups:
                if any(s in path.name for s in ('_winds_', '_airTemperature', '_stationPressure',
                                                '_specificHumidity', '_totalPrecipitableWater')):
                    raise ValueError('Missing ombg in '+str(path))
                print('Skipped (no ombg) '+path.name, file=args.log)
                continue
            for variable in d['ombg'].variables:
                if variable not in JEDI:
                    continue
                field = JEDI[variable]
                qcs = sorted(int(k[len('EffectiveQC'):]) for k in d.groups if re.fullmatch(r'EffectiveQC\d+', k))
                require(qcs and qcs[0] == 0 and 'oman' in d.groups,
                        'Missing initial QC or final departures in '+str(path))
                flags = [numbers(d['EffectiveQC%d/%s' % (k, variable)]) == 0 for k in (0, qcs[-1])]
                factor = {'q': 1000, 'ps': .01}.get(field, 1)
                deps = [numbers(d[g+'/'+variable])*factor for g in ('ombg', 'oman')]
                if field == 'pw' and args.raw_pw:
                    # UFO saves O - (H + bias). Restore the uncapped departure
                    # using the bias from the same outer loop at each endpoint.
                    require(qcs[-1] > 0, 'Missing final PW iteration in '+str(path))
                    for dep, used, k in zip(deps, flags, (0, qcs[-1])):
                        key = 'ObsBias%d/%s' % (k, variable)
                        require('ObsBias%d' % k in d.groups and
                                variable in d['ObsBias%d' % k].variables,
                                '--raw-pw requires '+key+' in '+str(path))
                        bias = numbers(d[key])
                        require(bias.shape == dep.shape and np.isfinite(bias[used]).all(),
                                'Invalid '+key+' for accepted PW in '+str(path))
                        dep += bias
                types = numbers(d['ObsType/'+variable])
                md = d['MetaData']
                time = md['dateTime']
                require(time.units.startswith('seconds since 1970-01-01'), 'Unexpected time units in '+str(path))
                seconds = numbers(time) - args.dt.timestamp()
                require(not len(seconds) or np.nanmax(abs(seconds)) <= 10800,
                        'JEDI observations outside the RRFS +/-3 h window in '+str(path))
                meta = None
                if 'stationIdentification' in md.variables:
                    def optional(name):
                        return numbers(md[name]) if name in md.variables else np.full(len(types), np.nan)
                    meta = (station_ids(md['stationIdentification']), seconds, numbers(md['latitude']),
                            numbers(md['longitude']), optional('pressure')/100, optional('height'))
                collect(store, field, types, *flags, *deps, meta, args)
    return store


def rms(x):
    return np.sqrt(np.mean(x*x))


def summarize(field, typ, system, sample, values, counts=('', '')):
    row = dict(sample=sample, variable=field, type=typ, system=system, units=UNITS[field],
               used_bg=counts[0], used_an=counts[1], n=len(values),
               bias_omb='', bias_oma='', rms_omb='', rms_oma='', reduction_pct='')
    if len(values):
        b, a = values.T
        rb, ra = rms(b), rms(a)
        row.update(bias_omb=b.mean(), bias_oma=a.mean(), rms_omb=rb, rms_oma=ra,
                   reduction_pct=100*(1-ra/rb) if rb else '')
    return row


def save_table(path, rows):
    with path.open('w', newline='') as f:
        csvout = csv.DictWriter(f, fieldnames=list(rows[0]))
        csvout.writeheader()
        csvout.writerows(rows)


def matched_keys(gsi, jedi):
    """Pair reports within one variable and type, reserving exact times first."""
    def neighbor(key, source, target):
        station, second, lat, lon, level = key
        candidates = [(station, second + offset, lat, lon, level) for offset in (-1, 1)]
        # A key present on both sides is reserved, including ambiguous duplicates.
        remaining = [k for k in candidates if k in target and k not in source]
        if len(remaining) == 1 and target[remaining[0]] is not None:
            return remaining[0]
        return None

    for key, value in gsi.items():
        if value is None:
            continue
        if key in jedi:
            if jedi[key] is not None:
                yield key, key
            continue
        other = neighbor(key, gsi, jedi)
        if other is not None and neighbor(other, jedi, gsi) == key:
            yield key, other


def observation_stats(args):
    results = [read_gsi(analysis_dir(args.gsi, args), args),
               read_jedi(analysis_dir(args.jedi, args), args)]
    require(any(results), 'No diagnostics found for this cycle and type selection')
    for label, result in zip(SYSTEMS, results):
        if not any(r['pairs'] for r in result.values()):
            print('WARNING: no usable '+label+' departures for this selection.', file=sys.stderr)
    rows = []
    for field in LABELS:
        pooled = defaultdict(list)
        counts = defaultdict(lambda: np.zeros(2, dtype=int))
        for key in sorted(set(results[0]) | set(results[1])):
            if key[0] != field:
                continue
            by_system = {}
            for label, result in zip(SYSTEMS, results):
                rec = result.get(key)
                if rec is None:
                    continue
                data = np.concatenate(rec['pairs']) if rec['pairs'] else np.empty((0, 2))
                n = rec['nb'], rec['na']
                rows.append(summarize(field, key[1], label, 'own', data, n))
                counts[label] += n
                pooled['own', label].append(data)
                by_system[label] = rec['keys']
            if len(by_system) == 2:
                common = list(matched_keys(by_system['GSI'], by_system['JEDI']))
                for index, label in enumerate(SYSTEMS):
                    mapping = by_system[label]
                    data = np.array([mapping[pair[index]] for pair in common]).reshape(-1, 2)
                    rows.append(summarize(field, key[1], label, 'matched', data))
                    pooled['matched', label].append(data)
        for (sample, label), arrays in pooled.items():
            total = counts[label] if sample == 'own' else ('', '')
            rows.append(summarize(field, 'all', label, sample, np.concatenate(arrays), total))
    if args.raw_pw:
        for row in rows:
            row['departure_basis'] = 'unadjusted' if row['variable'] == 'pw' else 'assimilated'
        print('Using unadjusted GPS IPW departures. QC and all other variables are unchanged.')
    save_table(args.out/'departures.csv', rows)
    print('Sample   Var System       N   RMS O-B   RMS O-A     Change')
    for r in rows:
        if r['type'] == 'all' and r['n']:
            print('%-8s %3s %-5s %7d %9.3f %9.3f %9.3f %s' %
                  (r['sample'], r['variable'], r['system'], r['n'], r['rms_omb'],
                   r['rms_oma'], r['rms_oma']-r['rms_omb'], r['units']))
    if not args.stats_only:
        for sample in ('own', 'matched'):
            usable = [r for r in rows if r['sample'] == sample and r['n']]
            if not usable:
                continue
            plot_fits([r for r in usable if r['type'] == 'all'], sample, 'summary', args)
            for field in LABELS:
                subset = [r for r in usable if r['variable'] == field and r['type'] != 'all']
                if subset:
                    plot_fits(subset, sample, field, args)


def slide(title, subtitle, args):
    fig = plt.figure(figsize=(13.6, 7.65), facecolor='white')
    fig.text(.055, .934, title, color=INK, fontsize=22, weight='bold')
    fig.text(.055, .883, subtitle, fontsize=13, color='#44566c')
    fig.text(.944, .94, args.title, ha='right', fontsize=13, color=INK)
    return fig


def finish(fig, filename, note):
    fig.text(.055, .035, note, fontsize=10.5, color='#44566c')
    fig.savefig(filename, dpi=165, facecolor='white')
    plt.close(fig)


def plot_fits(rows, sample, group, args):
    # Show actual RMS values along with relative reduction. Never pool unlike units.
    rows.sort(key=lambda r: (list(LABELS).index(r['variable']), r['type'], r['system']))
    chunks = [rows[i:i+14] for i in range(0, len(rows), 14)]
    for page, part in enumerate(chunks, 1):
        scope = 'Matched reports' if sample == 'matched' else 'Each system’s accepted reports'
        subject = 'Observation fit' if group == 'summary' else LABELS[group]+' by report type'
        fig = slide(subject, scope+'     /     Positive reduction means smaller RMS departures after DA', args)
        ax = fig.add_axes([.051, .105, .90, .69])
        ax.set_xlim(0, 1)
        ax.set_ylim(len(part)-.5, -.5)
        ax.axis('off')
        columns = [.008, .219, .36, .451, .543, .64]
        mid = .66
        vals = [r['reduction_pct'] for r in part if r['reduction_pct'] != '']
        lower = min([0]+vals)
        upper = max([10]+vals)
        def pos(v):
            return mid + .257*(v-lower)/(upper-lower)
        for i, h in enumerate(('Variable' if group == 'summary' else 'Type', 'System', 'N',
                               'O−B RMS', 'O−A RMS', 'Units')):
            ax.text(columns[i], 1.025, h, transform=ax.transAxes, ha='left' if i<2 else 'right',
                    weight='bold', fontsize=11, color=INK)
        ax.text(mid, 1.025, 'RMS reduction', transform=ax.transAxes, weight='bold', fontsize=11, color=INK)
        band = -1
        previous = None
        for y, r in enumerate(part):
            key = r['variable'], r['type']
            if key != previous:
                band += 1
            if band % 2 == 0:
                ax.axhspan(y-.5, y+.5, color='#edf3f7', zorder=0)
            color = COLORS[SYSTEMS.index(r['system'])]
            label = LABELS[key[0]] if group == 'summary' else str(key[1])
            texts = [label if previous != key else '', r['system'], format(r['n'], ','),
                     '%.3f' % r['rms_omb'], '%.3f' % r['rms_oma'], r['units']]
            for i, txt in enumerate(texts):
                ax.text(columns[i], y, txt, va='center', ha='left' if i<2 else 'right',
                        color=color if i==1 else INK, weight='bold' if i==1 else 'normal', fontsize=12)
            pct = r['reduction_pct']
            if pct != '':
                ax.barh(y, pos(pct)-pos(0), left=pos(0), height=.47, color=color)
                ax.text(.994, y, '%+.1f%%' % pct, va='center', ha='right', fontsize=12, color=color)
            previous = key
        ax.axvline(pos(0), color='#8798a7', lw=.8)
        foot = ('Unique station, type, position and level matches within ±1 second.  ' if sample=='matched'
                else 'Counts require valid departures and passing QC at both stages.  ')
        basis = 'GSI adjusted departures and JEDI ombg/oman measure fit to assimilated data.'
        if args.raw_pw and any(r['variable'] == 'pw' for r in part):
            basis = 'GPS IPW uses unadjusted departures in both systems. QC is unchanged.'
        finish(fig, args.out/('fit_%s_%s_%02d.png' % (sample, group, page)), foot+basis)


def warm_input(run, supplied, args):
    if supplied:
        folder = supplied.expanduser()
    else:
        require('/' not in run, 'Use --gsi-input and --jedi-input with local paths')
        root = Path('/lfs/h2/emc/stmp') / os.environ['USER'] / 'ecflow_rrfs' / run
        # ecFlow's date directory can be the day the cold-start chain began.
        days = [(args.dt-timedelta(days=i)).strftime('%Y%m%d') for i in (0, 1)]
        pattern = 'rrfs_forecast_'+args.cycle[8:]+'_*/det/INPUT'
        candidates = [p for day in days for pattern_ in ('*/'+pattern, pattern)
                      for p in (root/day).glob(pattern_) if (p/'bk_coupler.res').is_file()]
        candidates = [p for p in candidates if coupler(p/'bk_coupler.res') == args.dt]
        require(len(candidates) == 1, 'Expected one matching warm INPUT under %s, found %s. '
                'Pass --gsi-input and --jedi-input explicitly.' % (root, candidates))
        folder = candidates[0]
        system = 'gsi' if run == args.gsi else 'jedi'
        marker = analysis_dir(run, args)/(system+'_complete.txt')
        require(marker.is_file(), 'Missing DA completion marker '+str(marker))
        require(marker.stat().st_mtime >= (folder/'bk_coupler.res').stat().st_mtime,
                'DA completion marker predates the background. Check for a rerun.')
        print(marker, file=args.log)
    check_path_cycle(folder, args)
    for filename in ('bk_coupler.res', 'coupler.res'):
        path = folder/filename
        require(path.is_file(), 'Missing %s. Need a warm stmp INPUT including bk_ copies.' % path)
        when = coupler(path)
        print(path.resolve(), when, file=args.log)
        require(when == args.dt, '%s is valid at %s, expected %s' % (path, when, args.dt))
    return folder


def coupler(path):
    # The last row is current model time. The previous row can be initialization time.
    times = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) >= 6 and all(x.isdigit() for x in fields[:6]):
            times.append(datetime(*map(int, fields[:6]), tzinfo=timezone.utc))
    require(times, 'No valid time in '+str(path))
    return times[-1]


def coordinates(inputs, shape, args):
    grids = []
    for folder in inputs:
        path = folder/'fv3_grid_spec'
        if path.is_file():
            grids.append(path.resolve())
        else:
            require(args.grid, 'Missing %s. Supply --grid with the shared fv3_grid_spec.' % path)
            grids.append(args.grid.resolve(strict=True))
    if args.grid:
        print('Shared grid specified by user', args.grid, file=args.log)
        grids.append(args.grid.resolve(strict=True))
    result = None
    for path in dict.fromkeys(grids):
        with dataset(path, args) as grid:
            xy = []
            for name in ('grid_lont', 'grid_latt'):
                v = grid[name]
                require(v.shape == shape, '%s %s grid %s vs FV3 %s' % (path, name, v.shape, shape))
                val = numbers(v, np.s_[::args.stride, ::args.stride])
                if 'rad' in getattr(v, 'units', '').lower():
                    val = np.degrees(val)
                require(np.isfinite(val).all(), 'Missing grid coordinates')
                xy.append((val+180)%360-180 if name == 'grid_lont' else val)
            require(np.max(abs(xy[1])) <= 90, 'Bad grid latitude')
            if result is not None:
                require(np.allclose(result, xy, atol=1e-5, rtol=0), 'Different FV3 grids')
            result = xy
    return result


def read_slice(var, level, step, field):
    # Read a single horizontal plane at a time. FV3 D-grid u and v have
    # respectively one extra y and one extra x point. Center without rotating.
    i = (0, level) if var.ndim == 4 else (level,)
    if field == 'u':
        return .5*(numbers(var, i+np.s_[:-1:step, ::step]) +
                   numbers(var, i+np.s_[1::step, ::step]))
    if field == 'v':
        return .5*(numbers(var, i+np.s_[::step, :-1:step]) +
                   numbers(var, i+np.s_[::step, 1::step]))
    return numbers(var, i+np.s_[::step, ::step])


def model_field(ds, field, shape, index, args):
    name = {'T':'T', 'q':'sphum', 'u':'u', 'v':'v', 'ps':'delp'}[field]
    var = ds[name]
    nz, ny, nx = shape
    expected = (nz, ny+int(field=='u'), nx+int(field=='v'))
    require(var.shape in (expected, (1,)+expected),
            '%s has shape %s, expected %s with optional single time' % (name, var.shape, expected))
    if field == 'ps':
        # With a fixed model top, sum(delta delp) = delta surface pressure.
        return sum(read_slice(var, k, args.stride, field) for k in range(nz))*.01
    return read_slice(var, index, args.stride, field)*(1000 if field=='q' else 1)


def increments(args):
    inputs = [warm_input(args.gsi, args.gsi_input, args), warm_input(args.jedi, args.jedi_input, args)]
    require(not inputs[0].samefile(inputs[1]), 'Identical GSI and JEDI directories')
    with ExitStack() as stack:
        def open_pairs(filename):
            paths = [folder/(prefix+filename) for folder in inputs for prefix in ('bk_', '')]
            require(len({(p.stat().st_dev, p.stat().st_ino) for p in paths}) == 4,
                    'Repeated file in GSI/JEDI pairs for '+filename)
            return [stack.enter_context(dataset(path, args)) for path in paths]
        cores = open_pairs('fv_core.res.tile1.nc')
        require(not any('ua_anl' in d.variables or 'va_anl' in d.variables for d in cores),
                'Temporary analysis winds present. Wait for the JEDI wind conversion.')
        tracers = open_pairs('fv_tracer.res.tile1.nc') if 'q' in args.fields else None
        shape = cores[0]['T'].shape[-3:]
        require(all(c['T'].shape[-3:] == shape for c in cores), 'FV3 core dimensions differ')
        nz, ny, nx = shape
        index = nz-1 if args.level == 'lowest' else int(args.level)-1
        require(0 <= index < nz, 'Level outside FV3 range 1..%d' % nz)
        lon, lat = coordinates(inputs, (ny, nx), args)
        rows = []
        print('Input order per file: GSI bk_, GSI final, JEDI bk_, JEDI final.', file=args.log)
        for key in dict.fromkeys(args.fields):
            files = tracers if key == 'q' else cores
            gb, ga, jb, ja = [model_field(d, key, shape, index, args) for d in files]
            valid = np.isfinite(gb) & np.isfinite(ga) & np.isfinite(jb) & np.isfinite(ja)
            require(valid.any(), 'No common valid grid cells for '+key)
            bgdiff = rms((jb-gb)[valid])
            fields = [np.where(valid, ga-gb, np.nan), np.where(valid, ja-jb, np.nan)]
            fields.append(fields[1]-fields[0])
            level = 'column' if key=='ps' else 'L%d of %d' % (index+1, nz)
            print('%s %s  background difference RMS %.5g %s' % (key, level, bgdiff, UNITS[key]))
            for label, a in zip(('GSI', 'JEDI', 'JEDI-GSI'), fields):
                x = a[valid]
                rows.append(dict(field=key, level=level, system=label, units=UNITS[key],
                                 stride=args.stride, n=x.size, mean=x.mean(), rms=rms(x),
                                 minimum=x.min(), maximum=x.max(), background_difference_rms=bgdiff))
                if label != 'JEDI-GSI' and not np.any(x):
                    print('WARNING: zero sampled increment for %s %s. Verify DA completed.' % (label,key))
            if not args.stats_only:
                plot_model(args, key, level, lon, lat, fields, bgdiff)
        save_table(args.out/'increments.csv', rows)


def projected_grid(lon, lat):
    """Project sampled centers once. Use only local Natural Earth outlines."""
    try:
        import cartopy
        import cartopy.crs as crs
        from cartopy.io import shapereader
    except ImportError:
        return None
    src = crs.PlateCarree()
    dst = crs.LambertConformal(central_longitude=-100, central_latitude=48,
                              standard_parallels=(33, 60))
    # Keep rendering costs bounded even for full-grid statistics.
    skip = max(1, int(np.ceil(max(lon.shape)/1400)))
    xy = dst.transform_points(src, lon[::skip, ::skip], lat[::skip, ::skip])
    if not np.isfinite(xy).all():
        return None
    outlines = []
    for category, layer in [('physical', 'coastline'), ('cultural', 'admin_0_boundary_lines_land'),
                            ('cultural', 'admin_1_states_provinces_lines')]:
        for scale in ['50m', '110m', '10m']:
            name = 'ne_%s_%s.shp' % (scale, layer)
            paths = [Path(cartopy.config[k])/'shapefiles'/'natural_earth'/category/name
                     for k in ('pre_existing_data_dir', 'data_dir') if cartopy.config.get(k)]
            path = next((p for p in paths if p.is_file()), None)
            if path:
                outlines.append(list(shapereader.Reader(str(path)).geometries()))
                break
    return dst, src, xy, skip, outlines


def plot_model(args, key, level, lon, lat, fields, bgdiff):
    title = {'u':'Grid-relative U', 'v':'Grid-relative V', 'ps':'Surface pressure'}.get(key, LABELS[key])
    units = UNITS[key]
    fig = slide(title+' increments   /   '+level,
                'Analysis − background     •     FV3 native grid     •     Background difference RMS %.3g %s'
                % (bgdiff, units), args)
    limit = max(np.nanpercentile(abs(x), 99.5) for x in fields)
    if not limit:
        limit = max(np.nanmax(abs(x)) for x in fields) or 1.
    projection = projected_grid(lon, lat)
    meridians = ((lon+100+180)%360)-180-100
    opts = dict(cmap='RdBu_r', vmin=-limit, vmax=limit)
    for i, (label, x) in enumerate(zip(('GSI', 'JEDI', 'JEDI − GSI'), fields)):
        rect = [.025+.326*i, .255, .301, .493]
        if projection:
            dst, src, xy, skip, outlines = projection
            ax = fig.add_axes(rect, projection=dst)
            im = ax.pcolormesh(xy[:, :, 0], xy[:, :, 1], x[::skip, ::skip],
                               shading='auto', **opts)
            ax.set_extent([xy[:,:,0].min(), xy[:,:,0].max(), xy[:,:,1].min(), xy[:,:,1].max()], crs=dst)
            for shapes in outlines:
                ax.add_geometries(shapes, src, edgecolor='#424b56', facecolor='none',
                                  linewidth=.42, zorder=2)
            ax.gridlines(linewidth=.4, color='#53677c', alpha=.6, linestyle='--')
        else:
            ax = fig.add_axes(rect)
            im = ax.imshow(x, origin='lower', interpolation='nearest', **opts)
        ax.set_title(label, color=INK, fontsize=15, weight='bold', pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for coords, spacing in (() if projection else ((lat, 15), (meridians, 30))):
            if np.ptp(coords) > spacing and np.ptp(coords) < 320:
                levels = np.arange(np.ceil(coords.min()/spacing)*spacing, coords.max(), spacing)
                if len(levels):
                    cs = ax.contour(coords, levels=levels, linewidths=.45, colors='#485a66', alpha=.6)
                    ax.clabel(cs, fontsize=7, fmt='%d°')
        ax.text(.5, -.105, 'RMS %.3g    |    Mean %+.3g' % (np.sqrt(np.nanmean(x*x)), np.nanmean(x)),
                ha='center', transform=ax.transAxes, fontsize=11, color=INK)
    bar = fig.colorbar(im, cax=fig.add_axes([.23, .147, .54, .025]), orientation='horizontal', extend='both')
    bar.set_label(units, color=INK, fontsize=11)
    finish(fig, args.out/('increment_%s_%s.png' % (key, level.split()[0])),
           'Statistics stride %d   /   Display stride %d   /   Shared limits use the largest 99.5th percentile of absolute increments. RMS includes extremes.'
           % (args.stride, args.stride*(projection[3] if projection else 1)))


def main():
    global plt
    args = arguments()
    if not args.stats_only:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    require(not args.out.exists() or not any(args.out.iterdir()), 'Use a new or empty output directory')
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out/'inputs.txt').open('w') as args.log:
        print('Cycle UTC', args.cycle, '\nGSI', args.gsi, '\nJEDI', args.jedi, file=args.log)
        if args.raw_pw:
            print('GPS IPW exception: GSI unadjusted and JEDI ombg/oman plus matching ObsBias.',
                  file=args.log)
        print('Default O-B and O-A are adjusted GSI departures and JEDI ombg/oman. '
              'Own N requires use at both endpoints and finite departures. '
              'Matched N also requires unique pairs by station ID, type, variable, position '
              '(0.001 degree) and pressure (0.1 hPa aloft) or height (1 m for 126/224/227). '
              'Exact rounded seconds take priority. A ±1 second difference is allowed only '
              'when each report has a single remaining candidate in the other system. '
              'Unidentified reports are omitted from matches. '
              'Bias is mean O minus model. Reduction = 100*(1-RMS_A/RMS_B). '
              'Model U/V use centered D-grid components without Earth rotation. '
              'Pressure changes use the sum of layer pressure changes. '
              'Use completed, same-grid warm starts only.', file=args.log)
        if not args.increments_only:
            observation_stats(args)
        if args.increments or args.increments_only:
            increments(args)
        print('Complete', file=args.log)
    print('Saved', args.out.resolve())


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError, RuntimeError, ImportError) as err:
        sys.exit('ERROR: '+str(err))
