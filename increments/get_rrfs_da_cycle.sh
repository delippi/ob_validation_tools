#!/bin/bash
#PBS -N rrfs_da_cycle
#PBS -q dev_transfer
#PBS -A RRFS-DEV
#PBS -j oe
#PBS -S /bin/bash
#PBS -l walltime=02:00:00
#PBS -l place=vscatter:shared,select=1:ncpus=1:mem=16GB

# Submit from the directory containing compare_rrfs_da.py on WCOSS2.
#   qsub -v CYCLE=2024050604,DRY_RUN=1 get_rrfs_da_cycle.sh
#   qsub -v CYCLE=2024050604 get_rrfs_da_cycle.sh
#   qsub -v CYCLE=2024050604,CORE_ONLY=1,INCREMENTS_ONLY=1 get_rrfs_da_cycle.sh
# Or run interactively where HPSS transfers are allowed. See --help.
set -eo pipefail
if [[ -n ${PBS_O_WORKDIR:-} ]]; then
    cd "$PBS_O_WORKDIR"
    tool_dir=$PWD
else
    tool_dir=$(cd "$(dirname "$0")" && pwd)
fi
if ! command -v htar >/dev/null && type module >/dev/null 2>&1 && [[ " $* " != *" --help "* ]]; then
    module load hpss
fi

# Use the standard library so the transfer job needs no NetCDF or plotting modules.
exec python3 -u - "$tool_dir" "$@" <<'PY'
import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

tool_dir = Path(sys.argv.pop(1))
env = os.environ.get
parser = argparse.ArgumentParser(
    prog="get_rrfs_da_cycle.sh",
    description="Restore one warm RRFS cycle for GSI and JEDI from hourly HPSS archives.",
    epilog="PBS variables: CYCLE, GSI_EXP, JEDI_EXP, HPSS_ROOT, OUT, GRID, DRY_RUN, "
           "CORE_ONLY, INCREMENTS_ONLY. Use 1 for flags. Submit from the comparison script directory.")
parser.add_argument("cycle", nargs="?", default=env("CYCLE"), help="UTC YYYYMMDDHH")
parser.add_argument("--gsi", default=env("GSI_EXP", "det_na3km_3dvar_gsi_baseline002"))
parser.add_argument("--jedi", default=env("JEDI_EXP", "det_na3km_3dvar_jedi_baseline002"))
parser.add_argument("--hpss-root", type=Path, default=env("HPSS_ROOT",
    "/NCEPDEV/emc-meso/5year/Donald.E.Lippi/RRFSv1/May2024_retro/v1.2.0"))
parser.add_argument("--out", type=Path, default=env("OUT"),
                    help="new directory (default /lfs/h2/emc/ptmp/$USER/rrfs_da/CYCLE)")
parser.add_argument("--grid", type=Path, default=env("GRID",
    "/lfs/h1/ops/prod/packages/rrfs.v1.0.29/fix/gsi/RRFS_NA_3km/fv3_grid_spec"))
parser.add_argument("--dry-run", action="store_true", default=env("DRY_RUN") == "1",
                    help="list exact archive members and total bytes without extracting")
parser.add_argument("--core-only", action="store_true", default=env("CORE_ONLY") == "1",
                    help="skip FV3 tracers and omit q from increment plots")
parser.add_argument("--increments-only", action="store_true", default=env("INCREMENTS_ONLY") == "1",
                    help="omit observation diagnostics")
args = parser.parse_args()
if not re.fullmatch(r"[0-9]{10}", args.cycle or ""):
    parser.error("supply a UTC cycle YYYYMMDDHH or set CYCLE")
try:
    valid = datetime.strptime(args.cycle, "%Y%m%d%H")
except ValueError:
    parser.error("invalid UTC cycle")
if args.gsi == args.jedi or not all(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", s)
                                    for s in (args.gsi, args.jedi)):
    parser.error("use distinct experiment directory names for --gsi and --jedi")
if not args.hpss_root.is_absolute():
    parser.error("use an absolute HPSS root")
out = (args.out or Path("/lfs/h2/emc/ptmp") / os.environ["USER"] / "rrfs_da" / args.cycle).absolute()
grid = args.grid.absolute()
model = ["coupler.res", "fv_core.res.tile1.nc"]
if not args.core_only:
    model.append("fv_tracer.res.tile1.nc")


def inventory(archive):
    print("Checking", archive)
    result = subprocess.run(["htar", "-tvf", str(archive)], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, universal_newlines=True)
    if result.returncode:
        raise ValueError("Cannot list %s\n%s" % (archive, result.stdout[-1500:]))
    entries = {}
    for line in result.stdout.splitlines():
        cols = line.split()
        if cols[:1] == ["HTAR:"]:
            cols = cols[1:]
        if len(cols) != 6 or not cols[0].startswith("-") or not cols[2].isdigit():
            continue
        name = cols[-1]
        key = name[2:] if name.startswith("./") else name
        if key in entries:
            raise ValueError("Duplicate member %s in %s" % (key, archive))
        entries[key] = (name, int(cols[2]))
    if not entries:
        raise ValueError("No regular file entries recognized in %s" % archive)
    return entries


def diagnostics(entries, system, folder):
    if system == "gsi":
        pattern = r"diag_conv_(t|q|uv|ps|pw)_(ges|anl)\." + args.cycle + r"\.nc4?(?:\.gz)?"
    else:
        pattern = r"jdiag_[A-Za-z0-9_.-]+\.nc4?(?:\.gz)?"
    found = {}
    for key in entries:
        match = re.fullmatch(re.escape(folder) + pattern, key)
        if not match:
            continue
        ident = match.groups() if system == "gsi" else key.split(".nc")[0]
        if ident in found:
            raise ValueError("Ambiguous diagnostic " + key)
        found[ident] = key
    if not found:
        raise ValueError("Missing %s diagnostics. Use --increments-only for model files alone." % system)
    if system == "gsi":
        for kind, phase in found:
            if (kind, "ges" if phase == "anl" else "anl") not in found:
                raise ValueError("Missing GSI ges/anl partner for " + kind)
    return list(found.values())


def plan(system, experiment, background):
    hour = valid - timedelta(hours=1) if background else valid
    archive = args.hpss_root / experiment / hour.strftime("rrfs.%Y%m%d/%H.tar")
    entries = inventory(archive)
    folder = hour.strftime("%H/")
    # prep_cyc duplicates the previous forecast restart as bk_* before updating INPUT.
    prefix = folder + ("forecast/RESTART/" + valid.strftime("%Y%m%d.%H0000.")
                       if background else "forecast/INPUT/")
    base = Path(experiment)
    wanted = {prefix + f: base / "INPUT" / (("bk_" if background else "") + f) for f in model}
    if not background:
        marker = folder + "analysis/" + system + "_complete.txt"
        if marker not in entries:
            raise ValueError("Missing %s in %s. Check for a cold start or skipped DA." % (marker, archive))
    for key in wanted:
        if key not in entries:
            raise ValueError("Missing %s in %s. Need a warm cycle with archived INPUT and "
                             "the previous F001 RESTART." % (key, archive))
    if not background and not args.increments_only:
        for key in diagnostics(entries, system, folder + "analysis/"):
            wanted[key] = base / "analysis" / Path(key).name
    selected = []
    for key, dest in wanted.items():
        name, size = entries[key]
        if size == 0:
            raise ValueError("Empty file in %s: %s" % (archive, name))
        selected.append((name, size, dest))
    return archive, selected


def check_time(path):
    # The last six-integer row is the current model time, as in compare_rrfs_da.py.
    current = None
    for line in path.read_text().splitlines():
        row = line.split()
        if len(row) >= 6 and all(x.isdigit() for x in row[:6]):
            current = datetime(*map(int, row[:6]))
    if current != valid:
        raise ValueError("%s has time %s, expected %s UTC" % (path, current, valid))


def extract(archive, selected, work):
    print("Restoring", archive)
    names = "".join(name + "\n" for name, _, _ in selected)
    subprocess.run(["htar", "-xvf", str(archive), "-L", "-"], input=names,
                   universal_newlines=True, cwd=str(work), check=True)
    for name, size, dest in selected:
        path = work / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
            raise ValueError("Missing or wrong size after extraction: " + str(path))
        if dest.name.endswith("coupler.res"):
            check_time(path)
        target = out / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        path.rename(target)


def main():
    if not args.dry_run and os.path.lexists(str(out)):
        raise ValueError("Destination exists. Choose a new --out directory: " + str(out))
    if not shutil.which("htar"):
        raise ValueError("htar unavailable. Load the WCOSS2 hpss module.")
    print("UTC cycle", args.cycle, "  Destination", out)
    # Check both analyses first, then both previous cycles, before moving any data.
    plans = [plan(system, exp, bg) for bg in (False, True)
             for system, exp in (("gsi", args.gsi), ("jedi", args.jedi))]
    total = sum(size for _, files in plans for _, size, _ in files)
    for archive, files in plans:
        print("%s  %d files, %.2f GB" % (archive, len(files), sum(f[1] for f in files)/1e9))
        if args.dry_run:
            for name, size, dest in files:
                print("  %d  %s -> %s" % (size, name, dest))
    print("Total: %d bytes (%.2f GB)" % (total, total/1e9))
    if not grid.is_file():
        print("WARNING: Grid unavailable here. Check --grid before comparing:", grid)
    if args.dry_run:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(str(out.parent)).free < total:
        raise ValueError("Insufficient free space on destination filesystem")
    out.mkdir()
    work = out / ".incomplete"
    work.mkdir()
    print("Comparing a previous F001 restart with the archived forecast INPUT.")
    print("Confirm the run used that restart without fallback. Other pre-forecast updates may be included.")
    for archive, files in plans:
        extract(archive, files, work)
    # HTAR creates the parent directories. Remove only empty staging directories.
    for folder, _, _ in os.walk(str(work), topdown=False):
        os.rmdir(folder)
    common = ["python3", str(tool_dir / "compare_rrfs_da.py"), args.cycle]
    for system, exp in (("gsi", args.gsi), ("jedi", args.jedi)):
        common.extend(["--" + system, exp + "/analysis", "--" + system + "-input", exp + "/INPUT"])
    common.extend(["--grid", str(grid)])
    if args.core_only:
        common.extend(["--fields", "T", "u", "v"])
    print("Verified file sizes and all four coupler times. Run the comparison separately.")
    print("cd " + shlex.quote(str(out)))
    # Observation fits are independent of the FV3 level. Compute them only once.
    for level in ("lowest", "46", "24"):
        mode = "--increments" if level == "lowest" and not args.increments_only else "--increments-only"
        cmd = common + [mode]
        output = "comparison_" + args.cycle
        if level != "lowest":
            cmd.extend(["--level", level])
            output += "_L" + level
        cmd.extend(["-o", output])
        print(" ".join(shlex.quote(arg) for arg in cmd))


try:
    main()
except (OSError, ValueError, subprocess.CalledProcessError) as exc:
    sys.exit("ERROR: " + str(exc))
PY
