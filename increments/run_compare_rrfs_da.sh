#!/bin/bash

tag="baseline002"
#tag="simple_debug"
#tag="debug"
#tag="debug_4"
gsi="det_na3km_3dvar_gsi_$tag"
jedi="det_na3km_3dvar_jedi_$tag"
FIX_GSI="/lfs/h1/ops/prod/packages/rrfs.v1.0.29/fix/gsi"

#  Observation statistics only
#  python3 compare_rrfs_da.py 2024050604 \
#      --gsi det_na3km_3dvar_gsi_baseline001 \
#      --jedi det_na3km_3dvar_jedi_baseline001 \
#      -o baseline001_04z
#

#  Observation statistics and increment maps

set -x
./compare_rrfs_da.py 2024050604 \
    --gsi "$gsi" \
    --jedi "$jedi" \
    --increments \
    --grid "${FIX_GSI}/RRFS_NA_3km/fv3_grid_spec" \
    --fields T q u v \
    --level lowest \
    -o "${tag}_increments_04z"

for lev in 46 24; do
    python3 compare_rrfs_da.py 2024050604 \
        --gsi "$gsi" \
        --jedi "$jedi" \
        --increments-only \
        --grid "${FIX_GSI}/RRFS_NA_3km/fv3_grid_spec" \
        --level "$lev" \
        --fields T q u v \
        -o "${tag}_increments_04z_L${lev}"
done

#  Each increment figure contains three panels with a shared color scale.
#
#  • GSI analysis minus background
#  • JEDI analysis minus background
#  • JEDI increment minus GSI increment
#
#  You can also specify --level 45 for an upper-air model level, --stride 1 for full-resolution statistics, or --types 153 for your GPS IPW experiment.
#
#  For type 153, use gsi_benchmark001 and your new JEDI experiment because GSI baseline001 disabled PW assimilation.
