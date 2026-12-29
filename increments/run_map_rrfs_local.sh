#!/bin/bash
python3 map_rrfs_local.py 2024050611

exit
python3 map_rrfs_local.py 2024050611 \
      --width-km 150 \
      --levels 45 46 47 \
      -o belize_zoom
