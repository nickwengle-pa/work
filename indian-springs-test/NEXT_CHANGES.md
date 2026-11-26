# Revision log

## Round requested 2026-11-26 (after a7695c2): done

1. West side cut off: the camera aimed at the mean of the property-line vertices, ~230 m east of the site's area
   centroid. `grade_dwg.py` now writes the area centroid; the page uses a 46° lens and pulled-back framing so the
   whole site (western lots included) reads in the wide shots, grading, buildings and the final pull-back.
2. Parking lots too sloped: terrain exaggeration ×3 → ×2 (on-screen note updated); each paved lot is levelled to a
   best-fit plane with the slope capped at 5 % (11 lots).
3. Water bluer: the existing lake gets a water surface (PDF lake fill, level from USGS ground) in the same clear blue
   as the stormwater basins.
4. Roads: double-yellow centre lines and white edge lines drawn as geometry along the DWG road centrelines, laid in
   road order after paving and kept in the final shots; brighter curbs. (Widths are exaggerated so they read.)

## To resume in a fresh session

The repository has the source only. These are git-ignored and must be put back if the session's machine was
recycled: `plan/master_plan.pdf` and `plan/master_plan.dwg` (re-upload; the user has both), the library clone at
`/home/user/lemomo-ai/lemo-opuscar` (with `setup.sh deps voice music` and `imageio-ffmpeg` linked as
`.venv/bin/ffmpeg`), LibreDWG 0.14 built into `/home/user/lemomo-ai/tools/libredwg`, and the network hosts in the
"lemo-opuscar films" cloud environment (already saved there). Then `sh build.sh`.
