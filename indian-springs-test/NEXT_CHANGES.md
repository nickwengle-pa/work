# Next revision (requested 2026-11-26, after the DWG version a7695c2)

Everything not listed here is approved as is. Do all of these in one pass, then one full render (~60 min here).

1. **West side cut off.** The vertical frame crops the western lots (single-family loop, NW townhouses) in the wide
   shots and during grading / buildings. Re-frame: shift camera targets west and/or pull back so the whole site
   reads in the title, phase 01, phase 03 and the final pull-back.
2. **Parking lots look too sloped; less exaggeration on the proposed ground.** Drop terrain exaggeration from ×3
   toward ×2 (keep the on-screen note in sync), and level each paved lot: fit a plane per parking-lot component of the
   paving mask (cap the slope at ~5 %) in `tools/grade_dwg.py` before writing `terrain.bin`.
3. **Water bluer.** The existing lake still shows the imagery's grey-green: tint it with the lake mask
   (`masks_b` G) to a clear water blue with a little sheen. Make the stormwater basins' water the same blue
   (currently `#2b5d66`, too dark).
4. **Roads still read weakly.** Best: real centreline striping from the DWG `ROAD CENTERLINE` layer as draped
   geometry (double yellow or dashed yellow, a few cm above the asphalt), plus white edge lines; it should stay
   visible in the final shots. Also / alternatively: show pavement thickness when paving finishes (the road surface a
   little proud of the grade with a lit curb edge).

## To resume in a fresh session

The repository has the source only. These are git-ignored and must be put back if the session's machine was
recycled: `plan/master_plan.pdf` and `plan/master_plan.dwg` (re-upload; the user has both), the library clone at
`/home/user/lemomo-ai/lemo-opuscar` (with `setup.sh deps voice music` and `imageio-ffmpeg` linked as
`.venv/bin/ffmpeg`), LibreDWG 0.14 built into `/home/user/lemomo-ai/tools/libredwg`, and the network hosts in the
"lemo-opuscar films" cloud environment (already saved there). Then `sh build.sh`.
