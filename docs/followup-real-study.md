# Follow-up real-video smoothing comparison

This extends the controlled synthetic comparison in issue #12 and freezes reusable real inputs for #13 and #14. The [manifest](../data/followup_real_clips.csv) lists eight sources absent from the initial benchmark. Each prepared clip has 180 frames at 640 × 360 and 30 fps. The source hash, metadata, license, and trim range are in the manifest.

## Scene selection and provenance

The selection uses only the source footage. Freeze the clip list, trim ranges, and [independent tracking regions](../data/followup_real_regions.json) before measuring stabilization. The three pan clips span slow movement, a longer building reveal, and a nighttime rotation. The two walking scenes test a crowded courtyard and a street with moving vehicles. The two parallax scenes contain distinct foreground structures against distant architecture. The coastal running clip stresses fast motion and sparse usable background. None of the source videos provides the intended camera path.

| Clip | Scene | Source time at 30 fps | Tracking region |
| --- | --- | --- | --- |
| pan_hewlett | Fence and house reveal | 4–10 s | House, fence, and fixed scene texture |
| pan_fence | Slow fence-line turn | 6–12 s | Land and fence below the sky |
| pan_colonnade | Nighttime architectural turn | 0–6 s | Columns above pedestrians |
| walk_courtyard | Crowded courtyard | 0–6 s | Architectural arches above the crowd |
| walk_street | City street with pedestrians and vehicles | 0–6 s | Upper facades away from the right-side bus |
| parallax_facade | Street ornament and building at different depths | 0–6 s | Upper facade |
| parallax_lights | Night street with close lights and distant buildings | 0–6 s | Outer facades above road traffic |
| stress_coastal_run | Rapid motion along a coastal road | 0–6 s | Left-side vegetation and the distant shoreline |

Hewlett House is by CrescentBeachProd and is available under CC BY 4.0. The fence-line clip is attributed to Al Nash and BLM Montana/Dakotas and listed as public domain. The six remaining sources are from Shakiness-QuAD v1 by Borhen-Eddine Dakkar, Azeddine Beghdadi, Stefania Colonnese, Naveed Iqbal, and Azzedine Zerguine (© 2024). Its landing page lists CC BY 4.0 and the included readme describes educational and research use with attribution. Preparation trims, rescales, normalizes frame rate, and removes audio. [Hewlett House source](https://commons.wikimedia.org/wiki/File:Old_Bethpage_Village_Restoration_Hewlett_House.webm) · [Fence-line source](https://commons.wikimedia.org/wiki/File:Fence_line_looking_NW_panning_left_(49717336301).webm) · [Shakiness-QuAD](https://doi.org/10.17632/zndt65jb5s.1)

## Method and reproduction

Run from the repository root.

```sh
python scripts/prepare_dataset.py --manifest data/followup_real_clips.csv
python scripts/compare_real_smoothing.py
```

The runner checks the raw hashes and prepared clip dimensions and frame counts. It estimates motion once per clip and gives that path to every smoother. The short window uses four frames of radius, the long window eight, and the constant blend gives the short window 30% weight as frozen in the synthetic study. The crop floor is 90%. The guarded constant shares the adaptive context fallback, to test the influence of that fallback.

The score is RMS background acceleration in pixels per frame squared. Independent SIFT matches connect the same source points across three consecutive frames, and each candidate correction is applied to those points before crop-resize. Each reported center frame needs at least eight distinct points. Coverage is the proportion of eligible center frames meeting that requirement. Lower jitter is useful evidence for those tracks. Assess intentional-motion preservation with the known trajectories in the synthetic study. The real score can also reflect parallax, remaining foreground tracks, and changes in visible features.

Optional `--render CLIP_ID` writes the fixed-long, constant, and adaptive output MP4s for the selected clip.

## Results

The run uses evaluation commit `5418188` and the constant-blend calibration from `3fd523c`. The table reports the independent background jitter score. The complete [per-clip results](real-smoothing/measurements.csv) add the short fixed and guarded constant controls. The [run record](real-smoothing/run.json) records the prepared-input hashes and settings.

| Clip | Original | Long fixed | Constant 30/70 | Adaptive | Retained area, constant / adaptive |
| --- | ---: | ---: | ---: | ---: | ---: |
| House pan | 0.0855 | 0.0748 | 0.0747 | 0.0762 | 97.65% / 97.65% |
| Fence pan | 0.1126 | 0.1054 | 0.1054 | 0.1063 | 98.24% / 98.24% |
| Colonnade pan | 0.2515 | 0.2086 | 0.2094 | 0.2175 | 97.22% / 96.64% |
| Courtyard walk | 0.0895 | 0.1342 | 0.1327 | 0.1323 | 98.39% / 98.39% |
| Street walk | 0.6638 | 0.3493 | 0.3506 | 0.3745 | 96.80% / 96.80% |
| Facade parallax | 0.1895 | 0.1827 | 0.1832 | 0.1918 | 96.64% / 95.64% |
| Lights parallax | 0.1850 | 0.1496 | 0.1504 | 0.1562 | 97.07% / 96.49% |
| Coastal running | 0.1901 | 0.1919 | 0.1916 | 0.1915 | 97.81% / 97.81% |

The constant blend has lower measured jitter than adaptive on six of eight scenes. Actual crop matches on five scenes. Within those five the constant blend is lower on three, including the street walk. The adaptive blend is lower by less than 0.001 on the other two. The long fixed control is competitive, particularly on the parallax and street-walking scenes. Both blends improve the street walk and all three pans on this measure, while both add measured jitter to the courtyard walk. Both are close to the original in the coastal running scene.

Both blends preserve a similar broad pan. The summed median horizontal motion of the background tracks in the three pan clips stays within about 2.1% of the input value for both blends. That endpoint proxy measures visible motion in the selected regions. The source has no reference trajectory for the intended pan.

All scenes have sufficient points in every eligible frame triplet for the chosen regions. This indicates coverage and leaves possible point-level errors, out-of-plane motions, or foreground contamination. No correction reached the 90% crop floor, and all stabilized outputs retained at least 95.64% of the prepared input area. Treat this real split as evidence for motion trade-offs with slack in the crop constraint. The synthetic study and the first real benchmark provide the tighter crop examples.
