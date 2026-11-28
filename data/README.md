# Development data

The first fixture is a generated 320 × 240 MP4 at 24 fps. It uses a procedural scene with seed 471 and no external media. The intended horizontal image motion starts after the first quarter of the clip and stops at the third quarter. The input adds sinusoidal displacement on both axes. The adjacent JSON stores the intended and noisy first-to-frame transforms in pixel coordinates.

Generate the development fixture with `python generate_fixture.py outputs/synthetic-pan.mp4`. The default clip has 96 frames. Use a separate seed and motion configuration for final synthetic measurements after the settings are frozen. Real clips and the held-out manifest are tracked in issue #3.

## Real development clips

The first two real clips come from Shakiness-QuAD, version 1, by Borhen-Eddine Dakkar, Azeddine Beghdadi, Stefania Colonnese, Naveed Iqbal, and Azzedine Zerguine (© 2024). The repository landing page lists CC BY 4.0, and the bundled readme also specifies educational and research use with attribution. This project uses the clips for coursework and records the source and modifications. [Dataset and licence](https://doi.org/10.17632/zndt65jb5s.1)

| Clip | Original file metadata | Baseline input | Why it is useful |
| --- | --- | --- | --- |
| Walking_1.mp4 | 1920 × 1080, nominal 30 fps, 240 frames | 640 × 360 at constant 30 fps, all 240 frames | Walking includes repeated camera bounce and forward progress. |
| Parallax_2.mp4 | 1280 × 720, 30 fps, 216 frames | 640 × 360 at constant 30 fps, all 216 frames | Near and distant scene points can follow different image motion. |

The original values above come from probing the files. Input preparation standardizes resolution and frame rate and removes audio. The comparison shows that prepared input beside the stabilized output. These clips are development data. Reserve separate scenes for the final evaluation. There is no intended-motion reference for these files.

Download and run the walking sample from the repository root with the project environment active. Substitute `Parallax_2` and its download link for the second sample. [Parallax_2 source file](https://data.mendeley.com/datasets/zndt65jb5s/1/files/d4c9b837-4e77-4b46-9573-2d9a6595c364)

```sh
mkdir -p data/raw outputs
curl -fL 'https://data.mendeley.com/public-files/datasets/zndt65jb5s/files/6a14e835-5c83-464b-a4d5-34ffdfe4b980/file_downloaded' -o data/raw/Walking_1.mp4
ffmpeg -i data/raw/Walking_1.mp4 -map 0:v:0 -vf 'scale=640:360,fps=30' -an -c:v libx264 -preset fast outputs/Walking_1-dev.mp4
python stabilize.py outputs/Walking_1-dev.mp4 --output outputs/Walking_1-fixed.mp4 \
  --comparison outputs/Walking_1-compare.mp4 --diagnostics outputs/Walking_1-fixed.json
```

With a 0.25-second smoothing radius and a 90% minimum retained area, the baseline retained 90.25% in both clips. It reduced correction strength on 7 of 240 walking frames and 3 of 216 parallax frames. All frame pairs passed the current motion-estimation checks. Those checks measure whether the tracker accepted a model. The retained-area and attenuation figures describe rendering behavior and do not measure perceptual stability.
