## Coordinate Frame & Manual Parameters

### 1. Coordinate Frames
- Image Pixel Frame (`u, v`): Origin `(0, 0)` at top-left; `+u` (`x`) right, `+v` (`y`) down.
- Camera Optical Frame (`X_c, Y_c, Z_c`): `+X_c` right, `+Y_c` down, `+Z_c` forward.
- Vehicle Frame (`X_v, Y_v, Z_v` - ISO 8855): Origin on ground below rear axle center; `+X_v` forward, `+Y_v` left, `+Z_v` up. Positive `pitch_deg` means pitched downward toward the track ($v_{\text{horizon}} = c_y - f_y \tan(\theta)$).

### 2. Standard Formula Student Cone Dimensions
- Small Cones (Blue = Left, Yellow = Right, Small Orange = Entry/Exit):
  - Height: `0.325 m`, Width: `0.228 m`
- Big Orange Cones (Start / Finish Gate):
  - Height: `0.505 m`, Width: `0.285 m`

---

## Available Test Datasets (`input/<dataset_name>/`)

All datasets follow the Formula Student Driverless (FSD) cone color convention (**Blue = Left**, **Yellow = Right**, **Orange = Start/Finish/Entry/Exit Gates**) and are kept under `100 MiB` so Git LFS is not required.

| Dataset | Team / Car | Event | Resolution | FPS | Duration | Size | Preprocessing / ROI Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `bcn_trackdrive` | BCN eMotorsport (`#E54`) | FSS Trackdrive (1.6 laps) | `1920x1080` | `23.975` | `40.3s` | `22.2 MiB` | Original baseline sequence; ego nosecone/tires masked via ROI |
| `bcn_trackdrive_full` | BCN eMotorsport (`#E54`) | FSS Trackdrive (Full 10 laps) | `1920x1080` | `24.000` | `257.7s` | `75.8 MiB` | Trimmed logo intro/outro (`9.0s..266.7s`); CRF 23 scaled `< 100 MiB` |
| `bcn_skidpad` | BCN eMotorsport (`#E54`) | FSS Skidpad | `1920x1080` | `24.000` | `38.1s` | `35.4 MiB` | Trimmed logo intro/outro (`9.0s..47.1s`); same camera setup as `bcn_trackdrive` |
| `bcn_fss24_trackdrive` | BCN eMotorsport (`#454`) | FSS 2024 Trackdrive | `608x586` | `30.000` | `30.1s` | `6.4 MiB` | Cropped to onboard sub-window (`crop=608:586:0:324`) |
| `bcn_xaloc_autocross` | UPC ecoRacing / BCN (`Xaloc`) | Driverless Autocross | `984x964` | `30.000` | `46.0s` | `22.5 MiB` | Trimmed continuous high-speed lap (`14.0s..60.0s`); cropped left sub-window (`crop=984:964:0:58`) |
| `chalmers_fseast22_lap` | Chalmers Formula Student | FS East 2022 Autocross/Trackdrive | `988x1080` | `29.970` | `18.0s` | `7.6 MiB` | Trimmed split-screen segment (`15.1s..33.0s`); cropped left sub-window (`crop=988:1080:0:0`) |
| `chalmers_fseast24_trackdrive` | Chalmers Formula Student (`#95`) | FS East 2024 Trackdrive (Full 10 laps) | `1920x1080` | `30.000` | `214.8s` | `63.6 MiB` | Trimmed external/logo cuts (`6.2s..221.0s`); CRF 23; HUD gauges, lap table, map & strut masked via ROI |
| `chalmers_fsg24_trackdrive` | Chalmers Formula Student (`#95`) | FSG 2024 Trackdrive (Full 10 laps) | `1920x1080` | `30.000` | `298.3s` | `81.0 MiB` | Trimmed broadcast cuts (`26.8s..325.1s`); CRF 24; broadcast HUD, gauges & strut masked via ROI |
| `epfl_vega_skidpad` | EPFL Racing Team (`Vega`) | Driverless Skidpad | `720x1280` | `30.000` | `28.5s` | `6.9 MiB` | Trimmed start countdown (`2.0s..30.5s`); top/bottom RaceBox HUD masked via `horizon_y` and `ego_polygon` |
| `isam_skidpad` | ISAM (`#519`) | Driverless Skidpad | `1920x1080` | `25.000` | `35.1s` | `17.7 MiB` | Full uncropped onboard sequence; high-angle downward pitch (`24.13 deg`) |
| `kit19d_fseast_autocross` | KA-RaceIng (`KIT19d`) | FS East 2019 Autocross | `1920x1080` | `59.940` | `47.2s` | `14.5 MiB` | Full uncropped 60 fps onboard sequence; left roll-hoop mount with `+15.2 deg` camera roll |
| `kit19d_fsg_acceleration` | KA-RaceIng (`KIT19d`) | FSG 2019 Acceleration | `1920x1080` | `59.940` | `60.0s` | `13.8 MiB` | Full uncropped 60 fps onboard sequence; left roll-hoop mount with `+2.8 deg` camera roll |
| `kit19d_fsg_skidpad` | KA-RaceIng (`KIT19d`) | FSG 2019 Skidpad | `1920x1080` | `59.940` | `47.1s` | `17.4 MiB` | Full uncropped 60 fps onboard sequence; left roll-hoop mount with `+2.8 deg` camera roll |
| `kit22d_autocross` | KA-RaceIng (`KIT22d`) | FS East 2022 Trackdrive (Full 10 laps) | `1920x1080` | `30.000` | `148.8s` | `77.7 MiB` | Full uncropped 10-lap sequence; top-left track map, top-right lap box, and roll-hoop struts masked via ROI |
| `revolve_ntnu_autocross` | Revolve NTNU | Driverless Autocross | `936x1052` | `59.940` | `35.9s` | `15.3 MiB` | Cropped to left onboard sub-window (`crop=936:1052:0:0`) |

---

## Calibrated Camera Parameters Summary

| Dataset | `fx = fy` (px) | `cx, cy` (px) | `hfov, vfov` (deg) | `x_m, y_m, z_m` (m) | `roll, pitch, yaw` (deg) | `horizon_y` (px) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bcn_trackdrive` | `960.0` | `960.0, 540.0` | `90.0, 58.7` | `0.45, -0.04, 1.27` | `0.00, 17.13, -3.65` | `243` |
| `bcn_trackdrive_full` | `960.0` | `960.0, 540.0` | `90.0, 58.7` | `0.45, -0.04, 1.27` | `0.00, 17.13, -3.65` | `243` |
| `bcn_skidpad` | `960.0` | `960.0, 540.0` | `90.0, 58.7` | `0.45, -0.04, 1.18` | `0.00, 12.29, -3.65` | `350` |
| `bcn_fss24_trackdrive` | `418.4` | `304.0, 293.0` | `72.0, 70.0` | `0.40, 0.00, 1.17` | `0.00, 15.88, 0.00` | `180` |
| `bcn_xaloc_autocross` | `652.9` | `492.0, 482.0` | `74.0, 72.9` | `0.35, 0.00, 0.92` | `0.00, 7.59, -0.80` | `405` |
| `chalmers_fseast22_lap` | `732.4` | `494.0, 540.0` | `68.0, 72.8` | `0.35, 0.00, 1.32` | `0.00, 3.52, 0.00` | `505` |
| `chalmers_fseast24_trackdrive` | `665.0` | `960.0, 540.0` | `110.6, 78.2` | `0.35, -0.18, 1.09` | `-1.80, 7.35, -2.80` | `443` |
| `chalmers_fsg24_trackdrive` | `665.0` | `960.0, 540.0` | `110.6, 78.2` | `0.35, -0.18, 1.09` | `-1.80, 7.20, -2.80` | `445` |
| `epfl_vega_skidpad` | `599.1` | `360.0, 640.0` | `62.0, 93.8` | `0.35, 0.00, 1.10` | `0.00, 3.34, 0.00` | `615` |
| `isam_skidpad` | `960.0` | `960.0, 540.0` | `90.0, 58.7` | `0.30, -0.05, 1.33` | `0.00, 24.13, 2.50` | `120` |
| `kit19d_fseast_autocross` | `820.0` | `960.0, 540.0` | `99.0, 66.7` | `0.35, -0.22, 1.22` | `15.20, 1.54, -4.50` | `240` |
| `kit19d_fsg_acceleration` | `820.0` | `960.0, 540.0` | `99.0, 66.7` | `0.35, -0.22, 1.22` | `2.80, 1.26, -2.00` | `470` |
| `kit19d_fsg_skidpad` | `820.0` | `960.0, 540.0` | `99.0, 66.7` | `0.35, -0.22, 1.22` | `2.80, 1.40, -2.00` | `470` |
| `kit22d_autocross` | `780.0` | `960.0, 540.0` | `101.8, 69.4` | `0.35, 0.00, 1.05` | `0.00, 3.96, -1.10` | `505` |
| `revolve_ntnu_autocross` | `680.9` | `468.0, 526.0` | `69.0, 75.4` | `0.35, 0.00, 1.00` | `0.00, 6.37, 1.40` | `470` |
