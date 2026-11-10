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

## Input Specific

### bcn_trackdrive

#### ROI Masking Coordinates (`bcn_trackdrive`)
- Horizon / Skybox Cutoff: Ignore `y < 243 px`
- Ego-Vehicle Polygon (`[x, y]` px):
  ```
  [124, 1080], [229, 758], [518, 593], [624, 559], [761, 542],
  [878, 570], [1112, 689], [1286, 887], [1368, 1080]
  ```
