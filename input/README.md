## Coordinate Frame & Manual Parameters

### 1. Coordinate Frames
- Image Pixel Frame (`u, v`): Origin `(0, 0)` at top-left; `+u` (`x`) right, `+v` (`y`) down.
- Camera Optical Frame (`X_c, Y_c, Z_c`): `+X_c` right, `+Y_c` down, `+Z_c` forward.
- Vehicle Frame (`X_v, Y_v, Z_v` - ISO 8855): Origin on ground below rear axle center; `+X_v` forward, `+Y_v` left, `+Z_v` up. Positive `pitch_deg` means pitched downward toward the track (`v_horizon = cy - fy * tan(pitch)`).

### 2. Standard Formula Student Cone Dimensions
- Small Cones (Blue = Left, Yellow = Right, Small Orange = Entry/Exit):
  - Height: `0.325 m`, Width: `0.228 m`
- Big Orange Cones (Start / Finish Gate):
  - Height: `0.505 m`, Width: `0.285 m`

## Input Specific

### bcn_trackdrive

#### ROI Masking Coordinates (`bcn_trackdrive`)
- Horizon / Skybox Cutoff: Ignore `y < 235 px`
- Ego-Vehicle Polygon (`[x, y]` px):
  ```
  [150, 1080], [150, 710], [260, 515], [500, 515], [650, 590],
  [880, 590], [1050, 550], [1265, 550], [1310, 760], [1310, 1080]
  ```
