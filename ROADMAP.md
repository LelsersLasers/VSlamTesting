# ROADMAP

- [x] Repo/flake setup
	- [x] nix_flake subfolder (base flake from 26.05)
	- [x] extremely basic C++ 26 setup (CMake + make wrapper, compile hello world)
- [x] C++ basic setup
	- mini sample program to confirm all dependencies are working
		- [x] OpenCV
		- [x] Eigen
		- [x] ImGui
		- [x] mp-units
- [x] Find video(s) for testing
	- If it is already in image form, that is okay
		- For every video/image set we need the camera configuration
- [x] Setup basic UI
	- Ideally the "SLAM" runs in real time so the UI is rendered on a different thread
	- [x] Show original frame
- [x] ROI masking
	- [x] ROI mask for ignoring skybox, front wing, etc
	- [x] Show masked frame as well in UI (top/bottom stacked view)
- [ ] Cone detection
	- [x] Find and evaluate cone detection methods
	- [ ] Show detected cones in UI (bounding boxes or keypoints)
- [ ] Local frame cone mapping
	- [ ] Track uncertainty of detected cones
	- [ ] Show local frame cone map in UI (top down 2D view)
	
