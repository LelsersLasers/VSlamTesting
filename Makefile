BUILD_DIR := build
TARGET := vslam
ROI_TARGET := roi_generator
CALIB_TARGET := camera_calibrator

.PHONY: all build run test roi calibrate clean

all: build

build:
	cmake -B $(BUILD_DIR) -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
	cmake --build $(BUILD_DIR) -j

run: build
	./$(BUILD_DIR)/$(TARGET)

test: build
	ctest --test-dir $(BUILD_DIR) --output-on-failure -V

roi: build
	./$(BUILD_DIR)/$(ROI_TARGET)

calibrate: build
	./$(BUILD_DIR)/$(CALIB_TARGET)

clean:
	rm -rf $(BUILD_DIR)
