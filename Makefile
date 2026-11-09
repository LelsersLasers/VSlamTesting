BUILD_DIR := build
TARGET := vslam
ROI_TARGET := roi_generator
CALIB_TARGET := camera_calibrator

.PHONY: all build run roi calibrate clean

all: build

build:
	cmake -B $(BUILD_DIR) -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
	cmake --build $(BUILD_DIR) -j

run: build
	./$(BUILD_DIR)/$(TARGET)

roi: build
	./$(BUILD_DIR)/$(ROI_TARGET)

calibrate: build
	./$(BUILD_DIR)/$(CALIB_TARGET)

clean:
	rm -rf $(BUILD_DIR)
