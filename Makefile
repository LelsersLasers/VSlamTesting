BUILD_DIR := build
TARGET := vslam
ROI_TARGET := roi_generator
CALIB_TARGET := camera_calibrator
JOBS := $(shell nproc 2>/dev/null || echo 4)

.PHONY: all build run headless test test-unit test-all roi calibrate clean

all: build

build:
	cmake -B $(BUILD_DIR) -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
	cmake --build $(BUILD_DIR) -j$(JOBS)

run: build
	./$(BUILD_DIR)/$(TARGET)

headless: build
	./$(BUILD_DIR)/$(TARGET) --headless

test-unit: build
	ctest --test-dir $(BUILD_DIR) -L unit --output-on-failure

test-all: build
	ctest --test-dir $(BUILD_DIR) --output-on-failure -V

test: test-all

roi: build
	./$(BUILD_DIR)/$(ROI_TARGET)

calibrate: build
	./$(BUILD_DIR)/$(CALIB_TARGET)

clean:
	rm -rf $(BUILD_DIR)
