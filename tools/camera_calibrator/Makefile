BUILD_DIR := build
TARGET := camera_calibrator
VIDEO ?= ../../input/bcn_trackdrive/video.mp4

.PHONY: all build run clean

all: build

build:
	cmake -B $(BUILD_DIR) -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
	cmake --build $(BUILD_DIR) -j

run: build
	./$(BUILD_DIR)/$(TARGET) $(VIDEO)

clean:
	rm -rf $(BUILD_DIR)
