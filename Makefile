BUILD_DIR := build
TARGET := vslam
ROI_TARGET := roi_generator
CALIB_TARGET := camera_calibrator
REPORT_DIR := report
REPORT_NAME := vslam_technical_report
REPORT_FIG := architecture
PDFLATEX ?= pdflatex
PDFTOPPM ?= pdftoppm
JOBS := $(shell nproc 2>/dev/null || echo 4)

.PHONY: all build run headless test test-unit test-all roi calibrate report report-figure report-clean clean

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

report-figure:
	cd $(REPORT_DIR) && $(PDFLATEX) -interaction=nonstopmode -halt-on-error $(REPORT_FIG).tex
	cd $(REPORT_DIR) && $(PDFTOPPM) -png -r 300 -singlefile $(REPORT_FIG).pdf $(REPORT_FIG)
	rm -f $(REPORT_DIR)/$(REPORT_FIG).pdf

report: report-figure
	cd $(REPORT_DIR) && $(PDFLATEX) -interaction=nonstopmode -halt-on-error $(REPORT_NAME).tex
	cd $(REPORT_DIR) && $(PDFLATEX) -interaction=nonstopmode -halt-on-error $(REPORT_NAME).tex

report-clean:
	rm -f $(REPORT_DIR)/*.aux $(REPORT_DIR)/*.log $(REPORT_DIR)/*.out $(REPORT_DIR)/*.toc $(REPORT_DIR)/*.fls $(REPORT_DIR)/*.fdb_latexmk $(REPORT_DIR)/*.synctex.gz $(REPORT_DIR)/$(REPORT_FIG).pdf

clean:
	rm -rf $(BUILD_DIR)
