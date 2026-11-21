# Native C++ client-side ADC scorer (PALETTE). No external dependencies.
#
#   make -C native/adc/cpp            # build/libpadc.a, build/test_padc
#   make -C native/adc/cpp test       # unit tests (all kernels vs reference)
#
# e2e/reinspire/build.sh and tests/test_native_build.py run `make test` on this
# same build/ directory, so the test binary is compiled once and reused.
#
# The baseline translation units target plain x86-64 (scalar fallback); only
# kernels_avx2.cpp is compiled with AVX2/FMA/BMI2 and is selected at runtime.
CXX      ?= g++
BUILD    ?= build
TUNE     ?= -mtune=znver3
CXXFLAGS ?= -O3 -g
CXXFLAGS += -std=c++17 $(TUNE) -ffp-contract=off -fno-fast-math -Wall -Wextra -Iinclude
AVX2     := -mavx2 -mfma -mbmi2
# Explicit so that a C driver (CXX=gcc, the native/build.py default) also links.
LDLIBS   += -lstdc++ -lm

LIB_OBJ := $(BUILD)/padc.o $(BUILD)/kernels_avx2.o
HDRS    := include/padc/padc.hpp src/kernels.hpp

all: $(BUILD)/libpadc.a $(BUILD)/test_padc

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/padc.o: src/padc.cpp $(HDRS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/kernels_avx2.o: src/kernels_avx2.cpp $(HDRS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(AVX2) -c $< -o $@

$(BUILD)/libpadc.a: $(LIB_OBJ)
	ar rcs $@ $^

$(BUILD)/test_padc: tests/test_padc.cpp $(BUILD)/libpadc.a $(HDRS)
	$(CXX) $(CXXFLAGS) -Isrc $< $(BUILD)/libpadc.a $(LDLIBS) -o $@

test: $(BUILD)/test_padc
	$(BUILD)/test_padc

clean:
	rm -rf $(BUILD)

.PHONY: all test clean
