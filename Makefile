CXX := clang++
MLX_ROOT ?= /tmp/mlx_exp65/lib/python3.12/site-packages/mlx
CXXFLAGS := -std=c++20 -O3 -mcpu=apple-m4 -ffast-math -Isrc -I$(MLX_ROOT)/include
LDFLAGS := -L$(MLX_ROOT)/lib -Wl,-rpath,$(MLX_ROOT)/lib -Wl,-rpath,@executable_path/lib -lmlx

TARGET := build/metal_rl_engine

all: $(TARGET)

$(TARGET): src/main.cpp src/engine.hpp src/kernels.hpp src/distributed.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) src/main.cpp $(LDFLAGS) -o $(TARGET)

clean:
	rm -rf build
