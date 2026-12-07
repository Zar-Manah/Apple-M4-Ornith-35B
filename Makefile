CXX := /usr/bin/clang++
CXXFLAGS := -std=c++20 -O3 -DNDEBUG -mcpu=apple-m4 -flto -fno-math-errno -ffp-contract=fast -DACCELERATE_NEW_LAPACK -Wall -Wextra -Wno-unused-parameter -Isrc
LDFLAGS := -flto -framework Accelerate -lpthread

SRCS := src/main.cpp src/gguf.cpp src/m4_pool.cpp src/quant_m4.cpp src/model_qwen35moe.cpp src/tokenizer.cpp src/server.cpp
OBJS := $(SRCS:src/%.cpp=build/%.o)
TARGET := Local-Ornith-35B-Apple-M4-Engine

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(OBJS) -o $@ $(LDFLAGS)

build/%.o: src/%.cpp src/*.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf build $(TARGET)

.PHONY: all clean
