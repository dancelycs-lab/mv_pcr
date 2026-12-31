# Linux, GCC 13. Set WPD_EXTERNAL to the directory containing wpd/ and vcglib/.
N := experiments/native
CGAL_INCLUDE ?= /usr/include
WPD_EXTERNAL ?= external
FLAGS := -O3 -std=c++17
PCL := pcl_common pcl_kdtree pcl_features pcl_filters
.PHONY: all kernels
all: kernels build/fusion build/wlop build/wpd_cli build/eliminate.so build/mass.so
kernels: build/rays.so build/spread.so

build:
	mkdir -p $@

build/%.so: $(N)/%.cpp | build
	$(CXX) $(FLAGS) -fPIC -shared -ffp-contract=off $< -o $@

build/eliminate.so: $(N)/eliminate.cpp $(wildcard $(N)/cy/*.h) | build
	$(CXX) $(FLAGS) -I$(N)/cy -fPIC -shared $< -o $@

build/mass.so: $(N)/mass.cpp | build
	$(CXX) $(FLAGS) -fPIC -shared $< -o $@

build/fusion: $(N)/fusion.cpp $(wildcard $(N)/fusion/*.h*) | build
	$(CXX) -std=c++20 -O3 -fpermissive -I$(N)/fusion $< -o $@ $$(pkg-config --cflags --libs $(PCL)) -lfmt -lgomp

build/wlop: $(N)/wlop.cpp | build
	$(CXX) $(FLAGS) -DNDEBUG -DCGAL_DISABLE_GMP -I"$(CGAL_INCLUDE)" $< -o $@

build/wpd_cli: $(N)/wpdbuild.py | build
	python $< "$(WPD_EXTERNAL)"
