// pch.h: precompiled header

#ifndef PCH_H
#define PCH_H

#pragma warning (disable:4996)
#pragma warning (disable:4819)

#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <algorithm>
#include <numeric>
#include <unordered_map>
#include <memory>
#include <omp.h>
#include <cmath>

#include <pcl/point_types.h>
#include <pcl/PointIndices.h>
#include <pcl/point_cloud.h>
#include <pcl/io/auto_io.h>
#include <pcl/io/obj_io.h>
#include <pcl/io/ifs_io.h>
#include <pcl/common/common.h>
#include <pcl/common/common_headers.h>
#include <pcl/common/transforms.h>
#include <pcl/common/geometry.h>
#include <pcl/common/distances.h>
#include <pcl/common/pca.h>
#include <pcl/common/centroid.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/random_sample.h>
#include <pcl/filters/uniform_sampling.h>
#include <pcl/filters/approximate_voxel_grid.h>
#include <pcl/filters/grid_minimum.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/search/search.h>
#include <pcl/kdtree/kdtree.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/features/normal_3d_omp.h>
#include "NormalEstimationSaveNeighborsOMP.hpp"
#include <pcl/features/principal_curvatures.h>
#include <Eigen/Dense>

// Caution: Using namespace in header file is not recommended. This project ensures that there are no header file conflicts. If you use this project in your own project, please do not use the following namespace in the header file.
using namespace Eigen;
using namespace std;
using namespace pcl;

#endif //PCH_H
