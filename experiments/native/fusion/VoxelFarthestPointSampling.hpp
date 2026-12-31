#pragma once
#include "VoxelInfo.hpp"
#include <random>

class VoxelFarthestPointSampling {
public:
  PointCloud<PointXYZ>::Ptr InputCloud;
  VoxelInfo* VoxelPtr;
  shared_ptr<FeatureInfo> PointDistSqrWeights;

  int VoxelOriginNum;
  int VoxelTargetNum;

public:
  VoxelFarthestPointSampling(const PointCloud<PointXYZ>::Ptr& inputCloud, VoxelInfo* voxelInfo, const shared_ptr<FeatureInfo>& pointDistSqrWeights = nullptr) :
    InputCloud(inputCloud),
    VoxelPtr(voxelInfo),
    PointDistSqrWeights(pointDistSqrWeights),
    VoxelOriginNum(voxelInfo->OriginalIndices.size()),
    VoxelTargetNum(voxelInfo->ActualTargetNumber) {
  }

  // Squared distance metric is used. squared weights and squared distances are multiplied
  float GetSquaredWeightedDistanceTo(const int currentGlobalId, const int targetGlobalId) const {
    return GetSquaredWeightedDistanceTo(currentGlobalId, InputCloud->points[targetGlobalId]);
  }

  float GetSquaredWeightedDistanceTo(const int currentGlobalId, const PointXYZ& targetPoint) const {
    const float squareDist = geometry::squaredDistance(InputCloud->points[currentGlobalId], targetPoint);

    if (PointDistSqrWeights == nullptr) {
      return squareDist;
    }

    return squareDist * PointDistSqrWeights->Values[currentGlobalId];
  }

  int GetFarthestVoxelCenterIndex(float& maxDistance) const {
    int maxIdx = 0;
    float maxDist = 0.0f;
    for (int i = 0; i < VoxelPtr->OriginalIndices.size(); i++) {
      const float dist = GetSquaredWeightedDistanceTo(VoxelPtr->OriginalIndices[i], VoxelPtr->CenterPoint);
      if (dist > maxDist) {
        maxIdx = i;
        maxDist = dist;
      }
    }

    maxDistance = maxDist;
    return maxIdx;
  }

  vector<float> SqrDistances;
  int MaxVoxelIndex;

  void FilterVoxel() {
    if (VoxelTargetNum < 0) {
      throw std::runtime_error("VoxelTargetNum must be greater than 0! ");
    }

    if (VoxelTargetNum == 0) {
      VoxelPtr->SavedMaxDistances = { 0.0f };
      return;
    }

    int limitedSize = VoxelPtr->ConstraintIndices.size();
    SqrDistances = vector<float>(VoxelOriginNum, numeric_limits<float>::max());

    if (VoxelPtr->ConstraintIndices.empty()) {
      // If there is no constraint point, select the farthest point from the voxel center as the starting point
      float maxDistance;
      MaxVoxelIndex = GetFarthestVoxelCenterIndex(maxDistance);
      VoxelPtr->SavedMaxDistances.push_back(maxDistance);

    } else {
      // Otherwise, select the point farthest from all constraint points as the starting point
      for (size_t j = 0; j < limitedSize; j++) {
        for (size_t i = 0; i < VoxelOriginNum; i++) {
          float sqrDist = GetSquaredWeightedDistanceTo(VoxelPtr->OriginalIndices[i], VoxelPtr->ConstraintIndices[j]);
          SqrDistances[i] = min(SqrDistances[i], sqrDist);
        }
      }

      auto maxIt = ranges::max_element(SqrDistances);
      MaxVoxelIndex = std::distance(SqrDistances.begin(), maxIt);
      VoxelPtr->SavedMaxDistances.push_back(SqrDistances[MaxVoxelIndex]);
    }

    int maxGlobalIndex = VoxelPtr->OriginalIndices[MaxVoxelIndex];
    VoxelPtr->SimplifiedIndices.push_back(maxGlobalIndex);
    SqrDistances[MaxVoxelIndex] = -1.0;

    for (size_t j = 1; j < VoxelTargetNum; j++) {
      ContinueAddPoints();
    }
  }

  void ContinueAddPoints() {
    int maxGlobalIndex = VoxelPtr->OriginalIndices[MaxVoxelIndex];
    const PointXYZ& maxVoxelPoint = InputCloud->points[maxGlobalIndex];
    int nextMaxVoxelIndex = 0;

    for (size_t i = 0; i < VoxelOriginNum; i++) {
      if (SqrDistances[i] == -1.0) {
        continue;
      }

      float sqrDist = GetSquaredWeightedDistanceTo(VoxelPtr->OriginalIndices[i], maxVoxelPoint);
      SqrDistances[i] = min(SqrDistances[i], sqrDist);
      if (SqrDistances[i] > SqrDistances[nextMaxVoxelIndex]) {
        nextMaxVoxelIndex = i;
      }
    }

    MaxVoxelIndex = nextMaxVoxelIndex;
    VoxelPtr->SavedMaxDistances.push_back(SqrDistances[MaxVoxelIndex]);
    maxGlobalIndex = VoxelPtr->OriginalIndices[MaxVoxelIndex];
    VoxelPtr->SimplifiedIndices.push_back(maxGlobalIndex);
    SqrDistances[MaxVoxelIndex] = -1.0;
  }

};

using VoxelFpsToolMap = unordered_map<VoxelInfo*, shared_ptr<VoxelFarthestPointSampling>>;
using VoxelFpsToolMapSharedPtr = shared_ptr<VoxelFpsToolMap>;