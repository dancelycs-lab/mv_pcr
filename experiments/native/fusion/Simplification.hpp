#pragma once

#include "InteropEnums.hpp"
#include "VoxelInfo.hpp"
#include "VoxelFarthestPointSampling.hpp"

class Simplification {
public:
  const float VoxelLength;
  PointCloud<PointXYZ>::Ptr InputCloud;
  const array<vector<VoxelInfo*>, 8>& VoxelPtrGroups;
  shared_ptr<FeatureInfo> PointDistSqrWeights = nullptr;

  // The number of points in the input cloud is less than the target number of points
  bool NeedAddPoints = false;

  // Do not add VoxelFarthestPointSampling members in VoxelInfo to avoid circular references, use dictionaries to store
  VoxelFpsToolMapSharedPtr VoxelFpsToolMapPtr;

public:
  Simplification(/*const*/ VoxelDivision& div, const shared_ptr<FeatureAnalysis>& analysis = nullptr) :
    VoxelLength(div.VoxelLength),
    InputCloud(div.InputCloud),
    VoxelPtrGroups(div.VoxelPtrGroups) {
    if (analysis != nullptr && analysis->Mode != AnalyzeMode::SpacingOnly) {
      PointDistSqrWeights = analysis->FeatureInfosMap[FeatureType::FinalPuredFusion];
    }

    if (div.RealPointNumSum < div.TotalTargetNum) {
      NeedAddPoints = true;
      VoxelFpsToolMapPtr = std::make_shared<VoxelFpsToolMap>();
    }
  }

  void SimplifyCloud(const PointCloud<PointXYZ>::Ptr& outputCloud, bool saveCloud = false) {
    float limitRange = VoxelLength / 2 + VoxelLength / 4; // The half search range is VoxelLength / 4 except for the voxel itself
    for (int i = 0; i < VoxelPtrGroups.size(); i++) {
      if (i != 0) {
        CubeSearchLimitedPoints(i, limitRange);
      }

      // More tests required
      #pragma omp parallel for if(InputCloud->size() > 1000000 && VoxelPtrGroups[i].size() > 100) num_threads(8) default(none) \
      //shared(VoxelFpsToolMapPtr)
      for (int j = 0; j < VoxelPtrGroups[i].size(); j++) {
        VoxelInfo* voxelPtr = VoxelPtrGroups[i][j];
        if (!voxelPtr->SimplifiedIndices.empty()) {
          voxelPtr->SimplifiedIndices.clear();
        }

        shared_ptr<VoxelFarthestPointSampling> voxelFps = std::make_shared<VoxelFarthestPointSampling>(InputCloud, voxelPtr, PointDistSqrWeights);
        voxelFps->FilterVoxel();
        if (NeedAddPoints) {
          (*VoxelFpsToolMapPtr)[voxelPtr] = voxelFps;
        }
      }

      for (VoxelInfo* voxelPtr : VoxelPtrGroups[i]) {
        if (saveCloud) {
          for (const int index : voxelPtr->SimplifiedIndices) {
            outputCloud->push_back(InputCloud->points[index]);
          }
        }
      }
    }
  }

  void CubeSearchLimitedPoints(const int id, const float limitRange) const {
    if (id < 0 || id >= 8) {
      return;
    }

    for (VoxelInfo* voxelPtr : VoxelPtrGroups[id]) {
      // clear history
      if (!voxelPtr->ConstraintIndices.empty()) {
        voxelPtr->ConstraintIndices.clear();
      }
      for (VoxelInfo* neighborPtr : voxelPtr->ActiveNeighbors) {
        // The neighborhood that has not been processed
        if (neighborPtr->SimplifiedIndices.empty()) {
          continue;
        }

        for (int globalId : neighborPtr->SimplifiedIndices) {
          const PointXYZ& checkPt = InputCloud->at(globalId);
          const PointXYZ& centerPt = voxelPtr->CenterPoint;

          if (centerPt.x - limitRange < checkPt.x && checkPt.x < centerPt.x + limitRange &&
            centerPt.y - limitRange < checkPt.y && checkPt.y < centerPt.y + limitRange &&
            centerPt.z - limitRange < checkPt.z && checkPt.z < centerPt.z + limitRange) {
            voxelPtr->ConstraintIndices.push_back(globalId);
          }
        }
      }
    }
  }

};


