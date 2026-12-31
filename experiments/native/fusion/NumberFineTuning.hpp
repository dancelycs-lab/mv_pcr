#pragma once
#include "VoxelInfo.hpp"
#include "VoxelFarthestPointSampling.hpp"

class NumberFineTuning {

public:
  PointCloud<PointXYZ>::Ptr InputCloud;
  vector<VoxelInfo*> ActiveVoxels;
  int TotalTargetNum;
  int RealPointNumSum;
  VoxelFpsToolMapSharedPtr VoxelFpsToolMapPtr;

public:
  NumberFineTuning(const VoxelDivision& div, const VoxelFpsToolMapSharedPtr& voxelFpsToolMapPtr = nullptr) :
    InputCloud(div.InputCloud),
    ActiveVoxels(div.ActiveVoxels),
    TotalTargetNum(div.TotalTargetNum),
    RealPointNumSum(div.RealPointNumSum),
    VoxelFpsToolMapPtr(voxelFpsToolMapPtr) {
  }

  // If you need the indices of the simplified points, you can modify the function to return the indices.
  /*vector<int>*/void AdjustCloud(const PointCloud<PointXYZ>::Ptr& resultCloud) {
    double averageVoxelNum = RealPointNumSum / ActiveVoxels.size();

    int toDeleteNum = RealPointNumSum - TotalTargetNum;
    if (toDeleteNum < 0) {
      // add points
      int toAddNum = -toDeleteNum;
      int everyCycleAddNum = (ActiveVoxels.size() + 1) / 2;

      while (true) {
        ranges::sort(ActiveVoxels, [](const VoxelInfo* a, const VoxelInfo* b) {
          return a->SavedMaxDistances.back() > b->SavedMaxDistances.back();
          });

        for (int i = 0; i < everyCycleAddNum; i++) {
          if (toAddNum == 0) {
            break;
          }

          if (ActiveVoxels[i]->SimplifiedIndices.size() < ActiveVoxels[i]->OriginalIndices.size()) {
            (*VoxelFpsToolMapPtr)[ActiveVoxels[i]]->ContinueAddPoints();
            toAddNum--;
          }
        }

        if (everyCycleAddNum < ActiveVoxels.size()) {
          everyCycleAddNum++;
        }

        if (toAddNum == 0) {
          break;
        }
      }

    } else if (toDeleteNum > 0) {
      // remove points
      ranges::sort(ActiveVoxels, [](const VoxelInfo* a, const VoxelInfo* b) {
        return a->SavedMaxDistances.back() < b->SavedMaxDistances.back();
        });

      //// for debug
      // vector<float> finalDistances;
      // for (int i = 0; i < ActiveVoxels.size(); i++) {
      //   finalDistances.push_back(ActiveVoxels[i]->SavedMaxDistances.back());
      // }

      vector<bool> hasDeleteLastPoint(ActiveVoxels.size(), false);
      double arg1 = 0.5, arg2 = 0.25;
      while (true) {
        for (int i = 0; i < ActiveVoxels.size(); i++) {
          if (toDeleteNum == 0) {
            break;
          }

          if (hasDeleteLastPoint[i]) {
            continue;
          }

          const bool b1 = ActiveVoxels[i]->ActualTargetNumber - ActiveVoxels[i]->IdealTargetNumber >= arg1 - (ActiveVoxels[i]->GroupId - 1) * arg1 / 8;
          const bool b2 = ActiveVoxels[i]->ActualTargetNumber >= arg2 * averageVoxelNum;

          if (b1 && b2) {
            ActiveVoxels[i]->SimplifiedIndices.pop_back();
            toDeleteNum--;
            hasDeleteLastPoint[i] = true;
          }
        }

        if (toDeleteNum == 0) {
          break;
        }

        arg1 /= 2; arg2 /= 2;
      }
    } else {
      // nothing to do
    }

    //vector<int> indices;
    for (const VoxelInfo* voxelPtr : ActiveVoxels) {
      for (const int index : voxelPtr->SimplifiedIndices) {
        resultCloud->push_back(InputCloud->points[index]);
        //indices.push_back(index);
      }
    }

    //return indices;
  }

};

