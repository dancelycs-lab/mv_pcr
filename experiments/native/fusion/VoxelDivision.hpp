#pragma once
#include "pch.h"
#include "VoxelInfo.hpp"
#include "Shared.hpp"


class VoxelDivision {
public:
  // in
  PointCloud<PointXYZ>::Ptr InputCloud = nullptr;
  PointXYZ BoxMinPt;
  PointXYZ BoxMaxPt;
  shared_ptr<FeatureAnalysis> Analysis;

  // out
  Vector3f Span;
  int XNum = 0;
  int YNum = 0;
  int ZNum = 0;
  float VoxelLength = 0.0;
  VoxelInfoGridPtr VoxelsPtr = nullptr;
  vector<VoxelInfo*> ActiveVoxels{};  // Filter the active ones for easy traverse
  array<vector<VoxelInfo*>, 8> VoxelPtrGroups;

  // in
  int TotalTargetNum = 0;

  //out 
  int RealPointNumSum = 0;

public:
  VoxelDivision(const PointCloud<PointXYZ>::Ptr& inputCloud, const PointXYZ& boxMinPt, const PointXYZ& boxMaxPt, int totalTargetNum, const shared_ptr<FeatureAnalysis>& analysis = nullptr) :
    InputCloud(inputCloud),
    BoxMinPt(boxMinPt),
    BoxMaxPt(boxMaxPt),
    TotalTargetNum(totalTargetNum),
    Analysis(analysis) {
  }

  int GetEstimateVoxelNumber(float length) {
    int xNum = GetVoxelNum(Span.x(), length);
    int yNum = GetVoxelNum(Span.y(), length);
    int zNum = GetVoxelNum(Span.z(), length);
    return xNum * yNum * zNum - max(xNum - 2, 0) * max(yNum - 2, 0) * max(zNum - 2, 0);
  }

  void ComputeVoxelLength() {
    Span = Vector3f(BoxMaxPt.x - BoxMinPt.x, BoxMaxPt.y - BoxMinPt.y, BoxMaxPt.z - BoxMinPt.z);

    //// for reference
    //if (writeResult) {
    //  cout << "Evaluating edge length ..." << endl;
    //  VoxelLength = globalCurrentLength;
    //  XNum = GetVoxelNum(Span.x(), VoxelLength);
    //  YNum = GetVoxelNum(Span.y(), VoxelLength);
    //  ZNum = GetVoxelNum(Span.z(), VoxelLength);
    //  logger->WriteThenSep(fmt::format("({}*{}*{})", XNum, YNum, ZNum));
    //  int estimateNum = XNum * YNum * ZNum - max(XNum - 2, 0) * max(YNum - 2, 0) * max(ZNum - 2, 0);
    //  logger->WriteThenSep(estimateNum);
    //  return;
    //}

    float maxSpan = max(Span.x(), max(Span.y(), Span.z()));
    int idealUpperNum = TotalTargetNum / 25;  // estimate <= idealNum，and hope estimate is slightly less than idealNum
    int low = 1, high = 100;

    // First determine the value of "high" to avoid the estimated number of voxels being far less than idealNum when the longest edge has 100 voxels
    while (true) {
      float length = maxSpan / high;
      int estimateNum = GetEstimateVoxelNumber(length);
      if (estimateNum < idealUpperNum) {
        low = high;
        high *= 2;
      } else {
        break;
      }
    }

    // Start binary search to find the maximum number of voxels on the edge that satisfies estimateNum <= idealUpperNum
    while (low <= high) {
      int mid = (low + high) / 2;
      float length = maxSpan / mid;
      int estimateNum = GetEstimateVoxelNumber(length);
      if (estimateNum == idealUpperNum) {
        high = mid;
        break;
      }

      if (estimateNum < idealUpperNum) {
        low = mid + 1;
      } else {
        high = mid - 1;
      }
    }

    VoxelLength = maxSpan / high;

    XNum = GetVoxelNum(Span.x(), VoxelLength);
    YNum = GetVoxelNum(Span.y(), VoxelLength);
    ZNum = GetVoxelNum(Span.z(), VoxelLength);
  }

  void DivideCloud() {
    ComputeVoxelLength();

    VoxelsPtr = std::make_shared<VoxelInfoGrid>(XNum, vector<vector<VoxelInfo>>(YNum, vector<VoxelInfo>(ZNum, VoxelInfo())));

    for (int i = 0; i < InputCloud->size(); i++) {
      int xId = min((int)((InputCloud->points[i].x - BoxMinPt.x) / VoxelLength), XNum - 1);
      int yId = min((int)((InputCloud->points[i].y - BoxMinPt.y) / VoxelLength), YNum - 1);
      int zId = min((int)((InputCloud->points[i].z - BoxMinPt.z) / VoxelLength), ZNum - 1);
      //int globalId = ToGlobalId(xId, yId, zId);
      VoxelInfo& current = (*VoxelsPtr)[xId][yId][zId];
      if (!current.IsActive) {
        current.XIndex = xId;
        current.YIndex = yId;
        current.ZIndex = zId;

        current.MinPoint = PointXYZ(BoxMinPt.x + xId * VoxelLength, BoxMinPt.y + yId * VoxelLength, BoxMinPt.z + zId * VoxelLength);
        const PointXYZ& voxelMinPt = current.MinPoint;

        current.MaxPoint = PointXYZ(voxelMinPt.x + VoxelLength, voxelMinPt.y + VoxelLength, voxelMinPt.z + VoxelLength);
        const PointXYZ& voxelMaxPt = current.MaxPoint;

        current.CenterPoint = PointXYZ(
          (voxelMinPt.x + voxelMaxPt.x) / 2,
          (voxelMinPt.y + voxelMaxPt.y) / 2,
          (voxelMinPt.z + voxelMaxPt.z) / 2);

        current.IsActive = true;
      }

      current.OriginalIndices.push_back(i);
    }

    FilterActiveVoxels();

    //// for reference
    //if (writeResult)
    //  logger->WriteThenSep(ActiveVoxels.size());
  }

private:

  void FilterActiveVoxels() {
    VoxelInfoGrid& voxels = *VoxelsPtr;
    for (int i = 0; i < XNum; i++) {
      for (int j = 0; j < YNum; j++) {
        for (int k = 0; k < ZNum; k++) {
          if (voxels[i][j][k].IsActive) {
            ActiveVoxels.push_back(&voxels[i][j][k]);
          }
        }
      }
    }
  }


  int GetVoxelNum(float edgeLength, float voxelLength) {
    float voxelNumF = edgeLength / voxelLength;
    int voxelNum = (int)voxelNumF;
    if (voxelNumF > (float)voxelNum) {
      voxelNum++;
    }
    return voxelNum;
  }

public:

  void CalcActiveNeighbors() const {
    if (VoxelsPtr == nullptr) {
      throw std::runtime_error("Voxels have not been initialized! ");
    }

    for (VoxelInfo* voxelPtr : ActiveVoxels) {
      const int i = voxelPtr->XIndex;
      const int j = voxelPtr->YIndex;
      const int k = voxelPtr->ZIndex;

      for (int p = -1; p <= 1; p++) {
        for (int q = -1; q <= 1; q++) {
          for (int r = -1; r <= 1; r++) {
            if (p == 0 && q == 0 && r == 0) {
              continue;
            }

            const int xId = i + p;
            const int yId = j + q;
            const int zId = k + r;

            if (xId >= 0 && xId < XNum && yId >= 0 && yId < YNum && zId >= 0 && zId < ZNum &&
              (*VoxelsPtr)[xId][yId][zId].IsActive) {
              voxelPtr->ActiveNeighbors.push_back(&(*VoxelsPtr)[xId][yId][zId]);
            }
          }
        }
      }
    }
  }


  float CalcWeightSum() const {
    float allSum = 0;
    if (Analysis == nullptr) {
      for (VoxelInfo* voxelPtr : ActiveVoxels) {
        const int num = voxelPtr->OriginalIndices.size();
        voxelPtr->NumberWeightSum = num;
        allSum += num;
      }
    } else {
      for (VoxelInfo* voxelPtr : ActiveVoxels) {
        float sum = 0;
        for (const int index : voxelPtr->OriginalIndices) {
          const float temp = Analysis->FeatureInfosMap[FeatureType::FinalFusion]->Values[index];
          sum += temp;
        }

        voxelPtr->NumberWeightSum = sum;
        allSum += sum;
      }
    }

    return allSum;
  }


  void CalcTargetNum() {
    RealPointNumSum = 0;
    vector<VoxelInfo*> errorVoxels;

    const float weightSum = CalcWeightSum();
    for (VoxelInfo* voxelPtr : ActiveVoxels) {
      float idealTargetNum = voxelPtr->NumberWeightSum / weightSum * TotalTargetNum;
      if (idealTargetNum > voxelPtr->OriginalIndices.size()) {
        idealTargetNum = voxelPtr->OriginalIndices.size();
        errorVoxels.push_back(voxelPtr);
      }

      voxelPtr->IdealTargetNumber = min<float>(idealTargetNum, voxelPtr->OriginalIndices.size());
      voxelPtr->ActualTargetNumber = ceilf(idealTargetNum);

      RealPointNumSum += voxelPtr->ActualTargetNumber;
    }

    if (RealPointNumSum < TotalTargetNum) {
      cout << "RealPointNumSum < TotalTargetNum" << endl;
    }
  }


  void GroupVoxels() {
    if (VoxelsPtr == nullptr) {
      throw std::runtime_error("Voxels have not been initialized! ");
    }

    for (VoxelInfo* voxelPtr : ActiveVoxels) {
      const int i = voxelPtr->XIndex;
      const int j = voxelPtr->YIndex;
      const int k = voxelPtr->ZIndex;

      if (i % 2 == 0 && j % 2 == 0 && k % 2 == 0) {
        voxelPtr->GroupId = 1;
        VoxelPtrGroups[0].push_back(voxelPtr);
      } else if (i % 2 == 0 && j % 2 == 0 && k % 2 == 1) {
        voxelPtr->GroupId = 2;
        VoxelPtrGroups[1].push_back(voxelPtr);
      } else if (i % 2 == 0 && j % 2 == 1 && k % 2 == 0) {
        voxelPtr->GroupId = 3;
        VoxelPtrGroups[2].push_back(voxelPtr);
      } else if (i % 2 == 0 && j % 2 == 1 && k % 2 == 1) {
        voxelPtr->GroupId = 4;
        VoxelPtrGroups[3].push_back(voxelPtr);
      } else if (i % 2 == 1 && j % 2 == 0 && k % 2 == 0) {
        voxelPtr->GroupId = 5;
        VoxelPtrGroups[4].push_back(voxelPtr);
      } else if (i % 2 == 1 && j % 2 == 0 && k % 2 == 1) {
        voxelPtr->GroupId = 6;
        VoxelPtrGroups[5].push_back(voxelPtr);
      } else if (i % 2 == 1 && j % 2 == 1 && k % 2 == 0) {
        voxelPtr->GroupId = 7;
        VoxelPtrGroups[6].push_back(voxelPtr);
      } else if (i % 2 == 1 && j % 2 == 1 && k % 2 == 1) {
        voxelPtr->GroupId = 8;
        VoxelPtrGroups[7].push_back(voxelPtr);
      }
    }
  }
};
