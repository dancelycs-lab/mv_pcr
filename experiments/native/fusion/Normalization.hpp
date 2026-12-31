#pragma once
#include "InteropEnums.hpp"

class Normalization {
public:
  PointCloud<PointXYZ>::Ptr InputCloud = nullptr;
  NormalizationEnum NormalizationType;
  PointXYZ FinalMinPt;
  PointXYZ FinalMaxPt;

public:
  Normalization(const PointCloud<PointXYZ>::Ptr& inputCloud, const NormalizationEnum type = NormalizationEnum::MinusOneToOne) :
    InputCloud(inputCloud),
    NormalizationType(type) {
  }

  void NormalizeCloud(PointCloud<PointXYZ>& normalizedCloud) {
    PointXYZ minPt, maxPt;
    getMinMax3D(*InputCloud, minPt, maxPt);

    switch (NormalizationType) {
    case NormalizationEnum::None:
    {
      normalizedCloud = *InputCloud;
      FinalMinPt = minPt;
      FinalMaxPt = maxPt;
      break;
    }
    case NormalizationEnum::MinusHalfToHalf:
    {
      PointXYZ center = PointXYZ((minPt.x + maxPt.x) / 2, (minPt.y + maxPt.y) / 2, (minPt.z + maxPt.z) / 2);
      normalizedCloud.resize(InputCloud->size());
      float length = max(maxPt.x - minPt.x, max(maxPt.y - minPt.y, maxPt.z - minPt.z));

      for (size_t i = 0; i < InputCloud->size(); i++) {
        PointXYZ pt;
        pt.x = (InputCloud->points[i].x - center.x) / length;
        pt.y = (InputCloud->points[i].y - center.y) / length;
        pt.z = (InputCloud->points[i].z - center.z) / length;
        normalizedCloud.points[i] = pt;
      }

      FinalMinPt = PointXYZ((minPt.x - center.x) / length, (minPt.y - center.y) / length, (minPt.z - center.z) / length);
      FinalMaxPt = PointXYZ((maxPt.x - center.x) / length, (maxPt.y - center.y) / length, (maxPt.z - center.z) / length);
      break;
    }
    case NormalizationEnum::MinusOneToOne:
    {
      PointXYZ center = PointXYZ((minPt.x + maxPt.x) / 2, (minPt.y + maxPt.y) / 2, (minPt.z + maxPt.z) / 2);
      normalizedCloud.resize(InputCloud->size());
      float length = max(maxPt.x - minPt.x, max(maxPt.y - minPt.y, maxPt.z - minPt.z));

      for (size_t i = 0; i < InputCloud->size(); i++) {
        PointXYZ pt;
        pt.x = 2 * (InputCloud->points[i].x - center.x) / length;
        pt.y = 2 * (InputCloud->points[i].y - center.y) / length;
        pt.z = 2 * (InputCloud->points[i].z - center.z) / length;
        normalizedCloud.points[i] = pt;
      }

      FinalMinPt = PointXYZ(2 * (minPt.x - center.x) / length, 2 * (minPt.y - center.y) / length, 2 * (minPt.z - center.z) / length);
      FinalMaxPt = PointXYZ(2 * (maxPt.x - center.x) / length, 2 * (maxPt.y - center.y) / length, 2 * (maxPt.z - center.z) / length);
      break;
    }
    }
  }

};