#pragma once
#include "InteropEnums.hpp"
#include <string>

// Properties for cloud display
struct CloudShowProps {
  char Id[255];
  double Size;
  double R;
  double G;
  double B;
};

struct Point3D {
  float X;
  float Y;
  float Z;
};

struct BasicCloudInfo {
  int PointNum;
  Point3D MinPoint;
  Point3D MaxPoint;
};

inline Point3D ToPoint3D(const PointXYZ& point) {
  return Point3D{ point.x, point.y, point.z };
}

struct DownSamplingArgs {
  DownsamplingEnum DownsamplingType = DownsamplingEnum::None;
  float UnitSize = 0.001f;
  int SampleNum = 50000;
};

struct FusionCoefficient {
  float SquaredSpacing = 1;
  float SurfaceVariation = 0;
  float VariationDifference = 0;
  float NormalDifference = 0;
  float MeanCurvature = 0;
  float SqrtGaussCurvature = 0;
  float ProjectionDistance = 0;

  bool operator==(const FusionCoefficient& rhs) const {
    return SquaredSpacing == rhs.SquaredSpacing &&
      SurfaceVariation == rhs.SurfaceVariation &&
      VariationDifference == rhs.VariationDifference &&
      NormalDifference == rhs.NormalDifference &&
      MeanCurvature == rhs.MeanCurvature &&
      SqrtGaussCurvature == rhs.SqrtGaussCurvature &&
      ProjectionDistance == rhs.ProjectionDistance;
  }
};

struct AnalyzeArgs {
  int ThreadNum = 8;
  AnalyzeMode Mode = AnalyzeMode::AllFeatures;
  int NormalKSearch = 15;
  int SpacingNeighborNum = 7;
  int VariationDiffNeighborNum = 7;
  int NormalDiffNeighborNum = 10;
  int CurvatureNeighborNum = 10;
  int ProjectionNeighborNum = 12;

  FusionCoefficient Coefficient = FusionCoefficient();

  string ToString() const {
    switch (Mode) {
    case AnalyzeMode::None:
      return "None";
    case AnalyzeMode::SpacingOnly:
      return "SpacingOnly";
    case AnalyzeMode::AllFeatures:
      return "AllFeatures_" + ToWeightString();
    case AnalyzeMode::AllButNotPured:  // Deprecated
      return "AllButNotPured_" + ToWeightString();
    default:
      throw std::invalid_argument("Invalid AnalyzeMode");
    }
  }

  string ToWeightString() const {
    return fmt::format("{}_{}_{}_{}_{}_{}_{}",
      Coefficient.SquaredSpacing,
      Coefficient.SurfaceVariation,
      Coefficient.VariationDifference,
      Coefficient.NormalDifference,
      Coefficient.MeanCurvature,
      Coefficient.SqrtGaussCurvature,
      Coefficient.ProjectionDistance);
  }
};

struct AutoProcessArgs {
  int TotalTargetNum = 4096;
  DownSamplingArgs DownSamplingArgs;
  NormalizationEnum NormalizationType = NormalizationEnum::None;
  AnalyzeArgs AnalyzeArgs;
};

struct VoxelNumberInfo {
  double VoxelLength;
  int XNum;
  int YNum;
  int ZNum;
  int ActiveNum;
};
