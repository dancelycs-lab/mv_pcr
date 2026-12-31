#pragma once

#include "InteropStructs.hpp"
#include "FeatureInfo.hpp"

class FeatureAnalysis {
public:
  // input
  PointCloud<PointXYZ>::Ptr InputCloud = nullptr;
  // Copy from AnalyzeArgs
  int ThreadNum;
  AnalyzeMode Mode;
  int NormalKSearch;
  int SpacingNeighborNum;
  int VariationDiffNeighborNum;
  int NormalDiffNeighborNum;
  int CurvatureNeighborsNum;
  int ProjectionNeighborsNum;
  FusionCoefficient Coefficient = FusionCoefficient();
  int MaxNeighborsNum = 0;  // The maximum number of neighbors for all the features
  const double Bias = 1e-6;  // If the fusion coefficient is less than this value, it will be ignored

  // output
  std::shared_ptr<vector<vector<int>>> NeighborsIndices = nullptr;  // Save the indices of neighbors for feature analysis
  std::shared_ptr<vector<vector<float>>> NeighborsSqrDists = nullptr;  // Save the squared distances of neighbors for feature analysis

  search::KdTree<PointXYZ>::Ptr KdTree;
  NormalEstimationSaveNeighborsOMP<PointXYZ, Normal> NormalEstimationTool;
  PointCloud<Normal>::Ptr CloudNormals = nullptr;

  PrincipalCurvaturesEstimation<PointXYZ, Normal, PrincipalCurvatures> PrincipalCurvaturesEstimationTool;
  PointCloud<PrincipalCurvatures>::Ptr CloudPrincipalCurvatures = nullptr;

  map<FeatureType, shared_ptr<FeatureInfo>> FeatureInfosMap{};  // Save all the feature information
  map<FeatureType, float> CombineWeightsMap{};  // Normalized feature coefficients for all the features
  map<FeatureType, PointCloud<PointXYZRGB>::Ptr> ColoredCloudMap{};  // Colored cloud for all the features for visualization

public:
  FeatureAnalysis(const PointCloud<PointXYZ>::Ptr& inputCloud, const AnalyzeArgs& args = AnalyzeArgs()) :
    InputCloud(inputCloud),
    ThreadNum(args.ThreadNum),
    Mode(args.Mode),
    NormalKSearch(args.NormalKSearch),
    SpacingNeighborNum(args.SpacingNeighborNum),
    VariationDiffNeighborNum(args.VariationDiffNeighborNum),
    NormalDiffNeighborNum(args.NormalDiffNeighborNum),
    CurvatureNeighborsNum(args.CurvatureNeighborNum),
    ProjectionNeighborsNum(args.ProjectionNeighborNum),
    Coefficient(args.Coefficient) {
    GenerateCoefficientWeights();
  }

  void GenerateCoefficientWeights() {
    if (Mode == AnalyzeMode::SpacingOnly) {
      for (auto& [featureType, weight] : CombineWeightsMap) {
        weight = 0;
      }

      CombineWeightsMap[FeatureType::SquaredSpacing] = 1;
      return;
    }

    CombineWeightsMap.clear();
    double weightSum = 0;

    if (Coefficient.SquaredSpacing > Bias) {
      weightSum += Coefficient.SquaredSpacing;
      CombineWeightsMap[FeatureType::SquaredSpacing] = Coefficient.SquaredSpacing;
    }

    if (Coefficient.SurfaceVariation > Bias) {
      weightSum += Coefficient.SurfaceVariation;
      CombineWeightsMap[FeatureType::SurfaceVariation] = Coefficient.SurfaceVariation;
    }

    if (Coefficient.VariationDifference > Bias) {
      weightSum += Coefficient.VariationDifference;
      CombineWeightsMap[FeatureType::VariationDifference] = Coefficient.VariationDifference;
    }

    if (Coefficient.NormalDifference > Bias) {
      weightSum += Coefficient.NormalDifference;
      CombineWeightsMap[FeatureType::NormalDifference] = Coefficient.NormalDifference;
    }

    if (Coefficient.MeanCurvature > Bias) {
      weightSum += Coefficient.MeanCurvature;
      CombineWeightsMap[FeatureType::MeanCurvature] = Coefficient.MeanCurvature;
    }

    if (Coefficient.SqrtGaussCurvature > Bias) {
      weightSum += Coefficient.SqrtGaussCurvature;
      CombineWeightsMap[FeatureType::SqrtGaussCurvature] = Coefficient.SqrtGaussCurvature;
    }

    if (Coefficient.ProjectionDistance > Bias) {
      weightSum += Coefficient.ProjectionDistance;
      CombineWeightsMap[FeatureType::ProjectionDistance] = Coefficient.ProjectionDistance;
    }

    if (weightSum <= 0) {
      throw std::runtime_error("The sum of the weights must be greater than 0.");
    }

    for (auto& [featureType, weight] : CombineWeightsMap) {
      weight /= weightSum;
    }
  }

  // For C# UI interop
  vector<FeatureType> GetHasDataFeatureTypes() {
    vector<FeatureType> hasDataFeatureTypes{};
    for (const auto& [featureType, featureInfo] : FeatureInfosMap) {
      if (featureInfo == nullptr) {
        continue;
      }

      hasDataFeatureTypes.push_back(featureType);
    }

    return hasDataFeatureTypes;
  }

  void ClearInfo(const FeatureType featureType) {
    if (FeatureInfosMap[featureType] != nullptr) {
      NeedUpdateFeatureInfo.push_back(featureType);
    }

    FeatureInfosMap[featureType] = nullptr;
    ColoredCloudMap[featureType] = nullptr;
  }

  vector<FeatureType> NeedUpdateFeatureInfo{};

  void UpdateAllArgs(const AnalyzeArgs& args) {
    NeedUpdateFeatureInfo.clear();
    ThreadNum = args.ThreadNum;

    bool b1 = UpdateMode(args.Mode);
    bool b2 = UpdateNormalKSearch(args.NormalKSearch);
    bool b3 = UpdateSpacingNeighborNum(args.SpacingNeighborNum);
    bool b4 = UpdateVariationDiffNeighborNum(args.VariationDiffNeighborNum);
    bool b5 = UpdateNormalDiffNeighborNum(args.NormalDiffNeighborNum);
    bool b6 = UpdateCurvatureNeighborNum(args.CurvatureNeighborNum);
    bool b7 = UpdateProjectionNeighborNum(args.ProjectionNeighborNum);
    bool b8 = UpdateCoefficient(args.Coefficient);

    if (b1 || b2 || b3 || b4 || b5 || b6 || b7 || b8) {
      ClearInfo(FeatureType::FinalFusion);
      ClearInfo(FeatureType::FinalPuredFusion);
    }
  }

private:
  // Some of the functions below are used for updating information, so they are not needed in automated processes
  bool UpdateMode(const AnalyzeMode mode) {
    if (Mode == mode || mode == AnalyzeMode::None) {
      return false;
    }

    Mode = mode;
    return true;
  }


  bool UpdateNormalKSearch(const int normalKSearch) {
    if (NormalKSearch == normalKSearch) {
      return false;
    }

    NormalKSearch = normalKSearch;
    // all info will be recalculated
    CloudNormals = nullptr;
    CloudPrincipalCurvatures = nullptr;
    ClearInfo(FeatureType::SquaredSpacing);
    ClearInfo(FeatureType::SurfaceVariation);
    ClearInfo(FeatureType::VariationDifference);
    ClearInfo(FeatureType::NormalDifference);
    ClearInfo(FeatureType::MeanCurvature);
    ClearInfo(FeatureType::SqrtGaussCurvature);
    ClearInfo(FeatureType::ProjectionDistance);
    CalcNeighbors();
    return true;
  }

  bool UpdateSpacingNeighborNum(const int intervalNeighborsNum) {
    if (SpacingNeighborNum == intervalNeighborsNum) {
      return false;
    }

    SpacingNeighborNum = intervalNeighborsNum;
    ClearInfo(FeatureType::SquaredSpacing);
    CalcNeighbors();
    return true;
  }

  bool UpdateVariationDiffNeighborNum(const int differNeighborsNum) {
    if (VariationDiffNeighborNum == differNeighborsNum) {
      return false;
    }

    VariationDiffNeighborNum = differNeighborsNum;
    ClearInfo(FeatureType::VariationDifference);
    CalcNeighbors();
    return true;
  }

  bool UpdateNormalDiffNeighborNum(const int normalNeighborsNum) {
    if (NormalDiffNeighborNum == normalNeighborsNum) {
      return false;
    }

    NormalDiffNeighborNum = normalNeighborsNum;
    ClearInfo(FeatureType::NormalDifference);
    CalcNeighbors();
    return true;
  }

  bool UpdateCurvatureNeighborNum(const int curvatureNeighborsNum) {
    if (CurvatureNeighborsNum == curvatureNeighborsNum) {
      return false;
    }

    CurvatureNeighborsNum = curvatureNeighborsNum;
    ClearInfo(FeatureType::MeanCurvature);
    ClearInfo(FeatureType::SqrtGaussCurvature);
    CalcNeighbors();
    return true;
  }

  bool UpdateProjectionNeighborNum(const int projectionNeighborsNum) {
    if (ProjectionNeighborsNum == projectionNeighborsNum) {
      return false;
    }

    ProjectionNeighborsNum = projectionNeighborsNum;
    ClearInfo(FeatureType::ProjectionDistance);
    CalcNeighbors();
    return true;
  }

  bool UpdateCoefficient(const FusionCoefficient& coefficient) {
    if (Coefficient == coefficient) {
      return false;
    }

    Coefficient = coefficient;
    GenerateCoefficientWeights();

    return true;
  }

  int GetMaxNeighborsNum() const {
    int maxK = 0;
    if (Mode == AnalyzeMode::SpacingOnly) {
      maxK = SpacingNeighborNum;
      return maxK;
    }

    if (Coefficient.SquaredSpacing > 0) {
      maxK = max(maxK, SpacingNeighborNum);
    }

    if (Coefficient.SurfaceVariation > 0 || Coefficient.VariationDifference > 0 || Coefficient.NormalDifference > 0 || Coefficient.MeanCurvature > 0 || Coefficient.SqrtGaussCurvature > 0 || Coefficient.ProjectionDistance > 0) {
      maxK = max(maxK, NormalKSearch);
    }

    if (Coefficient.VariationDifference > 0) {
      maxK = max(maxK, VariationDiffNeighborNum);
    }

    if (Coefficient.NormalDifference > 0) {
      maxK = max(maxK, NormalDiffNeighborNum);
    }

    if (Coefficient.MeanCurvature > 0) {
      maxK = max(maxK, CurvatureNeighborsNum);
    }

    if (Coefficient.SqrtGaussCurvature > 0) {
      maxK = max(maxK, CurvatureNeighborsNum);
    }

    if (Coefficient.ProjectionDistance > 0) {
      maxK = max(maxK, ProjectionNeighborsNum);
    }

    return maxK;
  }

  public:
  void CalcNeighbors() {
    if (Mode == AnalyzeMode::None) {
      return;
    }

    int maxK = GetMaxNeighborsNum();
    if (maxK == MaxNeighborsNum) {
      return;
    }

    MaxNeighborsNum = maxK;
    int cloudSize = InputCloud->size();

    NeighborsIndices = std::make_shared<std::vector<std::vector<int>>>(cloudSize);
    NeighborsSqrDists = std::make_shared<std::vector<std::vector<float>>>(cloudSize);

    KdTree.reset(new search::KdTree<PointXYZ>());
    KdTree->setInputCloud(InputCloud);

#pragma omp parallel for \
  default(none) \
  num_threads(ThreadNum) //\shared(KdTree, NeighborsIndices, NeighborsSqrDists)
    for (int idx = 0; idx < cloudSize; ++idx) {
      KdTree->nearestKSearch(idx, MaxNeighborsNum, (*NeighborsIndices)[idx], (*NeighborsSqrDists)[idx]);
    }
  }

public:
  void CalcFeature(const FeatureType featureType) {
    switch (featureType) {
    case FeatureType::SquaredSpacing:
      CalcSquaredSpacings();
      break;
    case FeatureType::SurfaceVariation:
      CalcSurfaceVariations();
      break;
    case FeatureType::VariationDifference:
      CalcVariationDifferences();
      break;
    case FeatureType::NormalDifference:
      CalcNormalDifferences();
      break;
    case FeatureType::MeanCurvature:
      CalcMeanCurvatures();
      break;
    case FeatureType::SqrtGaussCurvature:
      CalcSqrtGaussCurvatures();
      break;
    case FeatureType::ProjectionDistance:
      CalcProjectionDistances();
      break;
    case FeatureType::FinalFusion:
      CalcFinalFusions();
      break;
    case FeatureType::FinalPuredFusion:
      CalcFinalPuredFusion();
      break;
    }
  }

  // Base info, if no point normals, other info can not be calculated
  void CalcPointNormals() {
    if (CloudNormals != nullptr) {
      return;
    }

    // Estimate normals and use the pre-calculated neighbors
    NormalEstimationTool = NormalEstimationSaveNeighborsOMP<PointXYZ, Normal>();
    NormalEstimationTool.setInputCloud(InputCloud);
    NormalEstimationTool.setNumberOfThreads(ThreadNum);
    KdTree.reset(new search::KdTree<PointXYZ>());
    NormalEstimationTool.setSearchMethod(KdTree);
    NormalEstimationTool.setKSearch(NormalKSearch);
    NormalEstimationTool.setAllNeighborsPtr(NeighborsIndices);
    NormalEstimationTool.setAllSqrDistancesPtr(NeighborsSqrDists);
    CloudNormals.reset(new PointCloud<Normal>);
    NormalEstimationTool.compute(*CloudNormals);
  }

  void CalcSurfaceVariations() {
    if (FeatureInfosMap[FeatureType::SurfaceVariation] != nullptr) {
      return;
    }

    FeatureInfosMap[FeatureType::SurfaceVariation] = std::make_shared<FeatureInfo>();
    CalcPointNormals();
    shared_ptr<FeatureInfo> info = FeatureInfosMap[FeatureType::SurfaceVariation];

    info->Values.resize(CloudNormals->size());
    ranges::transform(CloudNormals->points, info->Values.begin(),
      [](const pcl::Normal& normal) {
        return normal.curvature;
      });

    info->CalcMinMaxValue(true);
  }

  void CalcVariationDifferences() {
    if (FeatureInfosMap[FeatureType::VariationDifference] != nullptr) {
      return;
    }

    FeatureInfosMap[FeatureType::VariationDifference] = std::make_shared<FeatureInfo>();
    CalcPointNormals();
    shared_ptr<FeatureInfo> info = FeatureInfosMap[FeatureType::VariationDifference];

    info->Values.resize(CloudNormals->size());
    for (int i = 0; i < CloudNormals->size(); i++) {
      const float currentVariation = CloudNormals->points[i].curvature;
      float differCurSum = 0;
      for (int j = 1; j < VariationDiffNeighborNum; j++) {
        differCurSum += abs(currentVariation - CloudNormals->points[(*NeighborsIndices)[i][j]].curvature);
      }
      info->Values[i] = differCurSum / (VariationDiffNeighborNum - 1);
    }

    info->CalcMinMaxValue(true);
  }

  void CalcNormalDifferences() {
    if (FeatureInfosMap[FeatureType::NormalDifference] != nullptr) {
      return;
    }

    FeatureInfosMap[FeatureType::NormalDifference] = std::make_shared<FeatureInfo>();
    CalcPointNormals();
    shared_ptr<FeatureInfo> info = FeatureInfosMap[FeatureType::NormalDifference];

    info->Values.resize(CloudNormals->size());
    for (int i = 0; i < CloudNormals->size(); i++) {
      const Normal& currentNormal = CloudNormals->points[i];
      float normalDiffSum = 0;
      for (int j = 1; j < NormalDiffNeighborNum; j++) {
        const Normal& neighborNormal = CloudNormals->points[(*NeighborsIndices)[i][j]];
        // 1- nT * n, use abs because sometimes the normal may be reversed
        normalDiffSum += 1 - abs(currentNormal.getNormalVector3fMap().dot(neighborNormal.getNormalVector3fMap()));
      }

      // Avoid floating point calculation errors
      info->Values[i] = max(normalDiffSum / (NormalDiffNeighborNum - 1), 0.0f);
    }

    info->CalcMinMaxValue(true);
  }


  void CalcSquaredSpacings() {
    if (FeatureInfosMap[FeatureType::SquaredSpacing] != nullptr) {
      return;
    }

    FeatureInfosMap[FeatureType::SquaredSpacing] = std::make_shared<FeatureInfo>();

    shared_ptr<FeatureInfo> info = FeatureInfosMap[FeatureType::SquaredSpacing];
    info->Values.resize(InputCloud->size());

    for (int i = 0; i < InputCloud->size(); ++i) {
      float sum = std::accumulate((*NeighborsSqrDists)[i].begin() + 1, (*NeighborsSqrDists)[i].begin() + SpacingNeighborNum, 0.0f);
      info->Values[i] = sum / (SpacingNeighborNum - 1);

      //// Test: use square average
      //float sum = 0;
      //for (int j = 1; j < SpacingNeighborNum; ++j) {
      //  sum += sqrtf((*NeighborsSqrDists)[i][j]);
      //}
      //info->Values[i] = powf(sum / (SpacingNeighborNum - 1), 2);
    }

    info->CalcMinMaxValue();
    //// Calculate the avg for reference
    //float sum = std::accumulate(squareIntervalInfo->Values.begin(), squareIntervalInfo->Values.end(), 0.0f);
    //float mean = sum / squareIntervalInfo->Values.size();
  }

  void CalcPrincipalCurvatures() {
    if (CloudPrincipalCurvatures != nullptr) {
      return;
    }

    CloudPrincipalCurvatures.reset(new PointCloud<PrincipalCurvatures>);
    PrincipalCurvaturesEstimationTool = PrincipalCurvaturesEstimation<PointXYZ, Normal, PrincipalCurvatures>();
    PrincipalCurvaturesEstimationTool.setInputCloud(InputCloud);
    CalcPointNormals();
    PrincipalCurvaturesEstimationTool.setInputNormals(CloudNormals);
    PrincipalCurvaturesEstimationTool.setSearchMethod(KdTree);
    PrincipalCurvaturesEstimationTool.setKSearch(CurvatureNeighborsNum);
    PrincipalCurvaturesEstimationTool.compute(*CloudPrincipalCurvatures);
  }

  void CalcMeanCurvatures() {
    if (FeatureInfosMap[FeatureType::MeanCurvature] != nullptr) {
      return;
    }

    FeatureInfosMap[FeatureType::MeanCurvature] = std::make_shared<FeatureInfo>();

    CalcPrincipalCurvatures();
    shared_ptr<FeatureInfo> info = FeatureInfosMap[FeatureType::MeanCurvature];

    info->Values.resize(CloudPrincipalCurvatures->size());
    ranges::transform(CloudPrincipalCurvatures->points, info->Values.begin(),
      [](const pcl::PrincipalCurvatures& pc) {
        return (abs(pc.pc1) + abs(pc.pc2)) / 2;
      });

    info->CalcMinMaxValue(true);
  }

  void CalcSqrtGaussCurvatures() {
    if (FeatureInfosMap[FeatureType::SqrtGaussCurvature] != nullptr) {
      return;
    }

    FeatureInfosMap[FeatureType::SqrtGaussCurvature] = std::make_shared<FeatureInfo>();
    CalcPrincipalCurvatures();
    shared_ptr<FeatureInfo> info = FeatureInfosMap[FeatureType::SqrtGaussCurvature];

    info->Values.resize(CloudPrincipalCurvatures->size());
    ranges::transform(CloudPrincipalCurvatures->points, info->Values.begin(),
      [](const pcl::PrincipalCurvatures& pc) {
        return sqrtf(abs(pc.pc1 * pc.pc2));
      });

    info->CalcMinMaxValue(true);
  }

  void CalcProjectionDistances() {
    if (FeatureInfosMap[FeatureType::ProjectionDistance] != nullptr) {
      return;
    }

    FeatureInfosMap[FeatureType::ProjectionDistance] = std::make_shared<FeatureInfo>();
    CalcPointNormals();
    shared_ptr<FeatureInfo> info = FeatureInfosMap[FeatureType::ProjectionDistance];

    info->Values.resize(CloudNormals->size());
    for (int i = 0; i < CloudNormals->size(); ++i) {
      const Normal& currentNormal = CloudNormals->points[i];
      float squareProjectionSum = 0;
      for (int j = 1; j < ProjectionNeighborsNum; ++j) {
        Vector3f currentPointToNeighborPoint = InputCloud->points[(*NeighborsIndices)[i][j]].getVector3fMap() - InputCloud->points[i].getVector3fMap();
        squareProjectionSum += fabsf(currentNormal.getNormalVector3fMap().dot(currentPointToNeighborPoint));
      }

      info->Values[i] = squareProjectionSum / (ProjectionNeighborsNum - 1);
    }

    info->CalcMinMaxValue(true);
  }

  void CalcFinalFusions() {
    if (Mode == AnalyzeMode::None) {
      return;
    }

    if (FeatureInfosMap[FeatureType::FinalFusion] != nullptr) {
      return;
    }

    FeatureInfosMap[FeatureType::FinalFusion] = std::make_shared<FeatureInfo>();
    shared_ptr<FeatureInfo> info = FeatureInfosMap[FeatureType::FinalFusion];
    info->Values.resize(InputCloud->size());

    for (auto& [featureType, weight] : CombineWeightsMap) {
      if (weight < Bias) {
        continue;
      }

      if (FeatureInfosMap[featureType] == nullptr) {
        CalcFeature(featureType);
      }

      for (int i = 0; i < InputCloud->size(); ++i) {
        float normalizedValue = FeatureInfosMap[featureType]->Values[i] / FeatureInfosMap[featureType]->MaxValue;
        info->Values[i] += weight * normalizedValue;
      }
    }

    info->CalcMinMaxValue();
  }

  void CalcFinalPuredFusion() {
    if (Mode == AnalyzeMode::None) {
      return;
    }

    if (Mode == AnalyzeMode::SpacingOnly) {
      if (FeatureInfosMap[FeatureType::FinalPuredFusion] == nullptr) {
        FeatureInfosMap[FeatureType::FinalPuredFusion] = std::make_shared<FeatureInfo>();
      }

      shared_ptr<FeatureInfo> info = FeatureInfosMap[FeatureType::FinalPuredFusion];
      info->Values.resize(InputCloud->size(), 1);
      info->MaxValue = 1;
      info->MinValue = 1;
      return;
    }

    if (FeatureInfosMap[FeatureType::FinalFusion] == nullptr) {
      CalcFeature(FeatureType::FinalFusion);
    }

    if (Mode == AnalyzeMode::AllButNotPured) {
      // Deprecated
      FeatureInfosMap[FeatureType::FinalPuredFusion] = FeatureInfosMap[FeatureType::FinalFusion];

    } else if (Mode == AnalyzeMode::AllFeatures) {
      if (FeatureInfosMap[FeatureType::FinalPuredFusion] == nullptr) {
        FeatureInfosMap[FeatureType::FinalPuredFusion] = std::make_shared<FeatureInfo>();
      }

      shared_ptr<FeatureInfo> info = FeatureInfosMap[FeatureType::FinalPuredFusion];
      info->Values.resize(InputCloud->size());

      if (FeatureInfosMap[FeatureType::SquaredSpacing] == nullptr) {
        CalcFeature(FeatureType::SquaredSpacing);
      }

      for (int i = 0; i < InputCloud->size(); ++i) {
        float normalizedSquare = FeatureInfosMap[FeatureType::SquaredSpacing]->Values[i] / FeatureInfosMap[FeatureType::SquaredSpacing]->MaxValue;
        info->Values[i] = FeatureInfosMap[FeatureType::FinalFusion]->Values[i] / normalizedSquare;
      }

      info->CalcMinMaxValue(true);

    } else {
      throw std::runtime_error("The mode is not supported.");
    }

  }

  void CalcFinalResults() {
    CalcNeighbors();
    CalcFinalFusions();
    CalcFinalPuredFusion();
  }

  void GenerateAllPointCloudRGB() {
    for (auto& [featureType, featureInfo] : FeatureInfosMap) {
      if (featureInfo != nullptr) {
        GeneratePointCloudRGB(featureType);
      }
    }
  }

  void GeneratePointCloudRGB(const FeatureType featureType) {
    if (FeatureInfosMap[featureType] == nullptr) {
      CalcFeature(featureType);
    }

    if (ColoredCloudMap[featureType] != nullptr) {
      return;
    }

    ColoredCloudMap[featureType].reset(new PointCloud<PointXYZRGB>);
    ColoredCloudMap[featureType]->resize(InputCloud->size());

    shared_ptr<FeatureInfo> featureInfo = FeatureInfosMap[featureType];

    // Get the 5% and 95% quantiles of featureInfo->values
    if ((featureInfo->MaxValue - featureInfo->MinValue) / featureInfo->MaxValue <= 1e-6) {
      for (size_t i = 0; i < InputCloud->points.size(); i++) {
        ColoredCloudMap[featureType]->points[i] = PointXYZRGB(InputCloud->points[i].x, InputCloud->points[i].y, InputCloud->points[i].z, 0, 255, 0);
      }
    } else {
      vector<float> copyValues = featureInfo->Values;
      std::sort(copyValues.begin(), copyValues.end());
      float refMin5Percent = copyValues[(int)(copyValues.size() * 0.05)];
      float refMax5Percent = copyValues[(int)(copyValues.size() * 0.95)];

      for (size_t i = 0; i < InputCloud->points.size(); i++) {
        PointXYZRGB pointRgb;
        pointRgb.x = InputCloud->points[i].x;
        pointRgb.y = InputCloud->points[i].y;
        pointRgb.z = InputCloud->points[i].z;

        //float normalizedValue = (featureInfo->Values[i] - featureInfo->MinValue) / (featureInfo->MaxValue - featureInfo->MinValue);
        float normalizedValue = (featureInfo->Values[i] - refMin5Percent) / (refMax5Percent - refMin5Percent);
        normalizedValue = std::clamp(normalizedValue, 0.0f, 1.0f);

        IntensityToRGB(normalizedValue, pointRgb.r, pointRgb.g, pointRgb.b);
        ColoredCloudMap[featureType]->points[i] = pointRgb;
      }
    }
  }

  // See https://www.particleincell.com/2014/colormap/
  static void IntensityToRGB(float intensity, uint8_t& r, uint8_t& g, uint8_t& b) {
    double a = (1 - intensity) / 0.25;
    uint8_t X = (uint8_t)floor(a);
    uint8_t Y = (uint8_t)floor(255 * (a - X));
    switch (X) {
    case 0:
      r = 255; g = Y; b = 0;
      break;
    case 1:
      r = 255 - Y; g = 255; b = 0;
      break;
    case 2:
      r = 0; g = 255; b = Y;
      break;
    case 3:
      r = 0; g = 255 - Y; b = 255;
      break;
    case 4:
      r = Y; g = 0; b = 255;
      break;
    case 5:
      r = 255; g = 0; b = 255;
      break;
    default:
      break;
    }
  }
};


