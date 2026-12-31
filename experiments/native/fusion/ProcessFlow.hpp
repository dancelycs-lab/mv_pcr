#pragma once

#include "DownSampling.hpp"
#include "FeatureAnalysis.hpp"
#include "Normalization.hpp"
#include "VoxelDivision.hpp"
#include "Simplification.hpp"
#include "FarthestPointSampling.hpp"
#include "InteropStructs.hpp"
#include "NumberFineTuning.hpp"

class ProcessFlow {
public:
  PointCloud<PointXYZ>::Ptr InputCloud;
  int TotalTargetNum;
  DownSamplingArgs DownSamplingArgs;
  NormalizationEnum NormalizationType;
  AnalyzeArgs AnalyzeArgs;

public:
  ProcessFlow(const PointCloud<PointXYZ>::Ptr& inputCloud, const AutoProcessArgs& args) :
    InputCloud(inputCloud),
    TotalTargetNum(args.TotalTargetNum),
    DownSamplingArgs(args.DownSamplingArgs),
    NormalizationType(args.NormalizationType),
    AnalyzeArgs(args.AnalyzeArgs) {
  }

  void Process(PointCloud<PointXYZ>::Ptr& outputCloud) const {
    // 1 Preprocessing
    // 1.1 Down sampling
    DownSampling downSampling(InputCloud, DownSamplingArgs);
    PointCloud<PointXYZ>::Ptr downsampledCloud(new PointCloud<PointXYZ>);
    downSampling.DownSamplingCloud(*downsampledCloud);

    // 1.2 Normalization
    Normalization normalization(downsampledCloud, NormalizationType);
    PointCloud<PointXYZ>::Ptr normalizedCloud(new PointCloud<PointXYZ>);
    normalization.NormalizeCloud(*normalizedCloud);

    // 2 Analysis
    // 2.1 Feature analysis
    shared_ptr<FeatureAnalysis> featureAnalysis = nullptr;
    if (AnalyzeArgs.Mode != AnalyzeMode::None) {
      featureAnalysis = std::make_shared<FeatureAnalysis>(normalizedCloud, AnalyzeArgs);
      featureAnalysis->CalcFinalResults();
    }

    // 2.2 Voxel division and calculate all the necessary information
    VoxelDivision division(normalizedCloud, normalization.FinalMinPt, normalization.FinalMaxPt, TotalTargetNum, featureAnalysis);
    division.DivideCloud();
    division.CalcActiveNeighbors();
    division.GroupVoxels();
    division.CalcTargetNum();  // determine the target number for each voxel, classified into simplification step

    // 3 Simplification
    // 3.1 Simplification
    Simplification simplification(division, featureAnalysis);
    //PointCloud<PointXYZ>::Ptr simplifiedCloud(new PointCloud<PointXYZ>);
    PointCloud<PointXYZ>::Ptr simplifiedCloud = nullptr;
    simplification.SimplifyCloud(simplifiedCloud, false);
    // 3.2 Accurate deletion
    NumberFineTuning fineTuning(division, simplification.VoxelFpsToolMapPtr);
    /*vector<int> indices = */fineTuning.AdjustCloud(outputCloud);

    //// For the calculation of SPR 
    //float referValue1 = 0;
    //if (featureAnalysis->FeatureInfosMap.find(FeatureType::NormalDifference) != featureAnalysis->FeatureInfosMap.end()) {
    //  vector<float> values1 = vector<float>(featureAnalysis->FeatureInfosMap[FeatureType::NormalDifference]->Values);
    //  //std::nth_element(values1.begin(), values1.begin() + (TotalTargetNum - 1), values1.end(), std::greater<float>());
    //  std::sort(values1.begin(), values1.end(), std::greater<float>());
    //  referValue1 = values1[TotalTargetNum - 1];
    //}

    //vector<float> values2 = vector<float>(featureAnalysis->FeatureInfosMap[FeatureType::FinalFusion]->Values);
    ////std::nth_element(values2.begin(), values2.begin() + (TotalTargetNum - 1), values2.end(), std::greater<float>());
    //std::sort(values2.begin(), values2.end(), std::greater<float>());

    //float referValue2 = values2[TotalTargetNum - 1];
    //int count = 0;
    //for (int index : indices) {
    //  if ((featureAnalysis->FeatureInfosMap.find(FeatureType::NormalDifference) != featureAnalysis->FeatureInfosMap.end() && featureAnalysis->FeatureInfosMap[FeatureType::NormalDifference]->Values[index] >= referValue1 )||
    //    featureAnalysis->FeatureInfosMap[FeatureType::FinalFusion]->Values[index] >= referValue2) {
    //    count++;
    //  }
    //}
    //float rate = (float)count / indices.size();
    //cout << "count: " << count << ", total: " << indices.size() << ", rate" << rate << endl;
    //logger->WriteThenSep(rate);
  }

};
