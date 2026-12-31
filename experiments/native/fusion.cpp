#include <fmt/core.h>
#include <iomanip>
#include "pch.h"
#include "Shared.hpp"
#include "ProcessFlow.hpp"
float globalCurrentLength=0;
unique_ptr<SharedStream> logger;
bool writeResult=false;

int main(int argc, char** argv){
  if(argc!=3)return 1;
  int k=std::stoi(argv[1]);
  if(k!=200 && k!=400 && k!=800 && k!=1600)return 2;
  PointCloud<PointXYZ>::Ptr original(new PointCloud<PointXYZ>);
  float v[3];
  for(int j=0;j<std::stoi(argv[2]);++j){
    if(!std::cin.read((char*)v,sizeof(v)))return 3;
    original->emplace_back(v[0],v[1],v[2]);
  }
  auto before=std::cout.rdbuf(std::cerr.rdbuf());
  // Simplification parameters
  DownSamplingArgs downSamplingArgs;
  downSamplingArgs.DownsamplingType = DownsamplingEnum::None;
  downSamplingArgs.UnitSize = 0.001f;
  downSamplingArgs.SampleNum = 50000;

  FusionCoefficient coefficient;
  coefficient.SquaredSpacing = 2;
  coefficient.SurfaceVariation = 6;
  coefficient.VariationDifference = 3;
  coefficient.NormalDifference = 0;
  coefficient.MeanCurvature = 0;
  coefficient.SqrtGaussCurvature = 0;
  coefficient.ProjectionDistance = 0;

  AnalyzeArgs analyzeArgs;
  analyzeArgs.Mode = AnalyzeMode::AllFeatures;
  const int pcThreads = omp_get_max_threads();
  analyzeArgs.ThreadNum = max(1, pcThreads / 2);
  analyzeArgs.NormalKSearch = 15;
  analyzeArgs.SpacingNeighborNum = 7;
  analyzeArgs.VariationDiffNeighborNum = 7;
  analyzeArgs.NormalDiffNeighborNum = 10;
  analyzeArgs.CurvatureNeighborNum = 10;
  analyzeArgs.ProjectionNeighborNum = 12;
  analyzeArgs.Coefficient = coefficient;

  AutoProcessArgs args;
  args.TotalTargetNum = k;
  args.DownSamplingArgs = downSamplingArgs;
  args.NormalizationType = NormalizationEnum::None;
  args.AnalyzeArgs = analyzeArgs;

  // Simplify the point cloud
  ProcessFlow processFlow(original, args);
  PointCloud<PointXYZ>::Ptr simplified(new PointCloud<PointXYZ>);

  processFlow.Process(simplified);
  std::cout.rdbuf(before);
  if(simplified->size()!=k){std::cerr<<"size "<<simplified->size()<<std::endl;return 4;}
  for(auto& p:*simplified) {
    v[0]=p.x; v[1]=p.y; v[2]=p.z;
    std::cout.write((char*)v,sizeof(v));
  }
  return 0;
}
