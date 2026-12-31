#pragma once
#include "InteropStructs.hpp"

class DownSampling {
public:
  PointCloud<PointXYZ>::Ptr InputCloud = nullptr;
  DownsamplingEnum DownSamplingType;
  float UnitSize;
  int SampleNum;

public:
  DownSampling(const PointCloud<PointXYZ>::Ptr& inputCloud, const DownSamplingArgs& args = DownSamplingArgs()) :
    InputCloud(inputCloud),
    DownSamplingType(args.DownsamplingType),
    UnitSize(args.UnitSize),
    SampleNum(args.SampleNum)
  {
  }

  void DownSamplingCloud(PointCloud<PointXYZ>& outputCloud) const {
    switch (DownSamplingType) {
    case DownsamplingEnum::None:
    {
      outputCloud = *InputCloud;
      break;
    }
    case DownsamplingEnum::VoxelGrid:
    {
      VoxelGrid<PointXYZ> voxelGrid;
      voxelGrid.setInputCloud(InputCloud);
      voxelGrid.setLeafSize(UnitSize, UnitSize, UnitSize);
      voxelGrid.filter(outputCloud);
      break;
    }
    case DownsamplingEnum::RandomSample:
    {
      RandomSample<PointXYZ> randomSample;
      randomSample.setInputCloud(InputCloud);
      randomSample.setSeed(0);
      randomSample.setSample(SampleNum);
      randomSample.filter(outputCloud);
      break;
    }
    case DownsamplingEnum::UniformSampling:
    {
      UniformSampling<PointXYZ> uniformSampling;
      uniformSampling.setInputCloud(InputCloud);
      uniformSampling.setRadiusSearch(UnitSize);
      uniformSampling.filter(outputCloud);
      break;
    }
    case DownsamplingEnum::ApproximateVoxelGrid:
    {
      ApproximateVoxelGrid<PointXYZ> approximateVoxel;
      approximateVoxel.setInputCloud(InputCloud);
      approximateVoxel.setLeafSize(UnitSize, UnitSize, UnitSize);
      approximateVoxel.filter(outputCloud);
      break;
    }
    case DownsamplingEnum::GridMinimum:
    {
      GridMinimum<PointXYZ> gridMinimum(UnitSize);
      gridMinimum.setInputCloud(InputCloud);
      gridMinimum.filter(outputCloud);
      break;
    }
    }
  }
};
