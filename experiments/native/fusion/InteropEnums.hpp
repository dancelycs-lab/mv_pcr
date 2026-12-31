#pragma once

enum class ProcessingStep {
  Initial,
  Downsample,
  Normalize,
  Analyze,
  Divide,
  Simplify,
  Final,
};

enum class DownsamplingEnum {
  None,
  // Below are the downsampling types from PCL
  VoxelGrid,  
  RandomSample,
  UniformSampling,
  ApproximateVoxelGrid,
  GridMinimum,
};

enum class NormalizationEnum {
  None,
  MinusHalfToHalf,  // Normalize to [-0.5, 0.5]
  MinusOneToOne,  // Normalize to [-1, 1]
};

enum class AnalyzeMode {
  None,  // Direct voxel FPS
  SpacingOnly, // Uniform voxel FPS, use squared spacing only
  AllFeatures,  // Feature-weighted voxel FPS
  AllButNotPured,  // Deprecated, for earlier test
};

enum class FeatureType {
  SquaredSpacing,
  SurfaceVariation, 
  VariationDifference,
  NormalDifference,
  MeanCurvature,
  SqrtGaussCurvature,
  ProjectionDistance,

  FinalFusion,
  FinalPuredFusion  // square of the fps weight
};

enum class OrientView {
  Top,
  Bottom,
  Front,
  Back,
  Left,
  Right,
  Axis1,  // Camera: 1, 1, 1
  Axis2,  // Camera: -1, 1, 1
};
