#pragma once

struct VoxelInfo {
  // Basic Information
  bool IsActive;                       // Indicates if there are points inside the voxel
  int XIndex, YIndex, ZIndex;          // Indices along the x, y, and z axes
  int GroupId;                         // The group ID this voxel belongs to (see Section 2.3.5)
  vector<int> OriginalIndices;         // Global indices of points contained in the voxel
  PointXYZ MinPoint, MaxPoint;         // Diagonal points defining the voxel's bounds          
  PointXYZ CenterPoint;                // Center point of the voxel
  vector<VoxelInfo*> ActiveNeighbors;  // Set of active neighboring voxels

  // For FW-VFPS
  float NumberWeightSum;               // Weight used to determine the target number of points (see Section 2.3.3)
  float IdealTargetNumber;             // Theoretical target number of points for this voxel
  int ActualTargetNumber;              // Actual number of points retained in this voxel
  vector<int> ConstraintIndices;       // Indices of constraint points (see Section 2.4.1)

  // For point number adjustment
  vector<float> SavedMaxDistances;     // Array of distances in FPS (see Section 2.4.3)

  // Final results
  vector<int> SimplifiedIndices;       // Final global indices after simplification
};


using VoxelInfoGrid = vector<vector<vector<VoxelInfo>>>;
using VoxelInfoGridPtr = shared_ptr<VoxelInfoGrid>;

