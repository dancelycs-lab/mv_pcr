/*
 * Software License Agreement (BSD License)
 *
 *  Point Cloud Library (PCL) - www.pointclouds.org
 *  Copyright (c) 2010-2011, Willow Garage, Inc.
 *  Copyright (c) 2012-, Open Perception, Inc.
 *
 *  All rights reserved.
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions
 *  are met:
 *
 *   * Redistributions of source code must retain the above copyright
 *     notice, this list of conditions and the following disclaimer.
 *   * Redistributions in binary form must reproduce the above
 *     copyright notice, this list of conditions and the following
 *     disclaimer in the documentation and/or other materials provided
 *     with the distribution.
 *   * Neither the name of the copyright holder(s) nor the names of its
 *     contributors may be used to endorse or promote products derived
 *     from this software without specific prior written permission.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 *  "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 *  LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 *  FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 *  COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 *  INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 *  BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 *  LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 *  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 *  LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
 *  ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *  POSSIBILITY OF SUCH DAMAGE.
 *
 * $Id$
 *
 */

#pragma once

#include "NormalEstimationSaveNeighbors.hpp"

// Modified from PCL 1.12, save neighbors indices and squared distances
namespace pcl {
  // To avoid unexpected issues, multi inheritance was not used, i.e. NormalEstimationSaveNeighborsOMP is not derived from NormalEstimationSaveNeighbors and NormalEstimationOMP two classes
  template <typename PointInT, typename PointOutT>
  class NormalEstimationSaveNeighborsOMP : public NormalEstimationSaveNeighbors<PointInT, PointOutT> {
  public:
    using Ptr = shared_ptr<NormalEstimationSaveNeighborsOMP<PointInT, PointOutT> >;
    using ConstPtr = shared_ptr<const NormalEstimationSaveNeighborsOMP<PointInT, PointOutT> >;
    using NormalEstimationSaveNeighbors<PointInT, PointOutT>::feature_name_;
    using NormalEstimationSaveNeighbors<PointInT, PointOutT>::getClassName;
    using NormalEstimationSaveNeighbors<PointInT, PointOutT>::indices_;
    using NormalEstimationSaveNeighbors<PointInT, PointOutT>::input_;
    using NormalEstimationSaveNeighbors<PointInT, PointOutT>::k_;
    using NormalEstimationSaveNeighbors<PointInT, PointOutT>::vpx_;
    using NormalEstimationSaveNeighbors<PointInT, PointOutT>::vpy_;
    using NormalEstimationSaveNeighbors<PointInT, PointOutT>::vpz_;
    using NormalEstimationSaveNeighbors<PointInT, PointOutT>::search_parameter_;
    using NormalEstimationSaveNeighbors<PointInT, PointOutT>::surface_;
    using NormalEstimationSaveNeighbors<PointInT, PointOutT>::getViewPoint;
    using NormalEstimationSaveNeighbors<PointInT, PointOutT>::neighbors_indices_;
    using NormalEstimationSaveNeighbors<PointInT, PointOutT>::neighbors_sqr_dists_;
    using NormalEstimationSaveNeighbors<PointInT, PointOutT>::checkInput;

    using PointCloudOut = typename NormalEstimationSaveNeighbors<PointInT, PointOutT>::PointCloudOut;

  public:
    // the saved neighbors contain itself, our expected number of neighborhoods is 6, so the default value is 6+1=7
    NormalEstimationSaveNeighborsOMP(unsigned int nr_threads = 0) {
      feature_name_ = "NormalEstimationSaveNeighborsOMP";
      setNumberOfThreads(nr_threads);
    }

    void
      setNumberOfThreads(unsigned int nr_threads = 0) {
      if (nr_threads == 0)
#ifdef _OPENMP
        threads_ = omp_get_num_procs();
#else
        threads_ = 1;
#endif
      else
        threads_ = nr_threads;
    }

  protected:
    unsigned int threads_;

  private:
    void computeFeature(PointCloudOut& output) override {
      if (!checkInput()) {
        return;
      }

      if (neighbors_indices_ != nullptr) {
        output.is_dense = true;
        if (input_->is_dense) {
#pragma omp parallel for \
  default(none) \
  shared(output) \
  num_threads(threads_)
          // Iterating over the entire index vector
          for (std::ptrdiff_t idx = 0; idx < static_cast<std::ptrdiff_t> (indices_->size()); ++idx) {
            Eigen::Vector4f n;
            std::vector<int> k_indices = std::vector<int>((*neighbors_indices_)[idx].begin(), (*neighbors_indices_)[idx].begin() + k_);
            if (!computePointNormal(*surface_, k_indices, n, output[idx].curvature)) {
              output[idx].normal[0] = output[idx].normal[1] = output[idx].normal[2] = output[idx].curvature = std::numeric_limits<float>::quiet_NaN();

              output.is_dense = false;
              continue;
            }

            output[idx].normal_x = n[0];
            output[idx].normal_y = n[1];
            output[idx].normal_z = n[2];

            flipNormalTowardsViewpoint((*input_)[(*indices_)[idx]], vpx_, vpy_, vpz_,
              output[idx].normal[0], output[idx].normal[1], output[idx].normal[2]);

          }
        } else {
#pragma omp parallel for \
  default(none) \
  shared(output) \
  num_threads(threads_)
          // Iterating over the entire index vector
          for (std::ptrdiff_t idx = 0; idx < static_cast<std::ptrdiff_t> (indices_->size()); ++idx) {
            Eigen::Vector4f n;
            std::vector<int> k_indices = std::vector<int>((*neighbors_indices_)[idx].begin(), (*neighbors_indices_)[idx].begin() + k_);
            if (!isFinite((*input_)[(*indices_)[idx]]) ||
              !computePointNormal(*surface_, k_indices, n, output[idx].curvature)) {
              output[idx].normal[0] = output[idx].normal[1] = output[idx].normal[2] = output[idx].curvature = std::numeric_limits<float>::quiet_NaN();

              output.is_dense = false;
              continue;
            }

            output[idx].normal_x = n[0];
            output[idx].normal_y = n[1];
            output[idx].normal_z = n[2];

            flipNormalTowardsViewpoint((*input_)[(*indices_)[idx]], vpx_, vpy_, vpz_,
              output[idx].normal[0], output[idx].normal[1], output[idx].normal[2]);

          }
        }


      } else {
        neighbors_indices_ = std::make_shared<std::vector<std::vector<int>>>();
        neighbors_indices_->resize(indices_->size());

        neighbors_sqr_dists_ = std::make_shared<std::vector<std::vector<float>>>();
        neighbors_sqr_dists_->resize(indices_->size());

        pcl::Indices nn_indices(k_);
        std::vector<float> nn_dists(k_);

        output.is_dense = true;
        // Save a few cycles by not checking every point for NaN/Inf values if the cloud is set to dense
        if (input_->is_dense) {
#pragma omp parallel for \
  default(none) \
  shared(output) \
  firstprivate(nn_indices, nn_dists) \
  num_threads(threads_)
          // Iterating over the entire index vector
          for (std::ptrdiff_t idx = 0; idx < static_cast<std::ptrdiff_t> (indices_->size()); ++idx) {
            Eigen::Vector4f n;
            bool is_search_success = this->searchForNeighbors((*indices_)[idx], search_parameter_, nn_indices, nn_dists) != 0;
            bool is_normal_success = computePointNormal(*surface_, nn_indices, n, output[idx].curvature);

            (*neighbors_indices_)[idx] = nn_indices;
            (*neighbors_sqr_dists_)[idx] = nn_dists;

            if (!is_search_success || !is_normal_success) {
              output[idx].normal[0] = output[idx].normal[1] = output[idx].normal[2] = output[idx].curvature = std::numeric_limits<float>::quiet_NaN();

              output.is_dense = false;
              continue;
            }

            output[idx].normal_x = n[0];
            output[idx].normal_y = n[1];
            output[idx].normal_z = n[2];

            flipNormalTowardsViewpoint((*input_)[(*indices_)[idx]], vpx_, vpy_, vpz_,
              output[idx].normal[0], output[idx].normal[1], output[idx].normal[2]);

          }
        } else {
#pragma omp parallel for \
  default(none) \
  shared(output) \
  firstprivate(nn_indices, nn_dists) \
  num_threads(threads_)
          // Iterating over the entire index vector
          for (std::ptrdiff_t idx = 0; idx < static_cast<std::ptrdiff_t> (indices_->size()); ++idx) {
            Eigen::Vector4f n;
            bool is_search_success = this->searchForNeighbors((*indices_)[idx], search_parameter_, nn_indices, nn_dists) != 0;
            bool is_normal_success = computePointNormal(*surface_, nn_indices, n, output[idx].curvature);

            (*neighbors_indices_)[idx] = nn_indices;
            (*neighbors_sqr_dists_)[idx] = nn_dists;

            if (!isFinite((*input_)[(*indices_)[idx]]) ||
              !is_search_success || !is_normal_success) {
              output[idx].normal[0] = output[idx].normal[1] = output[idx].normal[2] = output[idx].curvature = std::numeric_limits<float>::quiet_NaN();

              output.is_dense = false;
              continue;
            }

            output[idx].normal_x = n[0];
            output[idx].normal_y = n[1];
            output[idx].normal_z = n[2];

            flipNormalTowardsViewpoint((*input_)[(*indices_)[idx]], vpx_, vpy_, vpz_,
              output[idx].normal[0], output[idx].normal[1], output[idx].normal[2]);

          }
        }
      }
      
    }
  };
}

