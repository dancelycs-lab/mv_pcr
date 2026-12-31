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

#include <pcl/features/normal_3d.h>

// Modified from PCL 1.12, save neighbors indices and squared distances
namespace pcl {
  template <typename PointInT, typename PointOutT>
  class NormalEstimationSaveNeighbors : public NormalEstimation<PointInT, PointOutT> {
  public:
    using Ptr = shared_ptr<NormalEstimationSaveNeighbors<PointInT, PointOutT> >;
    using ConstPtr = shared_ptr<const NormalEstimationSaveNeighbors<PointInT, PointOutT> >;
    using NormalEstimation<PointInT, PointOutT>::feature_name_;
    using NormalEstimation<PointInT, PointOutT>::getClassName;
    using NormalEstimation<PointInT, PointOutT>::indices_;
    using NormalEstimation<PointInT, PointOutT>::input_;
    using NormalEstimation<PointInT, PointOutT>::k_;
    using NormalEstimation<PointInT, PointOutT>::vpx_;
    using NormalEstimation<PointInT, PointOutT>::vpy_;
    using NormalEstimation<PointInT, PointOutT>::vpz_;
    using NormalEstimation<PointInT, PointOutT>::search_parameter_;
    using NormalEstimation<PointInT, PointOutT>::surface_;
    using NormalEstimation<PointInT, PointOutT>::getViewPoint;
    using NormalEstimation<PointInT, PointOutT>::computePointNormal;

    using PointCloudOut = typename NormalEstimation<PointInT, PointOutT>::PointCloudOut;

  public:
    NormalEstimationSaveNeighbors() {
      feature_name_ = "NormalEstimationSaveNeighbors";
    }

    const std::vector<int>& getNeighbors(int index) const {
      if (neighbors_indices_ == nullptr || index < 0 || index >= neighbors_indices_->size()) {
        throw std::out_of_range("Index out of range");
      }

      return (*neighbors_indices_)[index];
    }

    const std::vector<float>& getSqrDistances(int index) const {
      if (neighbors_sqr_dists_ == nullptr || index < 0 || index >= neighbors_sqr_dists_->size()) {
        throw std::out_of_range("Index out of range");
      }

      return (*neighbors_sqr_dists_)[index];
    }

    void setAllNeighborsPtr(const std::shared_ptr<std::vector<std::vector<int>>>& neighbors_indices) {
      neighbors_indices_ = neighbors_indices;
    }

    void setAllSqrDistancesPtr(const std::shared_ptr<std::vector<std::vector<float>>>& neighbors_sqr_dists) {
      neighbors_sqr_dists_ = neighbors_sqr_dists;
    }

    std::shared_ptr<std::vector<std::vector<int>>> getAllNeighborsPtr() const {
      return neighbors_indices_;
    }

    std::shared_ptr<std::vector<std::vector<float>>> getAllSqrDistancesPtr() const {
      return neighbors_sqr_dists_;
    }

  protected:
    std::shared_ptr<std::vector<std::vector<int>>> neighbors_indices_ = nullptr;
    std::shared_ptr<std::vector<std::vector<float>>> neighbors_sqr_dists_ = nullptr;

    bool checkInput() {
      if (k_ == 0) {
        PCL_ERROR("This mode only support k nearest search");
        return false;
      }

      return true;
    }

  private:
    void computeFeature(PointCloudOut& output) override {
      if (!checkInput()) {
        return;
      }

      if (neighbors_indices_ != nullptr && neighbors_sqr_dists_ != nullptr) {
        output.is_dense = true;

        if (input_->is_dense) {
          for (std::size_t idx = 0; idx < indices_->size(); ++idx) {
            std::vector<int> k_indices = std::vector<int>((*neighbors_indices_)[idx].begin(), (*neighbors_indices_)[idx].begin() + k_);
            if (!computePointNormal(*surface_, k_indices, output[idx].normal[0], output[idx].normal[1], output[idx].normal[2], output[idx].curvature)) {
              output[idx].normal[0] = output[idx].normal[1] = output[idx].normal[2] = output[idx].curvature = std::numeric_limits<float>::quiet_NaN();
              output.is_dense = false;
              continue;
            }

            flipNormalTowardsViewpoint((*input_)[(*indices_)[idx]], vpx_, vpy_, vpz_,
              output[idx].normal[0], output[idx].normal[1], output[idx].normal[2]);

          }
        } else {
          // Iterating over the entire index vector
          for (std::size_t idx = 0; idx < indices_->size(); ++idx) {
            std::vector<int> k_indices = std::vector<int>((*neighbors_indices_)[idx].begin(), (*neighbors_indices_)[idx].begin() + k_);
            if (!isFinite((*input_)[(*indices_)[idx]]) ||
              !computePointNormal(*surface_, k_indices, output[idx].normal[0], output[idx].normal[1], output[idx].normal[2], output[idx].curvature)) {
              output[idx].normal[0] = output[idx].normal[1] = output[idx].normal[2] = output[idx].curvature = std::numeric_limits<float>::quiet_NaN();

              output.is_dense = false;
              continue;
            }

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

        if (input_->is_dense) {
          for (std::size_t idx = 0; idx < indices_->size(); ++idx) {
            bool is_search_success = this->searchForNeighbors((*indices_)[idx], search_parameter_, nn_indices, nn_dists) != 0;
            bool is_normal_success = computePointNormal(*surface_, nn_indices, output[idx].normal[0], output[idx].normal[1], output[idx].normal[2], output[idx].curvature);

            (*neighbors_indices_)[idx] = nn_indices;
            (*neighbors_sqr_dists_)[idx] = nn_dists;

            if (!is_search_success || !is_normal_success) {
              output[idx].normal[0] = output[idx].normal[1] = output[idx].normal[2] = output[idx].curvature = std::numeric_limits<float>::quiet_NaN();

              output.is_dense = false;
              continue;
            }

            flipNormalTowardsViewpoint((*input_)[(*indices_)[idx]], vpx_, vpy_, vpz_,
              output[idx].normal[0], output[idx].normal[1], output[idx].normal[2]);

          }
        } else {
          // Iterating over the entire index vector
          for (std::size_t idx = 0; idx < indices_->size(); ++idx) {
            bool is_search_success = this->searchForNeighbors((*indices_)[idx], search_parameter_, nn_indices, nn_dists) != 0;
            bool is_normal_success = computePointNormal(*surface_, nn_indices, output[idx].normal[0], output[idx].normal[1], output[idx].normal[2], output[idx].curvature);

            (*neighbors_indices_)[idx] = nn_indices;
            (*neighbors_sqr_dists_)[idx] = nn_dists;

            if (!isFinite((*input_)[(*indices_)[idx]]) ||
              !is_search_success || !is_normal_success) {
              output[idx].normal[0] = output[idx].normal[1] = output[idx].normal[2] = output[idx].curvature = std::numeric_limits<float>::quiet_NaN();

              output.is_dense = false;
              continue;
            }

            flipNormalTowardsViewpoint((*input_)[(*indices_)[idx]], vpx_, vpy_, vpz_,
              output[idx].normal[0], output[idx].normal[1], output[idx].normal[2]);

          }
        }
      }


    }
  };
}
