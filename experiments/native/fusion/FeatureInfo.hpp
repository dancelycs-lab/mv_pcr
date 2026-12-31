#pragma once

struct FeatureInfo {
  vector<float> Values;
  float MaxValue;
  float MinValue;

  FeatureInfo() : MaxValue(std::numeric_limits<float>::lowest()), MinValue(std::numeric_limits<float>::max()) {}

  void CalcMinMaxValue(bool checkValid = false) {
    if (checkValid) {
      MaxValue = std::numeric_limits<float>::lowest();
      MinValue = std::numeric_limits<float>::max();

      vector<int> nanIndices;
      vector<int> infIndices;
      for (int i = 0; i < Values.size(); i++) {
        if (std::isnan(Values[i])) {
          nanIndices.push_back(i);
        } else if (std::isinf(Values[i]))  {
          infIndices.push_back(i);
        } else {
          if (Values[i] > MaxValue)
            MaxValue = Values[i];
          if (Values[i] < MinValue)
            MinValue = Values[i];
        }
      }

      for (const int i : nanIndices) {
        Values[i] = MinValue;
      }

      for (const int i : infIndices) {
        Values[i] = MaxValue;
      }

    } else {
      auto [minPtr, maxPtr] = std::minmax_element(Values.begin(), Values.end());
      MinValue = *minPtr;
      MaxValue = *maxPtr;
    }
  }

  void NormalizeFeatureValues() {
    if (MaxValue != 1.0f) {
      CalcMinMaxValue();
    }

    ranges::transform(Values, Values.begin(),
      [this](const float val) {
        return val * 1.0f / MaxValue;
      });

    MinValue = MinValue * 1.0f / MaxValue;
    MaxValue = 1.0f;
  }

  // For interop
  void CopyValuesToPreAllocatedArray(float* values) {
    ranges::copy(Values, values);
  }

};
