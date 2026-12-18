// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace rec {
constexpr int classes = 18710;
constexpr int steps = 40;
constexpr int plane = 48 * 320;

inline std::vector<float> prepare(const cv::Mat& bgr) {
  if (bgr.empty() || bgr.type() != CV_8UC3)
    throw std::invalid_argument("Expected a BGR word crop");
  const int width = static_cast<int>(std::min(320., std::ceil(48. * bgr.cols / bgr.rows)));
  cv::Mat image;
  cv::resize(bgr, image, cv::Size(width, 48));
  std::vector<float> chw(3 * plane, 0.f);
  for (int y = 0; y < 48; ++y)
    for (int x = 0; x < width; ++x)
      for (int c = 0; c < 3; ++c)
        chw[c * plane + y * 320 + x] = (image.at<cv::Vec3b>(y, x)[c] / 255.f - .5f) / .5f;
  return chw;
}

inline std::string decode(const float* data, size_t row, const std::vector<std::string>& tokens) {
  if (!data || tokens.size() != classes || row < classes)
    throw std::invalid_argument("Invalid CTC vocabulary or row stride");
  int previous = 0;
  std::string text;
  for (int t = 0; t < steps; ++t) {
    const float* scores = data + row * t;
    int best = 0;
    for (int k = 0; k < classes; ++k) {
      if (!std::isfinite(scores[k])) throw std::runtime_error("Nonfinite CTC score");
      if (scores[k] > scores[best]) best = k;
    }
    if (best && best != previous) text += tokens[best];
    previous = best;
  }
  return text;
}
}  // namespace rec
