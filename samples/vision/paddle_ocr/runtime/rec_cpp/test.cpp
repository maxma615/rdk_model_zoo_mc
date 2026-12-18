// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "rec.hpp"
#include <limits>
int main() {
  auto chw = rec::prepare(cv::Mat(49, 50, CV_8UC3, cv::Scalar(0, 255, 0)));
  if (chw.size() != 3 * rec::plane || chw[48] != -1 || chw[49] != 0 ||
      chw[rec::plane] != 1 || chw[2 * rec::plane] != -1) return 1;
  const int stride = rec::classes + 2;
  std::vector<float> values(rec::steps * stride);
  std::vector<std::string> vocab(rec::classes);
  vocab[1] = "字";
  vocab[2] = "!";
  for (int t : {0, 1, 3}) values[t * stride + 1] = 1;
  values[4 * stride + 2] = 1;
  values[rec::classes] = 99;
  if (rec::decode(values.data(), stride, vocab) != "字字!") return 2;
  values[0] = std::numeric_limits<float>::quiet_NaN();
  try { rec::decode(values.data(), stride, vocab); }
  catch (const std::runtime_error&) { return 0; }
  return 3;
}
