// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
// Raw S3D parity tool. KITTI geometry and metrics are evaluated separately.
#include "stereo.hpp"
#include "stereo_inputs.hpp"

#include <opencv2/imgcodecs.hpp>
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
  if (argc != 5) {
    std::cerr << "Usage: stereo_capture MODEL LEFT RIGHT OUTPUT.f32\n";
    return 2;
  }
  try {
    const auto pair = stereo::canvases(cv::imread(argv[2]), cv::imread(argv[3]));
    yolo::PackedModelOwner packed;
    const char *file = argv[1];
    const char **names = nullptr;
    int count = 0;
    hbDNNHandle_t model = nullptr;
    if (hbDNNInitializeFromFiles(&packed.handle, &file, 1) ||
        hbDNNGetModelNameList(&names, &count, packed.handle) || count != 1 ||
        !names || !names[0] || hbDNNGetModelHandle(&model, packed.handle, names[0]))
      throw std::runtime_error("Expected a single stereo model");
    yolo::StereoInputs inputs(model);
    if (inputs.width() != 1248 || inputs.height() != 384)
      throw std::runtime_error("Expected 1248x384 per view");
    yolo::TaskOutputs output;
    bool transpose = false;
    output.bind(model, 1, [&](const std::vector<yolo::OutputShape> &shapes) {
      const auto &s = shapes.at(0);
      transpose = s.h == 1 && s.w == 9828 && s.c == 84;
      if (!transpose && !(s.h == 84 && ((s.w == 9828 && s.c == 1) ||
                                        (s.w == 1 && s.c == 9828))))
        throw std::runtime_error("Unexpected S3D output shape");
    });
    output.allocate();
    cv::Mat planes[2];
    for (int i = 0; i < 2; ++i)
      cv::cvtColor(pair[i], planes[i], cv::COLOR_BGR2YUV_I420);
    if (!inputs.upload(planes[0].data, planes[1].data, planes[0].total()) ||
        yolo::infer_tensors_sync(output.tensors(), inputs.tensors(), inputs.count(), model))
      throw std::runtime_error("Stereo inference failed");
    auto raw = output.read();
    cv::Mat data(transpose ? 9828 : 84, transpose ? 84 : 9828, CV_32F, raw[0].data());
    cv::Mat canonical;
    if (transpose) cv::transpose(data, canonical);
    else canonical = data;
    std::ofstream stream;
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream.open(argv[4], std::ios::binary);
    stream.write(reinterpret_cast<const char *>(canonical.data), canonical.total() * sizeof(float));
    stream.close();
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
