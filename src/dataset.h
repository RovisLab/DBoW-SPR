// Image lists, ground-truth poses and ORB descriptors.
// Copyright (c) 2026 Nakshbandi Mohammad-maher. Released under the MIT License.
#pragma once

#include <string>
#include <vector>

#include <opencv2/core/core.hpp>

// Sorted .png and .jpg files of a folder.
std::vector<std::string> loadImagePaths(const std::string& folder);

// True for kitti, tum, euroc and 4seasons.
bool isKnownPoseFormat(const std::string& name);

// One 4x4 pose per image. An empty formatName selects the format from the file name.
// KITTI: one 3x4 pose per line, in image order.
// TUM / EuRoC / 4Seasons: each image takes the pose with the nearest timestamp;
// the image file name is its timestamp.
std::vector<cv::Mat> loadGroundTruthPoses(const std::string& posesFile, const std::vector<std::string>& imagePaths,
                                          const std::string& formatName);

double calcPoseDist(const cv::Mat& a, const cv::Mat& b);

// Pairs (i, j) with j < i - temporalWindow and pose distance below thr.
int computeTotalGTLoops(const std::vector<cv::Mat>& poses, int temporalWindow, double thr);

// Queries i that have at least one such pair.
int computeGTQueryCount(const std::vector<cv::Mat>& poses, int temporalWindow, double thr);

// ORB descriptors of every image, one row per cv::Mat.
void extractAllDescriptors(const std::vector<std::string>& imagePaths,
                           std::vector<std::vector<cv::Mat>>& allDescriptors, int nfeatures);
