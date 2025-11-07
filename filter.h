/*
Akshaj Raut
Project 1
*/


#ifndef FILTER_H
#define FILTER_H

#include <opencv2/opencv.hpp>
#include <vector>

// Function to convert an image to a custom grayscale format
int greyscale(cv::Mat &src, cv::Mat &dst);

// Function to apply a sepia tone filter to an image
int sepia(cv::Mat &src, cv::Mat &dst);

// Function to add a vignette effect to an image
int addVignette(cv::Mat &src, cv::Mat &dst);

// Function to apply a 5x5 Gaussian blur (method 1)
int blur5x5_1(cv::Mat &src, cv::Mat &dst);

// Function to apply a 5x5 Gaussian blur (method 2)
int blur5x5_2(cv::Mat &src, cv::Mat &dst);

// Function to apply the Sobel filter in the X direction (3x3 kernel)
int sobelX3x3(cv::Mat &src, cv::Mat &dst);

// Function to apply the Sobel filter in the Y direction (3x3 kernel)
int sobelY3x3(cv::Mat &src, cv::Mat &dst);

// Function to calculate the magnitude of gradients from Sobel X and Y
int magnitude(cv::Mat &sx, cv::Mat &sy, cv::Mat &dst);

// Function to apply a blur and quantize an image into a specified number of levels
int blurQuantize(cv::Mat &src, cv::Mat &dst, int levels);

// Function to blur the background of an image while preserving face regions
int blurBackgroundOutsideFaces(cv::Mat &src, cv::Mat &dst, std::vector<cv::Rect> &faces, int blurKernelSize = 15);

// Function to convert the background to grayscale while keeping faces in color
int colorFaceGreyscaleBackground(cv::Mat &src, cv::Mat &dst, const std::vector<cv::Rect> &faces);

// Function to generate a negative of the image
int negative(cv::Mat &src, cv::Mat &dst);

// Function to apply variable blur based on depth map
int blurByDepth(cv::Mat &src, cv::Mat &depthMap, cv::Mat &dst, int maxBlurKernel = 15);

#endif 