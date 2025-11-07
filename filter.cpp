/*
Akshaj Raut
Project 1
*/


#include <opencv2/opencv.hpp>
#include <cmath>
#include <vector>

int greyscale(cv::Mat &src, cv::Mat &dst) {
    // Check if the input image is valid
    if (src.empty()) {
        return -1; 
    }

    // Ensure the destination has the same size and type as the source
    dst.create(src.size(), src.type());

    // Iterate through each pixel to apply the custom grayscale transformation
    for (int row = 0; row < src.rows; row++) {
        for (int col = 0; col < src.cols; col++) {
            // Access the pixel in the source image
            cv::Vec3b intensity = src.at<cv::Vec3b>(row, col);
            uchar blue = intensity[0];
            uchar green = intensity[1];
            uchar red = intensity[2];

            // Custom grayscale transformation: invert the red channel and average it with green and blue
            uchar customGray = static_cast<uchar>((255 - red + green + blue) / 3);

            // Set all color channels in the destination image to the computed grayscale value
            dst.at<cv::Vec3b>(row, col) = cv::Vec3b(customGray, customGray, customGray);
        }
    }

    return 0;   
}

int sepia(cv::Mat &src, cv::Mat &dst) {
    // Check if the input image is valid
    if (src.empty()) {
        return -1; 
    }

    // Ensure the destination image has the same size and type as the source
    dst.create(src.size(), src.type());

    // Iterate through each pixel to apply the sepia tone filter
    for (int row = 0; row < src.rows; row++) {
        for (int col = 0; col < src.cols; col++) {
            // Access the pixel in the source image
            cv::Vec3b intensity = src.at<cv::Vec3b>(row, col);
            uchar blue = intensity[0];
            uchar green = intensity[1];
            uchar red = intensity[2];

            // Apply the sepia transformation matrix
            uchar newBlue = std::min(static_cast<int>(0.272 * red + 0.534 * green + 0.131 * blue), 255);
            uchar newGreen = std::min(static_cast<int>(0.349 * red + 0.686 * green + 0.168 * blue), 255);
            uchar newRed = std::min(static_cast<int>(0.393 * red + 0.769 * green + 0.189 * blue), 255);

            // Assign the new color values to the destination image
            dst.at<cv::Vec3b>(row, col) = cv::Vec3b(newBlue, newGreen, newRed);
        }
    }

    return 0;   
}

// Optional: Add vignetting effect to the sepia-toned image
int addVignette(cv::Mat &src, cv::Mat &dst) {
    // Check if the input image is valid
    if (src.empty()) {
        return -1; 
    }

    // Ensure the destination image has the same size and type as the source
    dst.create(src.size(), src.type());
    cv::Mat mask(src.size(), CV_32F);

    // Compute the vignette mask
    int rows = src.rows;
    int cols = src.cols;
    float centerX = cols / 2.0f;
    float centerY = rows / 2.0f;
    float maxDistance = std::sqrt(centerX * centerX + centerY * centerY);

    for (int row = 0; row < rows; row++) {
        for (int col = 0; col < cols; col++) {
            float distance = std::sqrt((row - centerY) * (row - centerY) + (col - centerX) * (col - centerX));
            mask.at<float>(row, col) = 1.0f - (distance / maxDistance); // Normalize to [0, 1]
        }
    }

    // Normalize mask values to range [0, 1]
    cv::normalize(mask, mask, 0, 1, cv::NORM_MINMAX);

    // Apply the vignette effect
    for (int row = 0; row < src.rows; row++) {
        for (int col = 0; col < src.cols; col++) {
            cv::Vec3b intensity = src.at<cv::Vec3b>(row, col);
            float vignetteFactor = mask.at<float>(row, col);

            dst.at<cv::Vec3b>(row, col) = cv::Vec3b(
                static_cast<uchar>(intensity[0] * vignetteFactor),
                static_cast<uchar>(intensity[1] * vignetteFactor),
                static_cast<uchar>(intensity[2] * vignetteFactor)
            );
        }
    }

    return 0;   
}

// Gaussian Blur Implementation
int blur5x5_1(cv::Mat &src, cv::Mat &dst) {
    // Check if the input image is valid
    if (src.empty() || src.channels() != 3) {
        return -1; 
    }

    // Copy src to dst to ensure size and type match
    dst = src.clone();

    // Gaussian kernel for 5x5 blur
    int kernel[5][5] = {
        {1,  2,  4,  2,  1},
        {2,  4,  8,  4,  2},
        {4,  8, 16,  8,  4},
        {2,  4,  8,  4,  2},
        {1,  2,  4,  2,  1}
    };

    int kernelSum = 256; // Sum of the kernel values (2^8)

    // Iterate through the image, skipping the outer two rows and columns
    for (int y = 2; y < src.rows - 2; y++) {
        for (int x = 2; x < src.cols - 2; x++) {
            int blueSum = 0, greenSum = 0, redSum = 0;

            // Apply the kernel
            for (int ky = -2; ky <= 2; ky++) {
                for (int kx = -2; kx <= 2; kx++) {
                    cv::Vec3b pixel = src.at<cv::Vec3b>(y + ky, x + kx);
                    int kernelValue = kernel[ky + 2][kx + 2];

                    blueSum  += pixel[0] * kernelValue;
                    greenSum += pixel[1] * kernelValue;
                    redSum   += pixel[2] * kernelValue;
                }
            }

            // Normalize the sums and assign to the destination pixel
            dst.at<cv::Vec3b>(y, x)[0] = blueSum / kernelSum;
            dst.at<cv::Vec3b>(y, x)[1] = greenSum / kernelSum;
            dst.at<cv::Vec3b>(y, x)[2] = redSum / kernelSum;
        }
    }

    return 0; 
}

int blur5x5_2(cv::Mat &src, cv::Mat &dst) {
    // Check if the input image is valid
    if (src.empty() || src.channels() != 3) {
        return -1; 
    }

    // Ensure the destination has the same size and type as the source
    dst = src.clone();
    cv::Mat temp = src.clone();

    // Kernel weights for Gaussian blur
    int kernel[5] = {1, 2, 4, 2, 1};
    int kernelSum = 16; // Sum of kernel weights

    // Step 1: Horizontal pass
    for (int y = 0; y < src.rows; y++) {
        for (int x = 2; x < src.cols - 2; x++) {
            int blueSum = 0, greenSum = 0, redSum = 0;

            for (int k = -2; k <= 2; k++) {
                int weight = kernel[k + 2];
                cv::Vec3b pixel = src.at<cv::Vec3b>(y, x + k);

                blueSum += pixel[0] * weight;
                greenSum += pixel[1] * weight;
                redSum += pixel[2] * weight;
            }

            temp.at<cv::Vec3b>(y, x)[0] = blueSum / kernelSum;
            temp.at<cv::Vec3b>(y, x)[1] = greenSum / kernelSum;
            temp.at<cv::Vec3b>(y, x)[2] = redSum / kernelSum;
        }
    }

    // Step 2: Vertical pass
    for (int y = 2; y < src.rows - 2; y++) {
        for (int x = 0; x < src.cols; x++) {
            int blueSum = 0, greenSum = 0, redSum = 0;

            for (int k = -2; k <= 2; k++) {
                int weight = kernel[k + 2];
                cv::Vec3b pixel = temp.at<cv::Vec3b>(y + k, x);

                blueSum += pixel[0] * weight;
                greenSum += pixel[1] * weight;
                redSum += pixel[2] * weight;
            }

            dst.at<cv::Vec3b>(y, x)[0] = blueSum / kernelSum;
            dst.at<cv::Vec3b>(y, x)[1] = greenSum / kernelSum;
            dst.at<cv::Vec3b>(y, x)[2] = redSum / kernelSum;
        }
    }

    return 0;   
}

int sobelX3x3(cv::Mat &src, cv::Mat &dst) {
    if (src.empty() || src.channels() != 3) {
        return -1; // Error if input is invalid
    }

    // Ensure the output image is the same size and type as the source
    dst.create(src.size(), CV_16SC3);
    cv::Mat temp = cv::Mat::zeros(src.size(), CV_16SC3);

    // Step 1: Horizontal filter [-1, 0, 1]
    for (int y = 0; y < src.rows; y++) {
        for (int x = 1; x < src.cols - 1; x++) {
            for (int c = 0; c < 3; c++) { // Loop over color channels
                int val = -src.at<cv::Vec3b>(y, x - 1)[c] + src.at<cv::Vec3b>(y, x + 1)[c];
                temp.at<cv::Vec3s>(y, x)[c] = val;
            }
        }
    }

    // Step 2: Vertical filter [1, 2, 1]
    for (int y = 1; y < src.rows - 1; y++) {
        for (int x = 0; x < src.cols; x++) {
            for (int c = 0; c < 3; c++) {
                int val = temp.at<cv::Vec3s>(y - 1, x)[c] +
                          2 * temp.at<cv::Vec3s>(y, x)[c] +
                          temp.at<cv::Vec3s>(y + 1, x)[c];
                dst.at<cv::Vec3s>(y, x)[c] = val;
            }
        }
    }

    return 0;  
}

int sobelY3x3(cv::Mat &src, cv::Mat &dst) {
    if (src.empty() || src.channels() != 3) {
        return -1; // Error if input is invalid
    }

    // Ensure the output image is the same size and type as the source
    dst.create(src.size(), CV_16SC3);
    cv::Mat temp = cv::Mat::zeros(src.size(), CV_16SC3);

    // Step 1: Horizontal filter [1, 2, 1]
    for (int y = 0; y < src.rows; y++) {
        for (int x = 1; x < src.cols - 1; x++) {
            for (int c = 0; c < 3; c++) { // Loop over color channels
                int val = src.at<cv::Vec3b>(y, x - 1)[c] +
                          2 * src.at<cv::Vec3b>(y, x)[c] +
                          src.at<cv::Vec3b>(y, x + 1)[c];
                temp.at<cv::Vec3s>(y, x)[c] = val;
            }
        }
    }

    // Step 2: Vertical filter [-1, 0, 1]
    for (int y = 1; y < src.rows - 1; y++) {
        for (int x = 0; x < src.cols; x++) {
            for (int c = 0; c < 3; c++) {
                int val = -temp.at<cv::Vec3s>(y - 1, x)[c] +
                          temp.at<cv::Vec3s>(y + 1, x)[c];
                dst.at<cv::Vec3s>(y, x)[c] = val;
            }
        }
    }

    return 0;  
}

int magnitude(cv::Mat &sx, cv::Mat &sy, cv::Mat &dst) {
    if (sx.empty() || sy.empty() || sx.type() != CV_16SC3 || sy.type() != CV_16SC3) {
        return -1; // Error if inputs are invalid
    }

    // Ensure the output image is the same size and type as the source
    dst.create(sx.size(), CV_8UC3);

    for (int y = 0; y < sx.rows; y++) {
        for (int x = 0; x < sx.cols; x++) {
            // Access the Sobel X and Y values
            cv::Vec3s sobelX = sx.at<cv::Vec3s>(y, x);
            cv::Vec3s sobelY = sy.at<cv::Vec3s>(y, x);

            // Compute the gradient magnitude for each channel
            cv::Vec3b magnitude;
            for (int c = 0; c < 3; c++) {
                float mag = std::sqrt(sobelX[c] * sobelX[c] + sobelY[c] * sobelY[c]);
                magnitude[c] = static_cast<uchar>(std::min(255.0f, mag)); // Clamp to [0, 255]
            }

            // Set the gradient magnitude in the destination image
            dst.at<cv::Vec3b>(y, x) = magnitude;
        }
    }

    return 0;  
}

int blurQuantize(cv::Mat &src, cv::Mat &dst, int levels) {
    if (src.empty() || src.channels() != 3) {
        return -1; // Error if the input is invalid
    }

    // Step 1: Blur the input image
    cv::Mat blurred;
    if (blur5x5_2(src, blurred) != 0) {
        return -1; // Error if the blur fails
    }

    // Step 2: Quantize the blurred image
    float bucketSize = 255.0f / levels; // Compute the size of each bucket

    dst = blurred.clone(); // Initialize destination with the blurred image

    for (int y = 0; y < blurred.rows; y++) {
        for (int x = 0; x < blurred.cols; x++) {
            cv::Vec3b pixel = blurred.at<cv::Vec3b>(y, x); // Access the pixel
            cv::Vec3b quantizedPixel;

            for (int c = 0; c < 3; c++) { // Iterate through color channels
                int quantizedValue = static_cast<int>(pixel[c] / bucketSize) * bucketSize;
                quantizedPixel[c] = static_cast<uchar>(quantizedValue);
            }

            dst.at<cv::Vec3b>(y, x) = quantizedPixel; // Set the quantized pixel
        }
    }

    return 0;  
}

int blurBackgroundOutsideFaces(cv::Mat &src, cv::Mat &dst, std::vector<cv::Rect> &faces, int blurKernelSize = 15) {
    if (src.empty()) {
        return -1; 
    }

    // Clone the source image for the destination
    dst = src.clone();

    // Create a mask to cover detected faces
    cv::Mat mask = cv::Mat::zeros(src.size(), CV_8UC1);

    // Draw white rectangles on the mask for each detected face
    for (const auto &face : faces) {
        cv::rectangle(mask, face, cv::Scalar(255), -1); // -1 fills the rectangle
    }

    // Blur the entire source image
    cv::Mat blurred;
    cv::GaussianBlur(src, blurred, cv::Size(blurKernelSize, blurKernelSize), 0);

    // Combine the blurred image with the original image using the mask
    for (int y = 0; y < src.rows; y++) {
        for (int x = 0; x < src.cols; x++) {
            if (mask.at<uchar>(y, x) == 0) {
                dst.at<cv::Vec3b>(y, x) = blurred.at<cv::Vec3b>(y, x);
            }
        }
    }

    return 0;   
}

int colorFaceGreyscaleBackground(cv::Mat &src, cv::Mat &dst, const std::vector<cv::Rect> &faces) {
    if (src.empty()) {
        return -1; 
    }

    // Clone the source image for the destination
    dst = src.clone();

    // Convert the entire image to greyscale
    cv::Mat gray;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(gray, dst, cv::COLOR_GRAY2BGR); // Convert back to 3 channels for blending

    // Overlay colorful face regions on the greyscale image
    for (const auto &face : faces) {
        cv::Mat faceRegion = src(face);
        faceRegion.copyTo(dst(face));
    }

    return 0;   
}

int negative(cv::Mat &src, cv::Mat &dst) {
    if (src.empty()) {
        return -1; 
    }

    // Ensure the destination has the same size and type as the source
    dst.create(src.size(), src.type());

    // Compute the negative by subtracting pixel values from 255
    cv::subtract(cv::Scalar::all(255), src, dst);

    return 0;  
}

int blurByDepth(cv::Mat &src, cv::Mat &depthMap, cv::Mat &dst, int maxBlurKernel = 15) {
    if (src.empty() || depthMap.empty()) {
        return -1; 
    }

    // Ensure the destination has the same size and type as the source
    dst = src.clone();

    // Normalize the depth map to the range [0, maxBlurKernel]
    cv::Mat normalizedDepth;
    cv::normalize(depthMap, normalizedDepth, 0, maxBlurKernel, cv::NORM_MINMAX, CV_8U);

    // Apply variable blur based on depth
    for (int y = 0; y < src.rows; y++) {
        for (int x = 0; x < src.cols; x++) {
            int blurKernel = normalizedDepth.at<uchar>(y, x);

            // Ensure blur kernel is odd and within a valid range
            blurKernel = std::max(1, blurKernel | 1); // Make kernel size odd
            blurKernel = std::min(blurKernel, maxBlurKernel);

            // Apply blur to a small region around the pixel
            cv::Rect roi(
                std::max(0, x - blurKernel / 2),
                std::max(0, y - blurKernel / 2),
                std::min(blurKernel, src.cols - x),
                std::min(blurKernel, src.rows - y)
            );
            cv::Mat region = src(roi);
            cv::GaussianBlur(region, dst(roi), cv::Size(blurKernel, blurKernel), 0);
        }
    }

    return 0;  
}