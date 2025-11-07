/*
Akshaj Raut
Project 1
*/

#include "filter.cpp"
#include "faceDetect.cpp"
#include "DA2Network.hpp"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cmath>

// Global variables for brightness and contrast
int brightness = 50; // Initial brightness level (range: 0-100, with 50 as neutral)
int contrast = 50;   // Initial contrast level (range: 0-100, with 50 as neutral)

// Function to apply brightness and contrast adjustments
void applyBrightnessContrast(const cv::Mat &input, cv::Mat &output, int brightness, int contrast) {
    double alpha = contrast / 50.0; // Contrast scale: 1.0 is neutral
    int beta = (brightness - 50) * 2; // Brightness adjustment
    input.convertTo(output, -1, alpha, beta);
}

int main() {
    cv::VideoCapture cap(0); 
    if (!cap.isOpened()) {
        std::cerr << "Error: Could not open camera.\n";
        return -1;
    }

    // Frames for processing
    cv::Mat frame, originalFrame, displayFrame, adjustedFrame, depthFrame, depthVisFrame, sepiaFrame, vignetteFrame, grayscaleFrame, inbuiltGrayscaleFrame, blurredFrame, sobelXFrame, sobelYFrame, magnitudeFrame, quantizedFrame, faceDetectedFrame, grayFrame;

    // Toggles for features
    bool showDepth = false;
    bool showFaceDetection = false;
    bool showBlurredBackground = false;
    bool showColorFace = false;
    bool showSepia = false;
    bool showVignette = false;
    bool showGrayscale = false;
    bool showInbuiltGrayscale = false;
    bool showBlur1 = false;
    bool showBlur2 = false;
    bool showSobelX = false;
    bool showSobelY = false;
    bool showMagnitude = false;
    bool showQuantize = false;
    bool showNegative = false;
    bool showDepthBlur = false;

    // Video recording variables
    cv::VideoWriter videoWriter;
    bool recording = false; // Flag for recording
    int videoFrameCount = 0; // Counter to limit video length
    const int maxVideoFrames = 300; // Limit to 10 seconds at 30 FPS

    // Filter parameters
    int quantizationLevels = 10; // Number of quantization levels
    const std::string cascadeFile = "../haarcascade_frontalface_alt2.xml"; // Haar cascade for face detection
    std::vector<cv::Rect> faces; // Vector to hold detected faces

    // DA2 Network for depth estimation
    const float reduction = 0.5; // Scale down to half size
    float scaleFactor = 256.0 / (cap.get(cv::CAP_PROP_FRAME_HEIGHT) * reduction);
    DA2Network depthNet("../model_fp16.onnx");

    // Set up windows
    cv::namedWindow("Original Video", cv::WINDOW_NORMAL);
    cv::namedWindow("Filtered Video", cv::WINDOW_NORMAL);

    // Create sliders for brightness and contrast
    cv::createTrackbar("Brightness", "Filtered Video", &brightness, 100);
    cv::createTrackbar("Contrast", "Filtered Video", &contrast, 100);
    
    while (true) {
        cap >> frame;
        if (frame.empty()) {
            std::cerr << "Error: Blank frame grabbed.\n";
            break;
        }

        // Original frame and display frame initialization
        originalFrame = frame.clone();
        displayFrame = originalFrame;

        // Apply effects based on active toggles
        if (showDepth) {
            cv::resize(originalFrame, originalFrame, cv::Size(), reduction, reduction);
            depthNet.set_input(originalFrame, scaleFactor);
            depthNet.run_network(depthFrame, originalFrame.size());
            cv::applyColorMap(depthFrame, depthVisFrame, cv::COLORMAP_INFERNO);
            displayFrame = depthVisFrame;

        } else if (showNegative) {
            negative(originalFrame, displayFrame);

        } else if (showSepia) {
            sepia(originalFrame, displayFrame);
            if (showVignette) addVignette(displayFrame, displayFrame);

        } else if (showBlur1) {
            blur5x5_1(originalFrame, displayFrame);

        } else if (showBlur2) {
            blur5x5_2(originalFrame, displayFrame);

        } else if (showSobelX) {
            sobelX3x3(originalFrame, sobelXFrame);
            cv::convertScaleAbs(sobelXFrame, displayFrame);

        } else if (showSobelY) {
            sobelY3x3(originalFrame, sobelYFrame);
            cv::convertScaleAbs(sobelYFrame, displayFrame);

        } else if (showMagnitude) {
            sobelX3x3(originalFrame, sobelXFrame);
            sobelY3x3(originalFrame, sobelYFrame);
            magnitude(sobelXFrame, sobelYFrame, magnitudeFrame);
            displayFrame = magnitudeFrame;

        } else if (showQuantize) {
            blurQuantize(originalFrame, displayFrame, quantizationLevels);

        } else if (showColorFace) {
            cv::cvtColor(originalFrame, grayFrame, cv::COLOR_BGR2GRAY);
            if (detectFaces(grayFrame, faces) == 0) {
                colorFaceGreyscaleBackground(originalFrame, displayFrame, faces);
            }

        } else if (showBlurredBackground) {
            cv::cvtColor(originalFrame, grayFrame, cv::COLOR_BGR2GRAY);
            if (detectFaces(grayFrame, faces) == 0) {
                blurBackgroundOutsideFaces(originalFrame, displayFrame, faces);
            }

        } else if (showFaceDetection) {
            cv::cvtColor(originalFrame, grayFrame, cv::COLOR_BGR2GRAY);
            if (detectFaces(grayFrame, faces) == 0) {
                faceDetectedFrame = originalFrame.clone();
                drawBoxes(faceDetectedFrame, faces, 30, 1.0); // Draw rectangles
                displayFrame = faceDetectedFrame;
            }

        } else if (showGrayscale) { // Custom grayscale
            greyscale(originalFrame, displayFrame);

        } else if (showInbuiltGrayscale) { // OpenCV grayscale
            cv::cvtColor(originalFrame, grayscaleFrame, cv::COLOR_BGR2GRAY);
            cv::cvtColor(grayscaleFrame, displayFrame, cv::COLOR_GRAY2BGR);
        } else if (showDepthBlur) {
            cv::resize(originalFrame, originalFrame, cv::Size(), reduction, reduction);
            depthNet.set_input(originalFrame, scaleFactor);
            depthNet.run_network(depthFrame, originalFrame.size());
            blurByDepth(originalFrame, depthFrame, displayFrame);
        }

        if (recording) {
            videoWriter.write(adjustedFrame);
            videoFrameCount++;

            if (videoFrameCount >= maxVideoFrames) { // Stop recording after max frames
                recording = false;
                videoWriter.release();
                std::cout << "Video saved successfully.\n";
            }
        }

        // Apply brightness and contrast adjustment
        applyBrightnessContrast(displayFrame, adjustedFrame, brightness, contrast);

        // Display the processed frame
        cv::imshow("Filtered Video", adjustedFrame);
        cv::imshow("Original Video", originalFrame);

        // Key handling
        char key = static_cast<char>(cv::waitKey(10));
        switch (key) {
            case 'q': // Quit
                std::cout << "Exiting...\n";
                cap.release();
                cv::destroyAllWindows();
                return 0;

            case 'd': // Toggle depth visualization
                showDepth = !showDepth;
                showNegative = showSepia = showVignette = showGrayscale = showInbuiltGrayscale = showBlur1 = showBlur2 = showSobelX = showSobelY = showMagnitude = showQuantize = showColorFace = showBlurredBackground = showFaceDetection = false;
                break;

            case 'n': // Toggle negative effect
                showNegative = !showNegative;
                showDepth = showSepia = showVignette = showGrayscale = showInbuiltGrayscale = showBlur1 = showBlur2 = showSobelX = showSobelY = showMagnitude = showQuantize = showColorFace = showBlurredBackground = showFaceDetection = false;
                break;

            case 's': // Toggle sepia
                showSepia = !showSepia;
                showDepth = showNegative = showVignette = showGrayscale = showInbuiltGrayscale = showBlur1 = showBlur2 = showSobelX = showSobelY = showMagnitude = showQuantize = showColorFace = showBlurredBackground = showFaceDetection = false;
                break;

            case 'v': // Toggle vignette (affects sepia only)
                showVignette = !showVignette;
                break;

            case 'g': // Toggle custom grayscale
                showGrayscale = !showGrayscale;
                showDepth = showNegative = showSepia = showVignette = showInbuiltGrayscale = showBlur1 = showBlur2 = showSobelX = showSobelY = showMagnitude = showQuantize = showColorFace = showBlurredBackground = showFaceDetection = false;
                break;

            case 'h': // Toggle OpenCV grayscale
                showInbuiltGrayscale = !showInbuiltGrayscale;
                showDepth = showNegative = showSepia = showVignette = showGrayscale = showBlur1 = showBlur2 = showSobelX = showSobelY = showMagnitude = showQuantize = showColorFace = showBlurredBackground = showFaceDetection = false;
                break;

            case '1': // Toggle blur using blur5x5_1
                showBlur1 = !showBlur1;
                showDepth = showNegative = showSepia = showVignette = showGrayscale = showInbuiltGrayscale = showBlur2 = showSobelX = showSobelY = showMagnitude = showQuantize = showColorFace = showBlurredBackground = showFaceDetection = false;
                break;

            case '2': // Toggle blur using blur5x5_2
                showBlur2 = !showBlur2;
                showDepth = showNegative = showSepia = showVignette = showGrayscale = showInbuiltGrayscale = showBlur1 = showSobelX = showSobelY = showMagnitude = showQuantize = showColorFace = showBlurredBackground = showFaceDetection = false;
                break;

            case 'x': // Toggle Sobel X
                showSobelX = !showSobelX;
                showDepth = showNegative = showSepia = showVignette = showGrayscale = showInbuiltGrayscale = showBlur1 = showBlur2 = showSobelY = showMagnitude = showQuantize = showColorFace = showBlurredBackground = showFaceDetection = false;
                break;

            case 'y': // Toggle Sobel Y
                showSobelY = !showSobelY;
                showDepth = showNegative = showSepia = showVignette = showGrayscale = showInbuiltGrayscale = showBlur1 = showBlur2 = showSobelX = showMagnitude = showQuantize = showColorFace = showBlurredBackground = showFaceDetection = false;
                break;

            case 'm': // Toggle gradient magnitude
                showMagnitude = !showMagnitude;
                showDepth = showNegative = showSepia = showVignette = showGrayscale = showInbuiltGrayscale = showBlur1 = showBlur2 = showSobelX = showSobelY = showQuantize = showColorFace = showBlurredBackground = showFaceDetection = false;
                break;

            case 'l': // Toggle quantization filter
                showQuantize = !showQuantize;
                showDepth = showNegative = showSepia = showVignette = showGrayscale = showInbuiltGrayscale = showBlur1 = showBlur2 = showSobelX = showSobelY = showMagnitude = showColorFace = showBlurredBackground = showFaceDetection = false;
                break;

            case 'c': // Toggle colorful face with grayscale background
                showColorFace = !showColorFace;
                showDepth = showNegative = showSepia = showVignette = showGrayscale = showInbuiltGrayscale = showBlur1 = showBlur2 = showSobelX = showSobelY = showMagnitude = showQuantize = showBlurredBackground = showFaceDetection = false;
                break;

            case 'b': // Toggle blurred background
                showBlurredBackground = !showBlurredBackground;
                showDepth = showNegative = showSepia = showVignette = showGrayscale = showInbuiltGrayscale = showBlur1 = showBlur2 = showSobelX = showSobelY = showMagnitude = showQuantize = showColorFace = showFaceDetection = false;
                break;

            case 'f': // Toggle face detection highlighting
                showFaceDetection = !showFaceDetection;
                showDepth = showNegative = showSepia = showVignette = showGrayscale = showInbuiltGrayscale = showBlur1 = showBlur2 = showSobelX = showSobelY = showMagnitude = showQuantize = showColorFace = showBlurredBackground = false;
                break;

            case 'z': // Toggle depth-based blur
                showDepthBlur = !showDepthBlur;
                showDepth = showNegative = showSepia = showVignette = showGrayscale = showInbuiltGrayscale = showBlur1 = showBlur2 = showSobelX = showSobelY = showMagnitude = showQuantize = showColorFace = showBlurredBackground = showFaceDetection = false;
                break;

            case 'p': // Save the current frame with effect-specific filename
                {static int saveCount = 0;
                std::string effectName;

                // Determine the active effect
                if (showDepth) effectName = "depth";
                else if (showNegative) effectName = "negative";
                else if (showSepia) effectName = "sepia";
                else if (showVignette && showSepia) effectName = "sepia_with_vignette";
                else if (showGrayscale) effectName = "custom_grayscale";
                else if (showInbuiltGrayscale) effectName = "opencv_grayscale";
                else if (showBlur1) effectName = "blur_5x5_1";
                else if (showBlur2) effectName = "blur_5x5_2";
                else if (showSobelX) effectName = "sobel_x";
                else if (showSobelY) effectName = "sobel_y";
                else if (showMagnitude) effectName = "gradient_magnitude";
                else if (showQuantize) effectName = "quantized";
                else if (showColorFace) effectName = "color_face_grayscale_background";
                else if (showBlurredBackground) effectName = "blurred_background";
                else if (showFaceDetection) effectName = "face_detection";
                else if (showDepthBlur) effectName = "depth_blur";
                else effectName = "original";

                // Define save path (relative or absolute)
                std::string savePath = "../saved_images/"; // Ensure this folder exists or create it
                std::string filename = savePath + "saved_" + effectName + "_" + std::to_string(saveCount++) + ".jpg";

                // Save the image
                if (cv::imwrite(filename, displayFrame)) {
                    std::cout << "Image saved as " << filename << "\n";
                } else {
                    std::cerr << "Error: Could not save the image to " << filename << ". Ensure the directory exists.\n";
                }
                break;
                }

            case 'r': // Start or stop recording
                if (!recording) {
                    std::string outputFilename = "../saved_videos/video.avi";
                    int codec = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
                    double fps = 30.0; // Frames per second
                    cv::Size frameSize(adjustedFrame.cols, adjustedFrame.rows);

                    videoWriter.open(outputFilename, codec, fps, frameSize, true);
                    if (!videoWriter.isOpened()) {
                        std::cerr << "Error: Could not open video file for writing.\n";
                    } else {
                        std::cout << "Recording started...\n";
                        recording = true;
                        videoFrameCount = 0;
                    }
                } else {
                    std::cout << "Recording stopped manually.\n";
                    recording = false;
                    videoWriter.release();
                }
                break;
                
            default:
                break;
        }
    }
}