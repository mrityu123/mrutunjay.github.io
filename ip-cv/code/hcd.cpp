#include <image.h>
#include <opencv2/opencv.hpp>
#include <filter.h>
#include <iostream>
#include <vector>
using namespace std;

/*
 * Generates a 2D Gaussian kernel of size (kSize x kSize) centered at the origin.
 *
 * For each offset (x, y) in [-kRadius, kRadius], the unnormalized weight is:
 *     w(x, y) = exp(-(x^2 + y^2) / (2 * sigma^2))
 *
 * - Smaller sigma concentrates weight near the center (lighter smoothing).
 * - Larger sigma spreads weight outward (stronger smoothing).
 *
 * Note: This implementation writes raw exp() weights without dividing by their
 * sum;
 */
Image<float> make_gaussian_kernel(int kSize, double sigma = 1.0)
{
    int kRadius = kSize/2;
    const double denom = 2.0 * sigma * sigma;
    Image<float> kernel(kSize, kSize, 1.0f);

    for (int y = -kRadius; y <= kRadius; ++y) {
        for (int x = -kRadius; x <= kRadius; ++x) {
            const double val = std::exp(-(x * x + y * y) / denom);
            kernel[y + kRadius][x + kRadius] = val;
        }
    }

    return kernel;
}

/*
 * Harris Corner Detector (HCD) Algorithm Overview:
 *
 * 1. Spatial Gradients (Ix, Iy):
 *    Convolve the grayscale input image with horizontal and vertical 3x3 Prewitt
 *    kernels to measure intensity changes across x and y.
 *
 * 2. Structure Tensor Products:
 *    Compute the per-pixel products Ix^2, Iy^2, and Ix*Iy that form the
 *    entries of the second-moment matrix M:
 *        M = [ Ix^2   Ix*Iy ]
 *            [ Ix*Iy  Iy^2  ]
 *
 * 3. Windowed Smoothing:
 *    Apply a Gaussian filter (5x5 here, to each product so M
 *    reflects local neighborhood statistics rather than noisy single-pixel
 *    derivatives.
 *
 * 4. Harris Corner Response (R):
 *    Evaluate R = det(M) - k * trace(M)^2 at every pixel, where
 *    det(M) = A*C - B^2, trace(M) = A + C, and k is typically 0.04 - 0.06:
 *      - R >> 0 : corner (both eigenvalues large)
 *      - R << 0 : edge (one eigenvalue dominant)
 *      - |R| ~ 0: flat region (both eigenvalues small)
 *
 * 5. Thresholding & Non-Maximum Suppression (NMS):
 *    Keep pixels above a fraction of the raw maximum response (e.g., 0.01 * xmax)
 *    that also equal a local 3x3 maximum (via cv::dilate), recording their
 *    coordinates in cornerLoc so blobs collapse to single corner points.
 *
 * 6. Visualization Normalization:
 *    Affine-scale a copy/output map to [0, 1] using min-max normalization so
 *    floating-point responses can be displayed cleanly with cv::imshow.
 */
template<typename T1, typename T2>
void HCD(const Image<T1>& input, Image<T2>& output, vector<pair<int, int>>& cornerLoc)
{
    // Horizontal and vertical gradient responses
    const Image<float> p_kernel_x(cv::Matx<float, 3, 3>(
        1, 0, -1,
        1, 0, -1,
        1, 0, -1
    ));
    const Image<float> p_kernel_y(cv::Matx<float, 3, 3>(
        1, 1, 1,
        0, 0, 0,
        -1, -1, -1
    ));

    Image<float> gx;
    Filter(input, p_kernel_x, gx);

    Image<float> gy;
    Filter(input, p_kernel_y, gy);

    // Compute: IxIx, IyIy and IxIy
    int rows = input.rows;
    int cols = input.cols;
    Image<float> IxIx(rows, cols, 0.0f), IyIy(rows, cols, 0.0f), IxIy(rows, cols, 0.0f);

    for (int i=0; i<rows; ++i)
    {
        for (int j=0; j<cols; ++j)
        {
            IxIx(i, j) = gx(i, j) * gx(i, j);
            IyIy(i, j) = gy(i, j) * gy(i, j);
            IxIy(i, j) = gx(i, j) * gy(i, j);
        }
    }

    Image<float> gau5x5 = make_gaussian_kernel(5);
    Image<float> filt_IxIx(rows, cols, 0.0f), filt_IyIy(rows, cols, 0.0f), filt_IxIy(rows, cols, 0.0f);
    Filter(IxIx, gau5x5, filt_IxIx);
    Filter(IyIy, gau5x5, filt_IyIy);
    Filter(IxIy, gau5x5, filt_IxIy);


    /*
    M = | IxIx IxIy |
        | IyIx IyIy |
    harrisResponse = det(M) - k*(trace(M)^2)
    det(M)   = IxIx * IyIy - (IxIy)^2
    trace(M) = IxIy + IyIy
    */

    Image<float> harrisResponse(rows, cols, 0.0f);
    float harris_k = 0.04f;
    for (int i=0; i<rows; ++i)
    {
        for (int j=0; j<cols; ++j)
        {
            harrisResponse(i, j) = (filt_IxIx(i,j) * filt_IyIy(i,j)) - (filt_IxIy(i,j) * filt_IxIy(i,j));
            auto trace = filt_IxIx(i,j) + filt_IyIy(i,j);
            harrisResponse(i, j) -= harris_k * trace * trace;
        }
    }

    double xmin = 0.0;
    double xmax = 0.0;
    cv::Point minLoc;
    cv::Point maxLoc;  
    cv::minMaxLoc(harrisResponse, &xmin, &xmax, &minLoc, &maxLoc);

    // Threshold on raw response
    cornerLoc.clear();
    const float thresh = static_cast<float>(0.01 * xmax); // tune 0.01 - 0.1
    if (xmax > 0.0)
    {
        // Local-maxima NMS via dilation
        cv::Mat dilated;
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
        cv::dilate(harrisResponse, dilated, kernel);

        for (int i = 0; i < rows; ++i)
        {
            for (int j = 0; j < cols; ++j)
            {
                const float r = harrisResponse(i, j);
                if (r > thresh && r == dilated.at<float>(i, j))
                {
                    cornerLoc.emplace_back(i,j);
                }
            }
        }
    }

    // Normalize for visual
    const double ymin = 0.0, ymax = 1.0;
    const double scale = (xmax > xmin) ? ((ymax - ymin) / (xmax - xmin)) : 0.0;
    const double shift = ymin - xmin * scale;
    harrisResponse *= scale;
    harrisResponse += shift;

    output = harrisResponse.clone();

    return;
}

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::cout << "To run: ./hcd <intput image>";
        return 0;
    }
    std::string inputImg  = argv[1];

    Image<cv::Vec3b> bgr = cv::imread(inputImg, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        std::cerr << "Failed to load image: " << inputImg << '\n';
        return -1;
    }

    Image<uchar> input;
    cv::cvtColor(bgr, input, cv::COLOR_BGR2GRAY);

    Image<float> output;
    std::vector<std::pair<int, int>> cornerLoc;

    HCD(input, output, cornerLoc);

    Image<cv::Vec3b> output_with_corners = bgr.clone();
    for (const auto& [i, j] : cornerLoc) {
        // output_with_corners(i, j) = cv::Vec3b(0, 0, 255); // Red in BGR
        cv::circle(output_with_corners, cv::Point(j, i), 3, cv::Scalar(0, 0, 255), 1);
    }

    // Display original and output image with corners highlighted
    cv::imshow("Input Image",  input);
    cv::imshow("Harris Response",  output);
    cv::imshow("Output Image",  output_with_corners);
 
    // Wait indefinitely for a key press before exiting
    char key = static_cast<char>(cv::waitKey());

    return 0;
}