#include <image.h>
#include <opencv2/opencv.hpp>
#include <filter.h>
#include <iostream>

template<typename T1, typename T2>
void PrewitEdgeDetect(const Image<T1>& input, Image<T2>& output)
{
    // Prewit kernel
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

    int rows = input.rows;
    int cols = input.cols;
    output = Image<T2>(rows, cols);


    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            output(i, j) = cv::saturate_cast<T2>(sqrt(gx(i,j)*gx(i,j) + gy(i,j)*gy(i,j)));

    return;

}

template<typename T1, typename T2>
void SobelEdgeDetect(const Image<T1>& input, Image<T2>& output)
{
    // Sobel kernel
    const Image<float> p_kernel_x(cv::Matx<float, 3, 3>(
        1, 0, -1,
        2, 0, -2,
        1, 0, -1
    ));
    const Image<float> p_kernel_y(cv::Matx<float, 3, 3>(
        1, 2, 1,
        0, 0, 0,
        -1, -2, -1
    ));

    Image<float> gx;
    Filter(input, p_kernel_x, gx);

    Image<float> gy;
    Filter(input, p_kernel_y, gy);

    int rows = input.rows;
    int cols = input.cols;
    output = Image<T2>(rows, cols);

    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            output(i, j) = cv::saturate_cast<T2>(sqrt(gx(i,j)*gx(i,j) + gy(i,j)*gy(i,j)));

    return;

}

template<typename T1, typename T2>
void LoGEdgeDetect(const Image<T1>& input, Image<T2>& output)
{
    // LOG kernel

    /*
    Forward difference:  f'₊(x, y) = f(x + 1, y) - f(x, y)
    Backward difference: f'₋(x, y) = f(x, y) - f(x - 1, y)
    Final (2nd order diff): [f(x + 1, y) - f(x, y)] - [f(x, y) - f(x - 1, y)]
                            f(x + 1, y) - 2f(x, y) -  + f(x - 1, y)
                            [1 -2 1]
    */

    /*
    const Image<float> gau(cv::Matx<float, 3, 3>(
        1, 2, 1,
        2, 4, 2,
        1, 2, 1
    ));
    const Image<float> lap(cv::Matx<float, 3, 3>(
        0, 1,  0,
        1, -4, 1,
        0, 1,  0
    ));

    Image<float> blurred;
    Filter(input, gau, blurred);

    Image<float> log;
    Filter(blurred, lap, log);
    */

    const float logData[25] = {
        0,  1,   2,  1, 0,
        1,  0,  -2,  0, 1,
        2, -2, -12, -2, 2,
        1,  0,  -2,  0, 1,
        0,  1,   2,  1, 0
    };
    const Image<float> logKernel((cv::Matx<float, 5, 5>(logData))/16.0f);

    Image<float> log;
    Filter(input, logKernel, log);

    int rows = input.rows;
    int cols = input.cols;
    output = Image<T2>(rows, cols, T2(0));

    const float threshold  = 3.0f;
    for (int i = 0; i < rows; ++i)
    {
        for (int j = 1; j < cols; ++j)
        {
            float center = log(i, j);
            bool isEdge = false;

            // Zero crossing check: Check for sign change
            const float neighbors[] = {
                log(i, j + 1),     // right
                log(i + 1, j),     // bottom
                // log(i + 1, j + 1), // bottom-right
                // log(i + 1, j - 1)  // bottom-left
            };

            for (float nb : neighbors)
            {
                // Opposite signs AND total jump exceeds threshold (filters out noise)
                if ((center * nb < 0.0f) && (std::abs(center - nb) > threshold)) {
                    isEdge = true;
                    break;
                }
            }

            // Exact zero-crossing check (e.g., +5, 0, -5)
            if (!isEdge && center == 0.0f)
            {
                float lrDiff = log(i, j - 1) - log(i, j + 1);
                float tbDiff = log(i - 1, j) - log(i + 1, j);
                if ((log(i, j - 1) * log(i, j + 1) < 0.0f && std::abs(lrDiff) > threshold) ||
                    (log(i - 1, j) * log(i + 1, j) < 0.0f && std::abs(tbDiff) > threshold))
                {
                    isEdge = true;
                }
            }

            output(i, j) = isEdge ? cv::saturate_cast<T2>(255) : cv::saturate_cast<T2>(0);
        }
    }

    return;
}

template<typename T1, typename T2>
void CannyEdgeDetect(const Image<T1>& input, Image<T2>& output)
{
    const Image<float> gau(cv::Matx<float, 3, 3>(
        1, 2, 1,
        2, 4, 2,
        1, 2, 1
    ));
    Image<float> blurred;
    Filter(input, gau, blurred);

    const Image<float> p_kernel_x(cv::Matx<float, 3, 3>(
        1, 0, -1,
        2, 0, -2,
        1, 0, -1
    ));
    const Image<float> p_kernel_y(cv::Matx<float, 3, 3>(
        1, 2, 1,
        0, 0, 0,
        -1, -2, -1
    ));

    Image<float> gx;
    Filter(blurred, p_kernel_x, gx);

    Image<float> gy;
    Filter(blurred, p_kernel_y, gy);

    int rows = input.rows;
    int cols = input.cols;
    output = Image<T2>(rows, cols, T2(0));

    Image<float> mag = Image<float>(rows, cols, 0.0f);
    Image<float> nonMaxSup = Image<float>(rows, cols, 0.0f);

    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            mag(i, j) = sqrt(gx(i,j)*gx(i,j) + gy(i,j)*gy(i,j));

    double minVal = 0.0;
    double maxVal = 0.0;
    cv::Point minLoc;
    cv::Point maxLoc;  
    cv::minMaxLoc(mag, &minVal, &maxVal, &minLoc, &maxLoc);
    // std::cout << "min mag: " << minVal << " max mag: " << maxVal;
    if (maxVal > 0.0) {
       mag *= static_cast<float>(255.0 / maxVal); // or 1.0 / maxVal for [0, 1]
    }

    constexpr double kRad2Deg = 57.29577951308232; // 180 / pi
    
    for (int i = 1; i < rows - 1; ++i)
    {
        for (int j = 1; j < cols - 1; ++j)
        {
            const float m = mag(i, j);
            if (m == 0.0f) {
                nonMaxSup(i, j) = 0.0f;
                continue;
            }
    
            double angle = std::atan2(static_cast<double>(gy(i, j)),
                                      static_cast<double>(gx(i, j))) * kRad2Deg;
            if (angle < 0.0) angle += 180.0;
    
            float n1 = 0.0f, n2 = 0.0f;
            // 0 - 45 - 90 - 135
            if ((angle >= 0.0 && angle < 22.5) || (angle >= 157.5 && angle <= 180.0)) {
                n1 = mag(i, j - 1);
                n2 = mag(i, j + 1);
            } else if (angle >= 22.5 && angle < 67.5) {
                n1 = mag(i - 1, j + 1);
                n2 = mag(i + 1, j - 1);
            } else if (angle >= 67.5 && angle < 112.5) {
                n1 = mag(i - 1, j);
                n2 = mag(i + 1, j);
            } else { // 112.5 to 157.5
                n1 = mag(i - 1, j - 1);
                n2 = mag(i + 1, j + 1);
            }
    
            nonMaxSup(i, j) = (m >= n1 && m >= n2) ? m : 0.0f;
        }
    }
    
    constexpr float high = 0.2 * 255;
    constexpr float low  = 0.1 * 255;
    std::queue<std::pair<int, int>> q;

    for (int i = 0; i < rows; ++i)
    {
        for (int j = 0; j < cols; ++j)
        {
            if (nonMaxSup(i,j) >= high) {
                output(i, j) = cv::saturate_cast<T2>(255);
                q.push({i, j});
            }
            else if (nonMaxSup(i,j) >= low)
                output(i, j) =  cv::saturate_cast<T2>(1);
            else
                output(i, j) =  cv::saturate_cast<T2>(0);

        }
    }

    constexpr int di[8] = {-1, -1, -1,  0, 0,  1, 1, 1};
    constexpr int dj[8] = {-1,  0,  1, -1, 1, -1, 0, 1};

    while (!q.empty())
    {
        const auto [ci, cj] = q.front();
        q.pop();

        for (int k = 0; k < 8; ++k) {
            const int ni = ci + di[k];
            const int nj = cj + dj[k];
            if (ni < 0 || ni >= rows || nj < 0 || nj >= cols) continue;

            if (output(ni, nj) == 1)
            {
                output(ni, nj) = 255;
                q.push({ni, nj});
            }
        }
    }

    return;
}

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::cout << "To run: ./edge_detector <intput image>";
        return 0;
    }
    std::string inputImg  = argv[1];

    Image<uchar> input = cv::imread(inputImg, cv::IMREAD_GRAYSCALE);
    Image<uchar> edgeMapPrewit, edgeMapSobel, edgeLoG, edgeCanny;

    PrewitEdgeDetect(input, edgeMapPrewit);
    SobelEdgeDetect(input, edgeMapSobel);
    LoGEdgeDetect(input, edgeLoG);
    CannyEdgeDetect(input, edgeCanny);

    imshow("Input Image",  input);
    imshow("Edge Map (Prewit)", edgeMapPrewit);
    imshow("Edge Map (Sobel)", edgeMapSobel);
    imshow("Edge Map (LoG)", edgeLoG);
    imshow("Edge Map (Canny)", edgeCanny);
 
    char key = static_cast<char>(cv::waitKey());

    return 0;
}