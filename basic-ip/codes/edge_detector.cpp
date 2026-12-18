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

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::cout << "To run: ./edge_detector <intput image>";
        return 0;
    }
    std::string inputImg  = argv[1];

    Image<uchar> input = cv::imread(inputImg, cv::IMREAD_GRAYSCALE);
    Image<uchar> edgeMapPrewit, edgeMapSobel, edgeLoG;

    PrewitEdgeDetect(input, edgeMapPrewit);
    SobelEdgeDetect(input, edgeMapSobel);
    LoGEdgeDetect(input, edgeLoG);

    imshow("Input Image",  input);
    imshow("Edge Map (Prewit)", edgeMapPrewit);
    imshow("Edge Map (Sobel)", edgeMapSobel);
    imshow("Edge Map (LoG)", edgeLoG);
 
    char key = static_cast<char>(cv::waitKey());

    return 0;
}