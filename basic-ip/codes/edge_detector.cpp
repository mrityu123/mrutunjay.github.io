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
    // Prewit kernel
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

int main(int argc, char** argv)
{

    if (argc != 2)
    {
        std::cout << "To run: ./edge_detector <intput image>";
        return 0;
    }
    std::string inputImg  = argv[1];

    Image<uchar> input = cv::imread(inputImg, cv::IMREAD_GRAYSCALE);
    Image<uchar> edgeMapPrewit, edgeMapSobel;

    PrewitEdgeDetect(input, edgeMapPrewit);
    SobelEdgeDetect(input, edgeMapSobel);

    imshow("Input Image",  input);
    imshow("Edge Map (Prewit)", edgeMapPrewit);
    imshow("Edge Map (Sobel)", edgeMapSobel);

    char key = static_cast<char>(cv::waitKey());

    return 0;
}