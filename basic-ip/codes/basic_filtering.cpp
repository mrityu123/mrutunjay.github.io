#include <opencv2/opencv.hpp>
#include <image.h>
#include <iostream>
#include <vector>
#include <algorithm>

using namespace std;
using namespace cv;

template<typename T>
void ApplyFilter(const Image<T>& input, const Image<T>& kernel, Image<T>& output)
{
    output = input.clone();

    int imageRow = input.rows;
    int imageCol = input.cols;

    int kernelRow = kernel.rows;
    int kernelCol = kernel.cols;

    int kCenterRow = kernelRow/2;
    int kCenterCol = kernelCol/2;

    double coefSum = 0;
    for (int m=0; m<kernelRow; ++m)
    {
        for (int n=0; n<kernelCol; ++n)
        {
            coefSum += kernel(m, n);
        }
    }

    if (coefSum == 0.0)
        coefSum = 1.0;

    for (int i=kCenterRow; i<(imageRow-kCenterRow); ++i)
    {
        for (int j=kCenterCol; j<(imageCol-kCenterCol); ++j)
        {
            double sum = 0;
            for (int m=0; m<kernelRow; ++m)
            {
                for (int n=0; n<kernelCol; ++n)
                {
                    sum += kernel(m, n) * input(i-kCenterRow + m, j-kCenterCol + n);
                }
            }

            output(i,j) = clamp(sum/coefSum, 0.0, 255.0);
        }
    }

    return;
}


int main(int argc, char** argv)
{

    if (argc != 3)
    {
        cout << "To run: ./basic_filtering <intput image> <output image>";
        return 0;
    }

    string inputImg  = argv[1];
    string outputImg = argv[2];

    Image<uchar> input = imread(inputImg, IMREAD_GRAYSCALE);
    Image<uchar> output;

    /*const uchar kdata[9] = {
    0, 1, 0,
    1, 1, 1,
    0, 1, 0
    };
    cv::Mat kernel = cv::Mat(3, 3, CV_8U, const_cast<uchar*>(kdata));
    */
    Image<uchar> kernel(cv::Matx<uchar, 3, 3>(
        1, 1, 1,
        1, 1, 1,
        1, 1, 1
    ));

    ApplyFilter(input, kernel, output);

    imshow("Input Image",  input);
    imshow("Output Image", output);

    char key = static_cast<char>(waitKey());

    return 0;
}