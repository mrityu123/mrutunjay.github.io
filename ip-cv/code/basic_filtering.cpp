#include <opencv2/opencv.hpp>
#include <image.h>
#include <filter.h>
#include <iostream>

int main(int argc, char** argv)
{

    if (argc != 2)
    {
        std::cout << "To run: ./basic_filtering <intput image>";
        return 0;
    }
    std::string inputImg  = argv[1];

    Image<float> kernel(cv::Matx<float, 3, 3>(
        1, 1, 1,
        1, 1, 1,
        1, 1, 1
    ));
    kernel /= 9;

    using imageType = uchar;
    Image<imageType> input = cv::imread(inputImg, cv::IMREAD_GRAYSCALE);
    Image<imageType> output;
    Filter(input, kernel, output);

    Image<cv::Vec3b> input1 = cv::imread(inputImg);
    Image<cv::Vec3b> output1;
    Filter(input1, kernel, output1);

    imshow("Input Image",  input);
    imshow("Output Image", output);
    imshow("BGR Output Image", output1);

    char key = static_cast<char>(cv::waitKey());

    return 0;
}