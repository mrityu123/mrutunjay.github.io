#ifndef _FILTER_H_
#define _FILTER_H_

#include <image.h>
#include <type_traits>

template<typename T1, typename T2, typename T3>
void Filter(const Image<T1>& input, const Image<T2>& kernel, Image<T3>& output)
{
    output = Image<T3>(input.rows, input.cols);

    int imageRow   = input.rows;
    int imageCol   = input.cols;
    int kernelRow  = kernel.rows;
    int kernelCol  = kernel.cols;
    int kCenterRow = kernelRow / 2;
    int kCenterCol = kernelCol / 2;

    double coefSum = 0.0;
    for (int m = 0; m < kernelRow; ++m)
    {
        for (int n = 0; n < kernelCol; ++n)
        {
            coefSum += kernel(m, n);
        }
    }

    if (coefSum == 0.0)
        coefSum = 1.0;

    for (int i = 0; i < imageRow; ++i)
    {
        for (int j = 0; j < imageCol; ++j)
        {
            if constexpr (std::is_arithmetic_v<T1>) // Grayscale (uchar, float, etc.)
            {
                double sum = 0.0;
                for (int m = 0; m < kernelRow; ++m)
                {
                    for (int n = 0; n < kernelCol; ++n)
                    {
                        int isrc = i - kCenterRow + m;
                        int jsrc = j - kCenterCol + n;

                        if (isrc >= 0 && isrc < imageRow && jsrc >= 0 && jsrc < imageCol)
                        {
                            sum += kernel(m, n) * input(isrc, jsrc);
                        }
                    }
                }
                output(i, j) = cv::saturate_cast<T3>(std::round(sum / coefSum));
            }
            else // Multi-channel (cv::Vec3b, cv::Vec3f, etc.)
            {
                constexpr int channels = T3::channels;
                double sum[channels] = {0.0};

                for (int m = 0; m < kernelRow; ++m)
                {
                    for (int n = 0; n < kernelCol; ++n)
                    {
                        int isrc = i - kCenterRow + m;
                        int jsrc = j - kCenterCol + n;

                        if (isrc >= 0 && isrc < imageRow && jsrc >= 0 && jsrc < imageCol)
                        {
                            for (int c = 0; c < channels; ++c)
                            {
                                sum[c] += kernel(m, n) * input(isrc, jsrc)[c];
                            }
                        }
                    }
                }

                for (int c = 0; c < channels; ++c)
                {
                    output(i, j)[c] = cv::saturate_cast<typename T3::value_type>(std::round(sum[c] / coefSum));
                }
            }
        }
    }
}

#endif //_FILTER_H_