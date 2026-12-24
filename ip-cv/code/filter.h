#ifndef _FILTER_H_
#define _FILTER_H_

#include <image.h>
#include <type_traits>

/*
Function: Filter

Algorithm (spatial filtering / correlation):
 - Allocate `output` to match `input` dimensions, find the kernel center (rows/2, cols/2),
   and sum all kernel weights into `coefSum` (falling back to 1.0 if `coefSum == 0.0`).
 - Slide the kernel over every output pixel (i, j) and map each tap (m, n) to
   (i - kCenterRow + m, j - kCenterCol + n), skipping out-of-bounds taps (zero-padding).
 - For scalar types (std::is_arithmetic_v<T1>), accumulate kernel(m, n) * input(isrc, jsrc),
   divide by `coefSum`, and saturate to T3.
 - For multi-channel types, accumulate per-channel sums in `sum[channels]`, divide each
   channel by `coefSum`, and saturate to T3::value_type.
*/
template<typename T1, typename T2, typename T3>
void Filter(const Image<T1>& input, const Image<T2>& kernel, Image<T3>& output)
{
    // Allocate (or rebind) output to match input dimensions; contents start uninitialized
    output = Image<T3>(input.rows, input.cols);

    int imageRow   = input.rows;
    int imageCol   = input.cols;
    int kernelRow  = kernel.rows;
    int kernelCol  = kernel.cols;
    int kCenterRow = kernelRow / 2; 
    int kCenterCol = kernelCol / 2;

    // Compute the total weight of the kernel for normalization
    double coefSum = 0.0;
    for (int m = 0; m < kernelRow; ++m)
    {
        for (int n = 0; n < kernelCol; ++n)
        {
            coefSum += kernel(m, n);
        }
    }

    // Zero-sum kernels (like Sobel/Laplacian) are left unscaled instead of dividing by zero
    if (coefSum == 0.0)
        coefSum = 1.0;

    // Visit every output pixel (i, j)
    for (int i = 0; i < imageRow; ++i)
    {
        for (int j = 0; j < imageCol; ++j)
        {
            if constexpr (std::is_arithmetic_v<T1>) // Grayscale / scalar types (uchar, float, etc.)
            {
                double sum = 0.0;
                for (int m = 0; m < kernelRow; ++m)
                {
                    for (int n = 0; n < kernelCol; ++n)
                    {
                        // Map kernel tap (m, n) to source image coordinates around (i, j)
                        int isrc = i - kCenterRow + m;
                        int jsrc = j - kCenterCol + n;

                        // Ignore out-of-bounds taps (equivalent to zero-padding)
                        if (isrc >= 0 && isrc < imageRow && jsrc >= 0 && jsrc < imageCol)
                        {
                            sum += kernel(m, n) * input(isrc, jsrc);
                        }
                    }
                }
                // Normalize and clamp into the valid range of T3
                output(i, j) = cv::saturate_cast<T3>(sum / coefSum);
            }
            else // Multi-channel vector types (e.g., cv::Vec3b, cv::Vec3f)
            {
                constexpr int channels = T3::channels;
                double sum[channels] = {0.0}; // Per-channel accumulators

                for (int m = 0; m < kernelRow; ++m)
                {
                    for (int n = 0; n < kernelCol; ++n)
                    {
                        int isrc = i - kCenterRow + m;
                        int jsrc = j - kCenterCol + n;

                        if (isrc >= 0 && isrc < imageRow && jsrc >= 0 && jsrc < imageCol)
                        {
                            // Apply the same scalar kernel weight to each channel independently
                            for (int c = 0; c < channels; ++c)
                            {
                                sum[c] += kernel(m, n) * input(isrc, jsrc)[c];
                            }
                        }
                    }
                }

                // Normalize and clamp each channel back to T3's element type
                for (int c = 0; c < channels; ++c)
                {
                    output(i, j)[c] = cv::saturate_cast<typename T3::value_type>(sum[c] / coefSum);
                }
            }
        }
    }
}

#endif //_FILTER_H_