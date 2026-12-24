#ifndef _IMAGE_H_
#define _IMAGE_H_

#include <opencv2/opencv.hpp> // Bring in OpenCV's matrix and image types

// Lightweight wrapper around cv::Mat_<T> (typed view over OpenCV's refcounted cv::Mat buffer;
// cv::Mat checks depth/channels at runtime, while Mat_<T> binds pixel type T at compile time)
template<typename T>
class Image : public cv::Mat_<T> {
public:
    using cv::Mat_<T>::Mat_;       // Reuse all base constructors (size, fill value, data, etc.)
    using cv::Mat_<T>::operator=;  // Reuse assignment operators (shallow refcount copy, not clone)
    using cv::Mat_<T>::operator(); // Reuse typed pixel access like img(row, col)

    // Seamless conversion from cv::Mat and OpenCV matrix expressions
    // Shares the underlying cv::Mat buffer; assumes m's depth/channels match T
    Image(const cv::Mat& m) : cv::Mat_<T>(m) {}
    Image(const cv::MatExpr& e) : cv::Mat_<T>(e) {}

    //T& at(int r, int c) { return (*this)(r, c); }
    //const T& at(int r, int c) const { return (*this)(r, c); }
};

// Class template deduction guides (allows `Image kernel(cv::Matx33f(...))` without `<float>`)
// Lets C++ infer T from a fixed-size OpenCV Matx
template<typename T, int m, int n>
Image(const cv::Matx<T, m, n>&) -> Image<T>;

// Lets C++ infer T when constructing from an existing cv::Mat_<T>
template<typename T>
Image(const cv::Mat_<T>&) -> Image<T>;

#endif // _IMAGE_H_ // End of include guard