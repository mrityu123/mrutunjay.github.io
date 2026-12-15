#ifndef _IMAGE_H_
#define _IMAGE_H_

#include <opencv2/opencv.hpp>

template<typename T>
class Image : public cv::Mat_<T> {
public:
    using cv::Mat_<T>::Mat_;
    using cv::Mat_<T>::operator=;
    using cv::Mat_<T>::operator();

    // Seamless conversion from cv::Mat and OpenCV matrix expressions
    Image(const cv::Mat& m) : cv::Mat_<T>(m) {}
    Image(const cv::MatExpr& e) : cv::Mat_<T>(e) {}

    //T& at(int r, int c) { return (*this)(r, c); }
    //const T& at(int r, int c) const { return (*this)(r, c); }
};

// Class template deduction guides (allows `Image kernel(cv::Matx33f(...))` without `<float>`)
template<typename T, int m, int n>
Image(const cv::Matx<T, m, n>&) -> Image<T>;

template<typename T>
Image(const cv::Mat_<T>&) -> Image<T>;

#endif // _IMAGE_H_