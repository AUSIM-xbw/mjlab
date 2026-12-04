#include "common/robot_model/transform.h"

#include <array>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {
constexpr float kTolerance = 1e-5f;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void checkRelativeFrameTransform()
{
    Eigen::Matrix4f world_first;
    world_first << 0.0f, -1.0f, 0.0f, 3.0f,
                   1.0f, 0.0f, 0.0f, -2.0f,
                   0.0f, 0.0f, 1.0f, 4.0f,
                   0.0f, 0.0f, 0.0f, 1.0f;
    Eigen::Matrix4f world_second = Eigen::Matrix4f::Identity();
    world_second.block<3, 1>(0, 3) = Eigen::Vector3f(5.0f, 1.0f, 6.0f);
    Eigen::Matrix4f expected;
    expected << 0.0f, 1.0f, 0.0f, 3.0f,
                -1.0f, 0.0f, 0.0f, -2.0f,
                0.0f, 0.0f, 1.0f, 2.0f,
                0.0f, 0.0f, 0.0f, 1.0f;
    const auto relative = transform(world_first, world_second);
    require(relative.isApprox(expected, kTolerance), "Relative frame rotation/translation incorrect");
    require((world_first * relative).isApprox(world_second, kTolerance),
            "Relative transform does not compose to the world pose");
    require(transform(world_first, world_first).isApprox(Eigen::Matrix4f::Identity(), kTolerance),
            "Same-frame transform must be identity");
    require(transform(Eigen::Matrix4f::Identity(), world_second).isApprox(world_second, kTolerance),
            "World-origin transform changed pose");
}

void checkRectangularMatrixLayout()
{
    Eigen::MatrixXf matrix(2, 3);
    matrix << 1.25f, -2.5f, 3.0f,
              4.0f, 0.0f, -6.75f;
    constexpr std::array<float, 6> kColumnMajor{1.25f, 4.0f, -2.5f, 0.0f, 3.0f, -6.75f};
    require(matrix.size() == static_cast<Eigen::Index>(kColumnMajor.size()),
            "Rectangular matrix size changed");
    for (Eigen::Index index = 0; index < matrix.size(); ++index) {
        require(matrix.data()[index] == kColumnMajor[index], "Eigen column-major layout changed");
    }
    constexpr std::array<std::pair<int, int>, 3> kEmptyShapes{{{0, 0}, {0, 3}, {2, 0}}};
    for (const auto& [rows, columns] : kEmptyShapes) {
        const Eigen::MatrixXf empty(rows, columns);
        require(empty.rows() == rows && empty.cols() == columns && empty.size() == 0,
                "Empty Eigen matrix shape changed");
    }
}

void checkStructuralZeros()
{
    Eigen::MatrixXf matrix = Eigen::MatrixXf::Zero(3, 3);
    matrix.diagonal() << 1.5f, -2.0f, 4.25f;
    constexpr std::array<float, 9> kColumnMajor{1.5f, 0.0f, 0.0f, 0.0f, -2.0f,
                                                0.0f, 0.0f, 0.0f, 4.25f};
    for (Eigen::Index index = 0; index < matrix.size(); ++index) {
        require(matrix.data()[index] == kColumnMajor[index], "Structural zero or value changed");
    }
}
}  // namespace

int main()
{
    try {
        checkRelativeFrameTransform();
        checkRectangularMatrixLayout();
        checkStructuralZeros();
        std::cout << "Production frame transform and Eigen layout contracts passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "matrix_conversion_contract_test: " << error.what() << '\n';
        return 1;
    }
}
