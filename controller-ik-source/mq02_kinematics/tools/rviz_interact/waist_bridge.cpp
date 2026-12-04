// Reuse the description package's CAD closure; do not approximate passive rods.
#include "parallel_waist_kinematics.hpp"
#include <yaml-cpp/yaml.h>
#include <iostream>
#include <iomanip>
int main(int argc, char** argv) {
    urdf::Model model;
    if (argc != 2 || !model.initFile(argv[1])) return 1;
    std::string line;
    while (std::getline(std::cin, line)) {
        const auto input = YAML::Load(line);
        std::unordered_map<std::string, double> positions;
        for (const auto& entry : input) positions[entry.first.as<std::string>()] = entry.second.as<double>();
        std::string error;
        if (!robot_description::completeParallelWaist(model, positions, error)) {
            std::cerr << error << '\n';
            std::cout << "null\n" << std::flush;
            continue;
        }
        std::cout << std::setprecision(12) << '{';
        bool first = true;
        for (const auto& entry : positions) {
            std::cout << (first ? "" : ",") << '"' << entry.first << "\":" << entry.second;
            first = false;
        }
        std::cout << "}\n" << std::flush;
    }
}
