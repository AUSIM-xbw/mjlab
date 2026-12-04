#pragma once
namespace ik::runtime {
struct ApplicationOptions {
    const char* package_name;
    const char* general_section;
    const char* log_module;
};
int runApplication(int argc, char** argv, const ApplicationOptions& options);
}
