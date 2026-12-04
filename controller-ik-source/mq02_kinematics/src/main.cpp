#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif
#ifndef MQ02_PACKAGE_NAME
#define MQ02_PACKAGE_NAME "analytic_ik_service"
#endif

#ifndef MQ02_GENERAL_CONFIG_SECTION
#define MQ02_GENERAL_CONFIG_SECTION "general_config"
#endif

#include "runtime/application.h"
int main(int argc, char** argv)
{
    return ik::runtime::runApplication(argc, argv,
        {MQ02_PACKAGE_NAME, MQ02_GENERAL_CONFIG_SECTION, MORPHILOG_MODULE});
}
