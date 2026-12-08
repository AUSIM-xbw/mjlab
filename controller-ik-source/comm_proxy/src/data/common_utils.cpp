#define MORPHILOG_MODULE "common_utils"

#include "data/common_utils.h"
#include <morphilog.h>

#include <pthread.h>
#include <sys/select.h>
#include <unistd.h>

bool CommonUtils::hasInput()
{
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(STDIN_FILENO, &fds);
    struct timeval tv = {0, 0};
    return select(STDIN_FILENO + 1, &fds, nullptr, nullptr, &tv) > 0;
}

bool CommonUtils::setCPUAffinity(int cpu_id)
{
    pthread_t tid = pthread_self();
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_id, &cpuset);

    if (pthread_setaffinity_np(tid, sizeof(cpu_set_t), &cpuset) != 0) {
        LOG_ERROR("Error setting thread affinity to CPU %d", cpu_id);
        return false;
    }
    return true;
}
