#define MORPHILOG_MODULE "mpc_controller"
#include "mpc.h"
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <fstream>
#include <linux/futex.h>
#include <memory>
#include <sched.h>
#include <sstream>
#include <string>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>
#include <rcutils/logging.h>
#include <rclcpp/executors/multi_threaded_executor.hpp>
#include "log_manager.h"
#include "traj_opt/traj_opt.hpp"

namespace {
bool isMz2603() {
  std::ifstream identity("/device_info/identity");
  std::string line;
  while (std::getline(identity, line)) {
    if (line.rfind("HARDWARE_VERSION=MZ2603_", 0) == 0) return true;
  }
  return false;
}

bool bindRk3588BigCores(int last_cpu) {
  constexpr int first_cpu = 4;
  cpu_set_t cores;
  CPU_ZERO(&cores);
  for (int cpu = first_cpu; cpu <= last_cpu; ++cpu) CPU_SET(cpu, &cores);

  // Bind main first so all threads created during controller startup inherit it.
  if (sched_setaffinity(0, sizeof(cores), &cores) != 0) {
    const int error = errno;
    std::fprintf(stderr, "mpc: cannot bind main thread to RK3588 CPUs %d-%d: %s\n",
                 first_cpu, last_cpu, std::strerror(error));
    return false;
  }
  if (last_cpu == 5) {
    cpu_set_t actual;
    CPU_ZERO(&actual);
    if (sched_getaffinity(0, sizeof(actual), &actual) != 0 || !CPU_EQUAL(&cores, &actual)) {
      std::fputs("mpc: MZ2603 affinity requires both CPU 4 and CPU 5\n", stderr);
      return false;
    }
  }

  // Shared libraries can have worker threads already running before main().
  DIR* tasks = opendir("/proc/self/task");
  if (!tasks) {
    std::perror("mpc: cannot enumerate threads for RK3588 CPU affinity");
    return false;
  }
  bool ok = true;
  while (true) {
    errno = 0;
    const dirent* entry = readdir(tasks);
    if (!entry) {
      if (errno != 0) {
        std::perror("mpc: cannot read thread list for RK3588 CPU affinity");
        ok = false;
      }
      break;
    }
    if (entry->d_name[0] == '.') continue;
    const auto tid = static_cast<pid_t>(std::atoi(entry->d_name));
    if (sched_setaffinity(tid, sizeof(cores), &cores) != 0 && errno != ESRCH) {
      const int error = errno;
      std::fprintf(stderr, "mpc: cannot bind thread %d to RK3588 CPUs %d-%d: %s\n",
                   tid, first_cpu, last_cpu, std::strerror(error));
      ok = false;
      break;
    }
  }
  closedir(tasks);
  return ok;
}

bool bindRk3588LittleCores(pid_t tid) {
  cpu_set_t cores;
  CPU_ZERO(&cores);
  for (int cpu = 0; cpu <= 3; ++cpu) CPU_SET(cpu, &cores);
  return sched_setaffinity(tid, sizeof(cores), &cores) == 0;
}

bool isFastDdsAsyncSender(pid_t tid) {
  // Fast DDS 2.6 has no sender affinity setting or distinct thread name.
  // Identify its FIFO async sender at startup while it sleeps in futex.
  const auto path = "/proc/self/task/" + std::to_string(tid) + "/syscall";
  std::string before;
  std::ifstream before_sample(path);
  if (!std::getline(before_sample, before)) return false;
  std::istringstream fields(before);
  long syscall_number;
  std::uintptr_t operation, stack;
  std::string argument;
  if (!(fields >> syscall_number >> argument >> std::hex >> operation) ||
      syscall_number != SYS_futex || ((operation & FUTEX_CMD_MASK) != FUTEX_WAIT_BITSET)) {
    return false;
  }
  for (int i = 0; i < 4; ++i) {
    if (!(fields >> argument)) return false;
  }
  if (!(fields >> stack) || stack == 0) return false;

  std::array<std::uintptr_t, 64> words{};
  iovec local{words.data(), sizeof(words)};
  iovec remote{reinterpret_cast<void*>(stack), sizeof(words)};
  const auto bytes = process_vm_readv(getpid(), &local, 1, &remote, 1, 0);
  if (bytes <= 0) return false;
  for (std::size_t i = 0; i < static_cast<std::size_t>(bytes) / sizeof(words[0]); ++i) {
    Dl_info symbol{};
    if (dladdr(reinterpret_cast<void*>(words[i]), &symbol) && symbol.dli_fname &&
        std::strstr(symbol.dli_fname, "/libfastrtps.so.2.6") && symbol.dli_sname &&
        std::strcmp(symbol.dli_sname, "_ZN8eprosima7fastdds4rtps18FlowControllerImpl"
          "INS1_30FlowControllerAsyncPublishModeENS1_26FlowControllerFifoScheduleEE3runEv") == 0) {
      // A change in syscall arguments means the thread may have resumed
      // while its stack was being read. Retry instead of using that sample.
      std::ifstream after_sample(path);
      std::string after;
      return std::getline(after_sample, after) && before == after;
    }
  }
  return false;
}

void bindFastDdsAsyncSender(const rclcpp::Logger& logger) {
  const std::unique_ptr<DIR, int (*)(DIR*)> tasks(opendir("/proc/self/task"), closedir);
  if (!tasks) {
    const int error = errno;
    RCLCPP_WARN(logger, "[fastdds affinity] cannot enumerate MPC threads: %s", std::strerror(error));
    return;
  }
  pid_t previous = 0;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
  do {
    rewinddir(tasks.get());
    pid_t sender = 0;
    while (const auto* entry = readdir(tasks.get())) {
      const auto tid = static_cast<pid_t>(std::atoi(entry->d_name));
      if (tid <= 0 || !isFastDdsAsyncSender(tid)) continue;
      if (sender != 0) {
        RCLCPP_WARN(logger, "[fastdds affinity] multiple async FIFO senders found");
        return;
      }
      sender = tid;
    }
    if (sender != 0 && sender == previous) {
      if (bindRk3588LittleCores(sender)) {
        RCLCPP_INFO(logger, "[fastdds affinity] async FIFO sender TID %d assigned to CPU mask 0-3", sender);
      } else {
        const int error = errno;
        RCLCPP_WARN(logger, "[fastdds affinity] cannot bind async FIFO sender TID %d: %s",
                    sender, std::strerror(error));
      }
      return;
    }
    previous = sender;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  } while (std::chrono::steady_clock::now() < deadline);
  RCLCPP_WARN(logger, "[fastdds affinity] could not identify the Fast DDS 2.6 async FIFO sender");
}
}  // namespace

int main(int argc, char** argv){
  const bool is_rk3588 = mpc_controller::isRk3588();
  const bool reserve_ik_cpus = is_rk3588 && isMz2603();
  if (is_rk3588 && !bindRk3588BigCores(reserve_ik_cpus ? 5 : 7)) return 1;
  traj_opt::ensure_linked();
  const char* replay_log_config = std::getenv("MORPHILOG_CONFIG_PATH");
  const bool logging_initialized = is_rk3588
      ? morphilog::init_for_node_with_cleanup_affinity(MORPHILOG_MODULE, {0, 1, 2, 3})
      : replay_log_config ? morphilog::init(MORPHILOG_MODULE, replay_log_config)
                          : morphilog::init_for_node(MORPHILOG_MODULE);
  if (!logging_initialized) {
    std::fprintf(stderr, "Failed to init morphilog for %s\n", MORPHILOG_MODULE);
    return 1;
  }
  morphilog::install_ros2_logging_bridge();
  rclcpp::init(argc, argv);
  morphilog::install_ros2_logging_bridge();
  {
    auto node = std::make_shared<MpcController>();
    if (reserve_ik_cpus) {
      RCLCPP_INFO(node->get_logger(), "[compute affinity] MZ2603 MPC compute CPU mask 4-5");
    }
    if (is_rk3588 && node->get_parameter("force_mode").as_bool() &&
        node->get_parameter("batch_trajectory.enabled").as_bool()) {
      bindFastDdsAsyncSender(node->get_logger());
      // Controller threads already inherited the compute mask during construction.
      // spin() runs on this thread and starts executor workers with its mask.
      if (bindRk3588LittleCores(0)) {
        RCLCPP_INFO(node->get_logger(), "[executor affinity] main and ROS executor requested CPU mask 0-3");
      } else {
        const int error = errno;
        RCLCPP_WARN(node->get_logger(), "[executor affinity] cannot bind to CPUs 0-3; retaining startup affinity: %s",
                    std::strerror(error));
      }
    }
    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);
    executor.spin();
    rclcpp::shutdown();
  }
  morphilog::shutdown();
  return 0;
}
