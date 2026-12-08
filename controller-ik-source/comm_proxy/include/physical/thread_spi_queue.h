// ThreadSPIQueue.h
#pragma once

#include "physical/spi_message.h"
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <queue>
#include <utility>
#include <unistd.h>

// 线程安全的SPI消息队列
class ThreadSPIQueue
{
public:
    explicit ThreadSPIQueue(size_t max_length = 20) : running_thread(true), length(max_length) {}
    ~ThreadSPIQueue() { stop(); }

    void stop()
    {
        running_thread = false;
        cond_var.notify_all();
    }

    void push(SPIMessage msg, int motor_id)
    {
        while (true)
        {
            std::unique_lock<std::mutex> lock(mutex);

            if (queue.size() + 1 >= length)
            {
                lock.unlock();
                usleep(1000);
                continue;
            }
            queue.emplace(msg, motor_id);
            lock.unlock();
            cond_var.notify_one();
            break;
        }
    }

    bool pop_wait(SPIMessage &msg, int &motor_id)
    {
        std::unique_lock<std::mutex> lock(mutex);
        cond_var.wait(lock, [this]()
                      { return !queue.empty() || !running_thread.load(); });

        if (queue.empty())
        {
            return false;
        }

        std::tie(msg, motor_id) = queue.front();
        queue.pop();
        return true;
    }

    size_t size() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return queue.size();
    }

    bool empty() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return queue.empty();
    }

    size_t get_max_length() const { return length; }
    void set_max_length(size_t max_length) { length = max_length; }

private:
    std::queue<std::pair<SPIMessage, int>> queue;
    mutable std::mutex mutex;
    std::condition_variable cond_var;
    std::atomic<bool> running_thread;
    size_t length;
};
