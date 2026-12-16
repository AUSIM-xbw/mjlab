// Imported from br_feature_demo_express@db58fd554e5a6343b50ee88fbf15e32221aaa81c.
#include "kinematic.h"
#include <algorithm>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace ik::express_core {
namespace whole_body {

// One executor per model. Workers sleep between target events and pull one
// waist at a time so expensive collision repairs do not strand a static chunk.
// The caller owns the batch until every worker has finished, including errors.
class WaistCandidateExecutor {
public:
    explicit WaistCandidateExecutor(int count) {
        try {
            for (int i = 0; i < count; ++i)
                threads_.emplace_back([this, i] { work(i); });
        } catch (...) {
            stop();
            throw;
        }
    }
    ~WaistCandidateExecutor() { stop(); }
    int size() const { return static_cast<int>(threads_.size()); }

    void run(std::size_t count, std::function<void(int, std::size_t)> task) {
        std::unique_lock<std::mutex> lock(mutex_);
        task_ = std::move(task);
        count_ = count;
        next_ = 0;
        remaining_ = threads_.size();
        error_ = nullptr;
        ++generation_;
        ready_.notify_all();
        done_.wait(lock, [this] { return remaining_ == 0; });
        task_ = {};
        if (error_) std::rethrow_exception(error_);
    }

private:
    void work(int worker) {
        std::size_t seen = 0;
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            ready_.wait(lock, [&] { return stopping_ || generation_ != seen; });
            if (stopping_) return;
            seen = generation_;
            while (next_ < count_) {
                const auto index = next_++;
                lock.unlock();
                std::exception_ptr error;
                try { task_(worker, index); }
                catch (...) { error = std::current_exception(); }
                lock.lock();
                if (error && !error_) error_ = error;
            }
            if (--remaining_ == 0) done_.notify_one();
        }
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto& thread : threads_) if (thread.joinable()) thread.join();
    }
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable ready_, done_;
    std::function<void(int, std::size_t)> task_;
    std::exception_ptr error_;
    std::size_t next_ = 0, count_ = 0, remaining_ = 0, generation_ = 0;
    bool stopping_ = false;
};

}  // namespace whole_body

std::unique_ptr<WholeBodyKinematic> WholeBodyKinematic::makeSamplingWorker() const
{
    auto worker = std::unique_ptr<WholeBodyKinematic>(new WholeBodyKinematic);
    // Copy current in-memory geometry, limits and collision configuration.
    // This also respects runtime chassis/waist gates and shoulder overrides.
    worker->pWaistKine = std::make_unique<WaistKinematic>(*pWaistKine);
    worker->pLeftArmKine = std::make_unique<SingleArmKinematic>(*pLeftArmKine);
    worker->pRightArmKine = std::make_unique<SingleArmKinematic>(*pRightArmKine);
    worker->pCollisionChecker = std::make_unique<CollisionChecker>(*pCollisionChecker);
    worker->thetaSearchFullRange_ = thetaSearchFullRange_;
    worker->thetaSearchHalfRange_ = thetaSearchHalfRange_;
    return worker;
}

std::vector<std::vector<ArmThetaCandidateSet>> WholeBodyKinematic::buildThetaCandidateGroupsBatch(
    const std::array<Eigen::VectorXf,2>& reference,
    const std::array<Eigen::Matrix4f,2>& targets,
    const std::array<bool,2>& enabled,
    const std::vector<whole_body::WaistSample>& samples,
    const std::array<float,2>& centers, float step, bool bothOperatorHands,
    int workers)
{
    if (workers < 1 || workers > 12 || samples.size() > 12)
        throw std::invalid_argument("waist batch requires workers in [1, 12] and at most 12 samples");
    std::vector<std::vector<ArmThetaCandidateSet>> output(samples.size());
    if (samples.empty()) return output;
    const auto build = [&](WholeBodyKinematic& model, std::size_t i) {
        output[i] = model.buildThetaCandidateGroups(reference, targets, enabled,
            samples[i], centers, step, bothOperatorHands);
    };
    if (workers == 1 || samples.size() == 1) {
        for (std::size_t i = 0; i < samples.size(); ++i) build(*this, i);
        return output;
    }
    // Keep the configured pool size across events even if the active hand mask
    // changes the number of available waist samples. Never grow inside a task.
    if (!waistExecutor_ || waistExecutor_->size() != workers)
        waistExecutor_ = std::make_shared<whole_body::WaistCandidateExecutor>(workers);
    std::vector<std::unique_ptr<WholeBodyKinematic>> models;
    for (int i = 0; i < workers; ++i) models.push_back(makeSamplingWorker());
    waistExecutor_->run(samples.size(), [&](int worker, std::size_t i) { build(*models[worker], i); });
    return output;
}
}  // namespace ik::express_core
