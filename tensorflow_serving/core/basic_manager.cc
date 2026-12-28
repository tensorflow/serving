/* Copyright 2016 Google Inc. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensorflow_serving/core/basic_manager.h"

#include <algorithm>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <unordered_set>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "tensorflow/core/lib/core/errors.h"
#include "tensorflow/core/lib/strings/strcat.h"
#include "tensorflow/core/platform/logging.h"
#include "tensorflow/core/platform/macros.h"
#include "tensorflow_serving/core/loader_harness.h"
#include "tensorflow_serving/core/servable_handle.h"
#include "tensorflow_serving/core/servable_id.h"
#include "tensorflow_serving/core/servable_model_type.h"
#include "tensorflow_serving/core/servable_state.h"
#include "tensorflow_serving/core/source.h"
#include "tensorflow_serving/resources/resource_tracker.h"
#include "tensorflow_serving/util/any_ptr.h"
#include "tensorflow_serving/util/event_bus.h"
#include "tensorflow_serving/util/hash.h"
#include "tensorflow_serving/util/inline_executor.h"
#include "tensorflow_serving/util/retrier.h"
#include "tensorflow_serving/util/threadpool_executor.h"

namespace tensorflow {
namespace serving {

namespace {

std::unique_ptr<Executor> CreateExecutor(Env* const env,
                                         const uint32_t num_threads,
                                         const std::string& threadpool_name) {
  std::unique_ptr<Executor> executor;
  if (num_threads == 0) {
    executor.reset(new InlineExecutor());
  } else {
    executor.reset(new ThreadPoolExecutor(env, threadpool_name, num_threads));
  }
  return executor;
}

// UntypedServableHandle backed by a per-harness sharded active-handle refcount
// rather than pinning the entire ServingMap HandlesMap snapshot. This allows
// ServingMap::Update() to swap in new snapshots without blocking on unrelated
// active handles, while ExecuteUnload() and UnloadAllServables() wait only for
// handles belonging to the specific harness being unloaded.
//
// Holds a non-owning pointer to 'harness' to avoid shared_ptr atomic refcount
// contention on the serving hot path; the harness is guaranteed to outlive
// every live handle because both ExecuteUnload() and UnloadAllServables() drain
// in-flight lookups via UpdateServingMap() and call WaitForNoActiveHandles()
// before unloading or destroying the harness.
class HarnessServableHandle final : public UntypedServableHandle {
 public:
  explicit HarnessServableHandle(const LoaderHarness* harness)
      : id_(harness->id()), handle_guard_(harness->AcquireHandle()) {}

  ~HarnessServableHandle() override = default;

  AnyPtr servable() override {
    return handle_guard_.harness()->loader()->servable();
  }

  const ServableId& id() const override { return id_; }

 private:
  const ServableId id_;
  LoaderHarness::ActiveHandleGuard handle_guard_;
};

}  // namespace

struct BasicManager::ServingMap::EqRequest {
  bool operator()(const ServableRequest& lhs,
                  const ServableRequest& rhs) const {
    if (lhs.version != rhs.version) {
      return false;
    }
    if (lhs.auto_version_policy != rhs.auto_version_policy) {
      return false;
    }
    // Even if there is a small probability that version & policy checking can
    // eliminate string checking, we should do that since O(string_equality) >>
    // O(version_equality) + O(policy_equality).
    if (lhs.name != rhs.name) {
      return false;
    }
    return true;
  }
};

struct BasicManager::ServingMap::HashRequest {
  uint64_t operator()(const ServableRequest& request) const {
    // Hash codes for many common types are remarkably bad, often clustering
    // around the same values of the low and/or high bits for linear
    // sequences of inputs such as 1, 2, 3; or addresses of consecutively
    // allocated objects.  For these cases the default hash function is the
    // identity function on the bit patterns.
    //
    // So we apply a one-to-one mapping to the resulting bit patterns to
    // make the high bits contain more entropy from the entire hash code.
    // It's based on Fibonacci hashing from Knuth's Art of Computer
    // Programming volume 3, section 6.4.
    const uint64_t version_hash = [&]() -> uint64_t {
      if (request.version) {
        return std::hash<int64_t>()(request.version.value()) *
               0x9E3779B97F4A7C13;  // (sqrt(5) - 1)/2 as a binary fraction.
      } else {
        switch (request.auto_version_policy) {
          case ServableRequest::AutoVersionPolicy::kEarliest:
            return 0x01234CAFFE;
          case ServableRequest::AutoVersionPolicy::kLatest:
            return 0xDECAFCAFFE;
        }
      }
    }();
    // Using version_hash as the seed here to combine the hashes.
    return HashCombine(version_hash, std::hash<std::string>()(request.name));
  }
};

BasicManager::ServingMap::ServingMap()
    : handles_map_(std::unique_ptr<HandlesMap>(new HandlesMap())) {}

std::vector<ServableId> BasicManager::ServingMap::ListAvailableServableIds()
    const {
  std::vector<ServableId> ids;
  std::shared_ptr<const HandlesMap> handles_map = handles_map_.get();
  for (auto iter = handles_map->begin(); iter != handles_map->end();) {
    // We get the iterator where all the values for a particular key ends.
    const auto key_end = handles_map->equal_range(iter->first).second;

    for (; iter != key_end; ++iter) {
      if (iter->first.version) {
        ids.push_back(iter->second->id());
      }
    }
  }
  return ids;
}

absl::Status BasicManager::ServingMap::GetUntypedServableHandle(
    const ServableRequest& request,
    std::unique_ptr<UntypedServableHandle>* const untyped_handle) {
  std::shared_ptr<const HandlesMap> handles_map = handles_map_.get();
  const auto found_it = handles_map->find(request);
  if (found_it == handles_map->end()) {
    return absl::NotFoundError(absl::StrCat("Servable not found for request: ",
                                            request.DebugString()));
  }

  // Acquire the per-harness handle refcount before 'handles_map' goes out of
  // scope. Because ServingMap::Update() waits for all in-flight 'handles_map'
  // readers to finish, any reader observing this harness in an old map is
  // guaranteed to increment its refcount before ExecuteUnload() calls
  // WaitForNoActiveHandles().
  untyped_handle->reset(new HarnessServableHandle(found_it->second.get()));
  return absl::OkStatus();
}

std::map<ServableId, std::unique_ptr<UntypedServableHandle>>
BasicManager::ServingMap::GetAvailableUntypedServableHandles() const {
  std::map<ServableId, std::unique_ptr<UntypedServableHandle>> result;
  std::shared_ptr<const HandlesMap> handles_map = handles_map_.get();
  for (const auto& handle : *handles_map) {
    const ServableRequest& request = handle.first;
    // If the entry is one of the auto-versioned request ones, skip it. We would
    // already get it from the entry which has the specific request.
    if (!request.version) {
      continue;
    }
    const std::shared_ptr<const LoaderHarness>& harness = handle.second;
    result.emplace(harness->id(),
                   std::make_unique<HarnessServableHandle>(harness.get()));
  }
  return result;
}

void BasicManager::ServingMap::Update(const ManagedMap& managed_map) {
  struct CompareRequests {
    bool operator()(const ServableRequest& lhs,
                    const ServableRequest& rhs) const {
      const int strcmp_result = lhs.name.compare(rhs.name);
      if (strcmp_result != 0) {
        return strcmp_result < 0;
      }
      DCHECK(lhs.version);
      DCHECK(rhs.version);
      return lhs.version.value() < rhs.version.value();
    }
  };
  std::multimap<ServableRequest, std::shared_ptr<const LoaderHarness>,
                CompareRequests>
      sorted_available_map;
  for (const auto& elem : managed_map) {
    std::shared_ptr<const LoaderHarness> harness = elem.second;
    if (harness->state() == LoaderHarness::State::kReady) {
      sorted_available_map.emplace(ServableRequest::FromId(harness->id()),
                                   harness);
    }
  }

  std::unique_ptr<HandlesMap> new_handles_map(new HandlesMap());
  auto prev_iter = sorted_available_map.end();
  for (auto iter = sorted_available_map.begin();
       iter != sorted_available_map.end(); ++iter) {
    std::shared_ptr<const LoaderHarness> harness = iter->second;
    new_handles_map->emplace(ServableRequest::FromId(harness->id()), harness);

    // If this is the first harness in the stream for a given servable name, add
    // it again to the handles_map, marking it as the earliest for that stream.
    if (prev_iter == sorted_available_map.end() ||
        prev_iter->second->id().name != harness->id().name) {
      const ServableRequest earliest_request =
          ServableRequest::Earliest(harness->id().name);
      new_handles_map->emplace(earliest_request, harness);
    }

    // If this is the last harness in the stream for a given servable name, add
    // it again to the handles_map, marking it as the latest for that stream.
    const auto next_iter = std::next(iter);
    if (next_iter == sorted_available_map.end() ||
        next_iter->second->id().name != harness->id().name) {
      const ServableRequest latest_request =
          ServableRequest::Latest(harness->id().name);
      new_handles_map->emplace(latest_request, harness);
    }

    prev_iter = iter;
  }

  // This waits only for in-flight ServingMap lookups on the old handles map to
  // finish, not for long-lived ServableHandles.
  handles_map_.Update(std::move(new_handles_map));
}

absl::Status BasicManager::Create(Options options,
                                  std::unique_ptr<BasicManager>* manager) {
  manager->reset(new BasicManager(
      options.env, options.num_load_threads, options.num_unload_threads,
      options.max_num_load_retries, std::move(options.should_retry_model_load),
      options.load_retry_interval_micros, options.flush_filesystem_caches,
      std::move(options.resource_tracker), options.servable_event_bus,
      std::move(options.pre_load_hook)));
  return absl::OkStatus();
}

BasicManager::BasicManager(
    Env* const env, const uint32_t num_load_threads,
    const uint32_t num_unload_threads, uint32_t max_num_load_retries,
    std::function<bool(absl::Status)> should_retry_model_load,
    int64_t load_retry_interval_micros, bool flush_filesystem_caches,
    std::unique_ptr<ResourceTracker> resource_tracker,
    EventBus<ServableState>* servable_event_bus,
    std::function<void(const ServableId&)> pre_load_hook)
    : servable_event_bus_(servable_event_bus),
      should_retry_model_load_(std::move(should_retry_model_load)),
      env_(env),
      num_load_threads_(num_load_threads),
      flush_filesystem_caches_(flush_filesystem_caches),
      pre_load_hook_(std::move(pre_load_hook)) {
  harness_options_.max_num_load_retries = max_num_load_retries;
  harness_options_.load_retry_interval_micros = load_retry_interval_micros;
  harness_options_.error_callback = [this](const ServableId& id,
                                           ServableModelType model_type,
                                           const absl::Status& error) {
    PublishOnEventBus(
        {id, ServableState::ManagerState::kEnd, error, model_type});
  };

  {
    mutex_lock l(load_executor_mu_);
    load_executor_ =
        CreateExecutor(env_, num_load_threads, "BasicManager_Load_ThreadPool");
  }
  unload_executor_ = CreateExecutor(env_, num_unload_threads,
                                    "BasicManager_Unload_ThreadPool");
  resource_tracker_ = std::move(resource_tracker);
}

BasicManager::~BasicManager() {
  // Reset the executors first to finish all pending loads/unloads.
  {
    mutex_lock l(load_executor_mu_);
    load_executor_.reset();
  }
  unload_executor_.reset();

  const absl::Status unload_status = UnloadAllServables();
  if (!unload_status.ok()) {
    LOG(ERROR) << "Error unloading all servables in BasicManager destructor: "
               << unload_status;
  }
}

absl::Status BasicManager::UnloadAllServables() {
  LOG(INFO) << "Unload all remaining servables in the manager.";
  absl::Status status = absl::OkStatus();
  std::vector<LoaderHarness*> quiescing_harnesses;
  std::vector<LoaderHarness*> quiesced_harnesses;
  {
    mutex_lock l(mu_);
    for (auto it = managed_map_.begin(); it != managed_map_.end(); ++it) {
      LoaderHarness* const harness = it->second.get();
      if (harness->state() == LoaderHarness::State::kReady) {
        status.Update(harness->UnloadRequested());
        status.Update(harness->StartQuiescing());
        quiescing_harnesses.push_back(harness);
      } else if (harness->state() == LoaderHarness::State::kQuiescing) {
        quiescing_harnesses.push_back(harness);
      } else if (harness->state() == LoaderHarness::State::kQuiesced) {
        quiesced_harnesses.push_back(harness);
      }
    }
    if (!quiescing_harnesses.empty()) {
      // Remove all quiescing harnesses from the serving map and wait for
      // in-flight lookups on the previous map to finish before waiting on
      // active handles.
      UpdateServingMap();
    }
  }

  // Wait outside mu_ for all active ServableHandles to be released before
  // calling DoneQuiescing() and Unload(), ensuring every LoaderHarness outlives
  // all HarnessServableHandles referencing it.
  for (LoaderHarness* const harness : quiescing_harnesses) {
    harness->WaitForNoActiveHandles();
    status.Update(harness->DoneQuiescing());
    status.Update(harness->Unload());
  }
  for (LoaderHarness* const harness : quiesced_harnesses) {
    status.Update(harness->Unload());
  }

  return status;
}

std::vector<ServableId> BasicManager::ListAvailableServableIds() const {
  return serving_map_.ListAvailableServableIds();
}

absl::Status BasicManager::GetUntypedServableHandle(
    const ServableRequest& request,
    std::unique_ptr<UntypedServableHandle>* const untyped_handle) {
  return serving_map_.GetUntypedServableHandle(request, untyped_handle);
}

std::map<ServableId, std::unique_ptr<UntypedServableHandle>>
BasicManager::GetAvailableUntypedServableHandles() const {
  return serving_map_.GetAvailableUntypedServableHandles();
}

void BasicManager::UpdateServingMap() {
  // Swaps in the new serving map and waits for in-flight lookups on the old
  // map to finish. Does not block on active ServableHandles.
  serving_map_.Update(managed_map_);
}

BasicManager::ManagedMap::iterator BasicManager::FindHarnessInMap(
    const ServableId& id) {
  const auto range = managed_map_.equal_range(id.name);
  for (auto iter = range.first; iter != range.second; ++iter) {
    if (iter->second->id().version == id.version) {
      return iter;
    }
  }
  return managed_map_.end();
}

absl::Status BasicManager::ManageServableInternal(
    ServableData<std::unique_ptr<Loader>> servable,
    std::function<std::shared_ptr<LoaderHarness>(const ServableId&,
                                                 std::unique_ptr<Loader>)>
        harness_creator) {
  VLOG(1) << "Request to start managing servable " << servable.id();

  mutex_lock l(mu_);

  const auto iter = BasicManager::FindHarnessInMap(servable.id());
  if (iter != managed_map_.end()) {
    return absl::FailedPreconditionError(
        absl::StrCat("This servable is already being managed: ",
                     servable.id().DebugString()));
  }

  std::unique_ptr<Loader> loader;
  if (servable.status().ok()) {
    loader = servable.ConsumeDataOrDie();
  }

  std::shared_ptr<LoaderHarness> harness =
      harness_creator(servable.id(), std::move(loader));
  if (should_retry_model_load_) {
    harness->set_should_retry(should_retry_model_load_);
  }
  if (!servable.status().ok()) {
    harness->Error(servable.status());
  } else {
    PublishOnEventBus({harness->id(), ServableState::ManagerState::kStart,
                       harness->status(), harness->model_type()});
  }
  managed_map_.emplace(servable.id().name, harness);

  return absl::OkStatus();
}

absl::Status BasicManager::ManageServable(
    ServableData<std::unique_ptr<Loader>> servable) {
  return ManageServableInternal(
      std::move(servable),
      [this](const ServableId& id, std::unique_ptr<Loader> loader) {
        return std::make_shared<LoaderHarness>(id, std::move(loader),
                                               harness_options_);
      });
}

absl::Status BasicManager::StopManagingServable(const ServableId& id) {
  VLOG(1) << "Request to stop managing servable " << id;
  mutex_lock l(mu_);
  const auto it = FindHarnessInMap(id);
  if (it == managed_map_.end()) {
    LOG(ERROR) << "Request to delete harness for " << id
               << ", but no such harness found in managed_map_";
    return absl::FailedPreconditionError(
        absl::StrCat("This servable is not being managed: ", id.DebugString()));
  }
  const auto state = it->second->state();
  if (state != LoaderHarness::State::kNew &&
      state != LoaderHarness::State::kError &&
      state != LoaderHarness::State::kDisabled) {
    LOG(ERROR) << "Request to delete harness for " << id
               << ", but it is not in a new or end state. State: " << state;
    return absl::FailedPreconditionError(absl::StrCat(
        "This servable is not in a new or end state and we cannot stop "
        "managing it: ",
        id.DebugString(), " ", LoaderHarness::StateDebugString(state)));
  }
  managed_map_.erase(it);
  return absl::OkStatus();
}

absl::Status BasicManager::GetHealthyHarness(const ServableId& id,
                                             LoaderHarness** harness) {
  // Look up the request servable's harness.
  auto iter = FindHarnessInMap(id);
  if (iter == managed_map_.end()) {
    return absl::NotFoundError(
        absl::StrCat("This servable is not being managed by the manager: ",
                     id.DebugString()));
  }
  TF_RETURN_IF_ERROR(iter->second->status());
  *harness = iter->second.get();
  return absl::OkStatus();
}

std::vector<const Loader*> BasicManager::GetLoadersCurrentlyUsingResources()
    const {
  std::vector<const Loader*> loaders;
  for (const auto& entry : managed_map_) {
    const LoaderHarness& harness = *entry.second;
    bool uses_resources;
    switch (harness.state()) {
      case LoaderHarness::State::kNew:
        uses_resources = false;
        break;
      case LoaderHarness::State::kLoadRequested:
        uses_resources = false;
        break;
      case LoaderHarness::State::kLoadApproved:
        uses_resources = true;
        break;
      case LoaderHarness::State::kLoading:
        uses_resources = true;
        break;
      case LoaderHarness::State::kReady:
        uses_resources = true;
        break;
      case LoaderHarness::State::kQuiescing:
        uses_resources = true;
        break;
      case LoaderHarness::State::kQuiesced:
        uses_resources = true;
        break;
      case LoaderHarness::State::kUnloadRequested:
        uses_resources = true;
        break;
      case LoaderHarness::State::kUnloading:
        uses_resources = true;
        break;
      case LoaderHarness::State::kDisabled:
        uses_resources = false;
        break;
      case LoaderHarness::State::kError:
        uses_resources = false;
        break;
    }
    if (uses_resources) {
      loaders.push_back(harness.loader());
    }
  }
  return loaders;
}

std::vector<std::string> BasicManager::GetManagedServableNames() const {
  mutex_lock l(mu_);

  std::vector<std::string> servable_names;
  for (auto iter = managed_map_.begin(); iter != managed_map_.end();
       iter = managed_map_.equal_range(iter->first).second) {
    servable_names.push_back(iter->first);
  }
  return servable_names;
}

absl::Status BasicManager::ExecuteLoad(LoaderHarness* harness) {
  PublishOnEventBus({harness->id(), ServableState::ManagerState::kLoading,
                     harness->status(), harness->model_type()});
  // We save the id of the harness so that we can publish it after Load(). (We
  // can't query harness again after Load() as it may be deleted by another
  // thread that called StopManagingServable().)
  const ServableId id = harness->id();
  ServableModelType model_type = harness->model_type();
  if (pre_load_hook_) {
    pre_load_hook_(id);
  }

  // We don't hold the lock while calling Load() as it may block.
  const absl::Status status = harness->Load();

  // Whether the load succeeded or failed, flush filesystem caches if there is
  // only one load thread.
  if (flush_filesystem_caches_ && num_load_threads() <= 1) {
    const absl::Status flush_status = Env::Default()->FlushFileSystemCaches();
    if (!flush_status.ok()) {
      LOG(WARNING) << "flushing filesystem caches failed: " << flush_status;
    }
  }

  TF_RETURN_IF_ERROR(status);

  {
    mutex_lock l(mu_);
    UpdateServingMap();
    const auto it = FindHarnessInMap(id);
    if (it != managed_map_.end()) {
      // Re-capture the model type: for any model that implements `Servable`, it
      // is only known after the model is loaded.
      model_type = it->second->model_type();
    }
  }

  PublishOnEventBus({id, ServableState::ManagerState::kAvailable,
                     absl::OkStatus(), model_type});
  return absl::OkStatus();
}

void BasicManager::LoadServable(const ServableId& id,
                                const DoneCallback done_callback) {
  VLOG(1) << "Request to load servable " << id;
  LoadOrUnloadRequest request;
  request.kind = LoadOrUnloadRequest::Kind::kLoad;
  request.servable_id = id;
  LoadOrUnloadServable(request, done_callback);
}

void BasicManager::CancelLoadServableRetry(const ServableId& id) {
  mutex_lock l(mu_);
  LoaderHarness* harness;
  const absl::Status status = GetHealthyHarness(id, &harness);
  if (!status.ok()) {
    return;
  }
  harness->set_should_retry([](absl::Status status) { return false; });
}

absl::Status BasicManager::ExecuteUnload(LoaderHarness* harness) {
  // We save the id of the harness so that we can publish it after Unload(). (We
  // can't query harness again after Unload() as it may be deleted by another
  // thread that called StopManagingServable().)
  const ServableId id = harness->id();
  const ServableModelType model_type = harness->model_type();

  {
    // StartQuiescing() would have been already called.
    mutex_lock l(mu_);
    PublishOnEventBus({id, ServableState::ManagerState::kUnloading,
                       harness->status(), model_type});
    UpdateServingMap();
  }

  // Wait outside mu_ for all active ServableHandles for this specific harness
  // to be released so unrelated loads/unloads are not blocked.
  harness->WaitForNoActiveHandles();
  TF_RETURN_IF_ERROR(harness->DoneQuiescing());

  // We don't hold the lock while calling Unload() as it may block.
  TF_RETURN_IF_ERROR(harness->Unload());
  PublishOnEventBus(
      {id, ServableState::ManagerState::kEnd, absl::OkStatus(), model_type});
  return absl::OkStatus();
}

void BasicManager::UnloadServable(const ServableId& id,
                                  const DoneCallback done_callback) {
  VLOG(1) << "Request to unload servable " << id;
  LoadOrUnloadRequest request;
  request.kind = LoadOrUnloadRequest::Kind::kUnload;
  request.servable_id = id;
  LoadOrUnloadServable(request, done_callback);
}

absl::Status BasicManager::ExecuteLoadOrUnload(
    const LoadOrUnloadRequest& request, LoaderHarness* harness) {
  absl::Status execution_status;
  switch (request.kind) {
    case LoadOrUnloadRequest::Kind::kLoad:
      execution_status = ExecuteLoad(harness);
      break;
    case LoadOrUnloadRequest::Kind::kUnload:
      execution_status = ExecuteUnload(harness);
      break;
  }

  {
    mutex_lock l(mu_);
    --num_ongoing_load_unload_executions_;
    DCHECK_GE(num_ongoing_load_unload_executions_, 0);
    num_ongoing_load_unload_executions_cv_.notify_all();
  }

  return execution_status;
}

void BasicManager::SetNumLoadThreads(const uint32_t num_load_threads) {
  // ThreadPoolExecutor destructor, implicitly calling ThreadPool destructor,
  // waits for all scheduled work to finish. Should we wait within
  // `load_executor_mu_` or outside?
  //
  // When changing `num_load_threads_` from M to N, the effective number of
  // threads changes like this:
  // - From M to 0 then to N, if destruct within lock; or
  // - From M to (up to) M+N then to N, if destruct outside lock.
  // The former is more intuitive when M and N are small (e.g. client intention
  // is inline or single threaded loading), while the latter makes more sense
  // when they are large.
  const uint32_t old_num_threads = num_load_threads_.load();
  if (old_num_threads < 2 || num_load_threads < 2) {  // destruct within lock
    mutex_lock l(load_executor_mu_);
    load_executor_.reset();
    num_load_threads_.store(num_load_threads);
    load_executor_ =
        CreateExecutor(env_, num_load_threads, "BasicManager_Load_ThreadPool");
  } else {  // destruct outside lock
    std::unique_ptr<Executor> old_executor;
    {
      mutex_lock l(load_executor_mu_);
      old_executor = std::move(load_executor_);
      num_load_threads_.store(num_load_threads);
      load_executor_ = CreateExecutor(env_, num_load_threads,
                                      "BasicManager_Load_ThreadPool");
    }
  }
}

uint32_t BasicManager::num_load_threads() const {
  return num_load_threads_.load();
}

void BasicManager::LoadOrUnloadServable(const LoadOrUnloadRequest& request,
                                        DoneCallback done_callback) {
  const absl::Status status = [&]() {
    mutex_lock l(mu_);
    LoaderHarness* harness;
    TF_RETURN_IF_ERROR(GetHealthyHarness(request.servable_id, &harness));
    // Calling {Load,Unload}Request() synchronously here prevents any other
    // concurrent calls to Load/UnloadServable() from proceeding.
    switch (request.kind) {
      case LoadOrUnloadRequest::Kind::kLoad:
        TF_RETURN_IF_ERROR(harness->LoadRequested());
        break;
      case LoadOrUnloadRequest::Kind::kUnload:
        TF_RETURN_IF_ERROR(harness->UnloadRequested());
        break;
    }
    return absl::OkStatus();
  }();
  if (!status.ok()) {
    done_callback(status);
    return;
  }

  switch (request.kind) {
    case LoadOrUnloadRequest::Kind::kLoad: {
      mutex_lock l(load_executor_mu_);
      load_executor_->Schedule([this, request, done_callback]() {
        HandleLoadOrUnloadRequest(request, done_callback);
      });
      break;
    }
    case LoadOrUnloadRequest::Kind::kUnload: {
      unload_executor_->Schedule([this, request, done_callback]() {
        HandleLoadOrUnloadRequest(request, done_callback);
      });
      break;
    }
  }
}

void BasicManager::HandleLoadOrUnloadRequest(const LoadOrUnloadRequest& request,
                                             DoneCallback done_callback) {
  // Decision phase.
  absl::Status decision_status;
  LoaderHarness* harness;
  {
    // We serialize the decision phases of the requests. We will make a decision
    // about the present request before allowing other requests to enter their
    // decision phase. See the .h file for more explanation and rationale.
    mutex_lock l(load_unload_decision_phase_mu_);
    decision_status = ApproveLoadOrUnload(request, &harness);
  }
  if (!decision_status.ok()) {
    done_callback(decision_status);
    return;
  }

  // Execution phase.
  const absl::Status execution_status = ExecuteLoadOrUnload(request, harness);
  done_callback(execution_status);
}

absl::Status BasicManager::ApproveLoadOrUnload(
    const LoadOrUnloadRequest& request, LoaderHarness** harness) {
  mutex_lock l(mu_);

  TF_RETURN_IF_ERROR(GetHealthyHarness(request.servable_id, harness));

  switch (request.kind) {
    case LoadOrUnloadRequest::Kind::kLoad: {
      TF_RETURN_IF_ERROR(ApproveLoad(*harness, &l));
      break;
    }
    case LoadOrUnloadRequest::Kind::kUnload: {
      TF_RETURN_IF_ERROR(ApproveUnload(*harness));
      break;
    }
  }

  ++num_ongoing_load_unload_executions_;

  return absl::OkStatus();
}

absl::Status BasicManager::ApproveLoad(LoaderHarness* harness,
                                       mutex_lock* mu_lock) {
  if (resource_tracker_ != nullptr) {
    // Attempt to reserve resources for the load.
    const absl::Status resource_reservation_status =
        ReserveResources(harness, mu_lock);
    if (!resource_reservation_status.ok()) {
      LOG(WARNING) << resource_reservation_status;
      harness->Error(resource_reservation_status);
      PublishOnEventBus({harness->id(), ServableState::ManagerState::kEnd,
                         resource_reservation_status, harness->model_type()});
      return resource_reservation_status;
    }
  }

  // Transition to state kLoadApproved inside the decision phase. We rely
  // on this state to know whether resources have been reserved in
  // GetLoadersCurrentlyUsingResources().
  TF_RETURN_IF_ERROR(harness->LoadApproved());

  return absl::OkStatus();
}

absl::Status BasicManager::ApproveUnload(LoaderHarness* harness) {
  // Transition to state kQuiescing inside the decision phase, to prevent any
  // concurrent unload requests from executing.
  TF_RETURN_IF_ERROR(harness->StartQuiescing());

  return absl::OkStatus();
}

absl::Status BasicManager::ReserveResources(LoaderHarness* harness,
                                            mutex_lock* mu_lock) {
  while (true) {
    TF_RETURN_IF_ERROR(resource_tracker_->RecomputeUsedResources(
        GetLoadersCurrentlyUsingResources()));
    bool resources_reserved;
    // We retry reserving resources because it may involve transiently failing
    // operations like file-reads.
    const absl::Status reserve_resources_status = Retry(
        absl::StrCat("Reserving resources for servable: ",
                     harness->id().DebugString()),
        harness_options_.max_num_load_retries,
        harness_options_.load_retry_interval_micros,
        [&]() TF_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
          return resource_tracker_->ReserveResources(*harness->loader(),
                                                     &resources_reserved);
        },
        [&](absl::Status status) { return harness->should_retry(status); });
    if (!reserve_resources_status.ok()) {
      return absl::Status(
          reserve_resources_status.code(),
          absl::StrCat(
              "Error while attempting to reserve resources to load servable ",
              harness->id().DebugString(), ": ",
              reserve_resources_status.message()));
    }
    if (resources_reserved) {
      // Woohoo! We got our resources.
      LOG(INFO) << "Successfully reserved resources to load servable "
                << harness->id().DebugString();
      return absl::OkStatus();
    }

    // We weren't able to reserve the resources. See if there are any
    // ongoing load/unload executions that may be temporarily tying up
    // resources.
    if (num_ongoing_load_unload_executions_ == 0) {
      // There are no ongoing load/unloads, so we really are out of
      // resources for this servable.
      return absl::ResourceExhaustedError(
          absl::StrCat("Insufficient resources to load servable ",
                       harness->id().DebugString()));
    } else {
      // Wait until at least one load/unload request finishes, then retry.
      VLOG(1) << "Waiting for another load/unload request to finish";
      num_ongoing_load_unload_executions_cv_.wait(*mu_lock);
    }
  }
}

void BasicManager::PublishOnEventBus(const ServableState& state) {
  if (servable_event_bus_ != nullptr) {
    servable_event_bus_->Publish(state);
  }
}

}  // namespace serving
}  // namespace tensorflow
