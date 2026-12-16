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

#ifndef TENSORFLOW_SERVING_CORE_LOADER_HARNESS_H_
#define TENSORFLOW_SERVING_CORE_LOADER_HARNESS_H_

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

#include "absl/status/status.h"
#include "absl/synchronization/notification.h"
#include "absl/types/optional.h"
#include "tensorflow/core/lib/core/status.h"
#include "tensorflow/core/platform/logging.h"
#include "tensorflow/core/platform/macros.h"
#include "tensorflow/core/platform/mutex.h"
#include "tensorflow/core/platform/thread_annotations.h"
#include "tensorflow/core/platform/types.h"
#include "tensorflow_serving/core/loader.h"
#include "tensorflow_serving/core/servable_id.h"
#include "tensorflow_serving/core/servable_model_type.h"
#include "tensorflow_serving/servables/tensorflow/servable.h"

namespace tensorflow {
namespace serving {

// START_SKIP_DOXYGEN
// Forward-declaration for the use in LoaderHarness.
template <typename T>
struct ServableStateSnapshot;
// END_SKIP_DOXYGEN

/// LoaderHarness is a widget the Manager uses to hold on to and talk to a
/// Loader while it owns it. It tracks the overall state of a Servable such that
/// Manager can determine which state transitions to make at what times.
///
/// A manager implementation can also add some additional state with each
/// harness. For example, a manager could put ACL or lifecycle metadata here.
/// The ownership is maintained by the harness.
///
/// This class is thread-safe.
class LoaderHarness final {
 public:
  /// State of the underlying servable, from the perspective of the
  /// LoaderHarness and for the purpose of communication between it and a
  /// Manager. Not equivalent to the semantic servable states in
  /// servable_state.h.
  ///
  /// Valid transitions:
  /// kNew-->kLoading-->kReady-->kQuiescing-->kQuiesced-->kUnloading-->kDisabled
  /// as well as: any_state-->kError.
  enum class State {
    /// Initial state.
    kNew,

    /// The manager has been requested to load this servable.
    kLoadRequested,

    /// The servable has been approved for loading, e.g. resources have been set
    /// aside for it.
    kLoadApproved,

    /// 'loader_->Load()' has been called.
    kLoading,

    /// 'loader_->Load()' has succeeded.
    kReady,

    /// The manager has been requested to unload this servable.
    kUnloadRequested,

    /// The servable is going to be made unavailable for serving.
    kQuiescing,

    /// The servable has been made unavailable for serving.
    kQuiesced,

    /// 'loader_->Unload()' has been called.
    kUnloading,

    /// 'loader_->Unload()' has finished.
    kDisabled,

    /// An error has occurred, either during 'loader_->Load()' or outside of the
    /// harness (and was reported to the harness via a call to Error()).
    kError
  };

  /// Options to configure a LoaderHarness.
  struct Options {
    Options() {}

    /// Maximum number of times we retry loading a servable, after the first
    /// failure, before we give up.
    uint32 max_num_load_retries = 0;

    /// The interval, in microseconds, between each servable load retry.
    uint64_t load_retry_interval_micros = 0;

    /// An (optional) function to call upon transitioning to state kError.
    std::function<void(const ServableId& id, ServableModelType model_type,
                       const Status& error)>
        error_callback;
  };

  LoaderHarness(const ServableId& id, std::unique_ptr<Loader> loader,
                const Options& options = Options());

  /// Constructor to create a harness with additional state, which a manager
  /// needs.
  template <typename T>
  LoaderHarness(const ServableId& id, std::unique_ptr<Loader> loader,
                std::unique_ptr<T> additional_state,
                const Options& options = Options())
      : id_(id),
        loader_(std::move(loader)),
        additional_state_(std::move(additional_state)),
        options_(options),
        should_retry_([&](absl::Status status) { return true; }) {}

  /// Legal to destruct iff current state is one of kNew, kDisabled or kError.
  /// Check-fails if violated.
  ~LoaderHarness();

  /// Returns the identifier of underlying Servable.
  ServableId id() const { return id_; }

  /// Returns the model type of underlying Servable, or kUnspecified if the
  /// underlying model type cannot be determined.
  ServableModelType model_type() const {
    if (loader_ == nullptr) {
      return ServableModelType::kUnspecified;
    }
    return loader_->model_type();
  }

  /// Returns the current state of underlying Servable.
  State state() const TF_LOCKS_EXCLUDED(mu_);

  /// Returns a pointer to the wrapped loader.
  /// Ownership remains with this class.
  Loader* loader() const { return loader_.get(); }

  /// Returns the current overall state snapshot of the underlying Servable.
  template <typename T = std::nullptr_t>
  ServableStateSnapshot<T> loader_state_snapshot() const TF_LOCKS_EXCLUDED(mu_);

  /// Transitions the state of the harness to kLoadRequested iff its current
  /// state is kNew. The test-and-change is done transactionally, so this method
  /// can be used to ensure that at most one Load() request can proceed.
  Status LoadRequested() TF_LOCKS_EXCLUDED(mu_);

  /// Transitions to kLoadApproved.
  ///
  /// REQUIRES: State is kLoadRequested when called. Otherwise DCHECK-fails,
  /// transitions to state kError and invokes 'options_.error_callback'.
  Status LoadApproved() TF_LOCKS_EXCLUDED(mu_);

  /// Transitions to kLoading, delegates to Servable::Load(), then transitions
  /// either to kReady if Load() succeeds, or to kError (and invokes 'options_.
  /// error_callback') if Load() fails. This call may take a long time.
  ///
  /// We retry the Servable::Load() according to the options set during
  /// construction of this class. We stop retrying and give up if 1. we have
  /// reached max_num_load_retries or, 2. if cancel_load() is set to true.
  ///
  /// REQUIRES: State is kLoadApproved when called. Otherwise DCHECK-fails,
  /// transitions to state kError and invokes 'options_.error_callback'.
  Status Load() TF_LOCKS_EXCLUDED(mu_);

  /// Transitions the state of the harness to kUnloadRequested iff its current
  /// state is kReady. The test-and-change is done transactionally, so this
  /// method can be used to ensure that at most one Load() request can proceed.
  Status UnloadRequested() TF_LOCKS_EXCLUDED(mu_);

  /// Sets the retry behavior for the servable using a function which accepts
  /// the status of the last load attempt and returns a boolean. If the boolean
  /// is false, we cancel the next retry. This is best-effort, and does not
  /// preempt a Load() which is already happening, only subsequent calls.
  ///
  /// If the retries are cancelled, the servable goes into a state dependent on
  /// the last Load() called on it. If the last Load() was successful, it will
  /// be in state kReady, else in kError.
  void set_should_retry(std::function<bool(absl::Status)> should_retry)
      TF_LOCKS_EXCLUDED(mu_);

  /// Returns true if the servable should be retried.
  bool should_retry(absl::Status status) TF_LOCKS_EXCLUDED(mu_);

  /// Transitions to kUnloading, delegates to Servable::Unload(), then
  /// transitions to kDisabled when Unload() is done.
  ///
  /// REQUIRES: State is kQuiesced when called. Otherwise DCHECK-fails,
  /// transitions to state kError and invokes 'options_.error_callback'.
  Status Unload() TF_LOCKS_EXCLUDED(mu_);

  /// Transitions the state to kQuiescing, which means that we would like to not
  /// give out any more handles to this servable.
  ///
  /// REQUIRES: State is kUnloadRequested when called. Otherwise DCHECK-fails,
  /// transitions to state kError and invokes 'options_.error_callback'.
  Status StartQuiescing() TF_LOCKS_EXCLUDED(mu_);

  /// Transitions the state to kQuiesced, which means that there are no more
  /// live handles to this servable available in the frontend. At this point, we
  /// can unload this object.
  ///
  /// REQUIRES: State is kQuiescing when called. Otherwise DCHECK-fails,
  /// transitions to state kError and invokes 'options_.error_callback'.
  Status DoneQuiescing() TF_LOCKS_EXCLUDED(mu_);

  /// Move-only RAII guard tracking a live ServableHandle acquired for a
  /// LoaderHarness. Releases the harness's sharded active-handle count on
  /// destruction.
  class ActiveHandleGuard final {
   public:
    ActiveHandleGuard(const ActiveHandleGuard&) = delete;
    ActiveHandleGuard& operator=(const ActiveHandleGuard&) = delete;

    ActiveHandleGuard(ActiveHandleGuard&& other) noexcept
        : harness_(other.harness_), stripe_(other.stripe_) {
      other.harness_ = nullptr;
    }

    ActiveHandleGuard& operator=(ActiveHandleGuard&& other) noexcept {
      if (this != &other) {
        if (harness_ != nullptr) {
          harness_->ReleaseHandle(stripe_);
        }
        harness_ = other.harness_;
        stripe_ = other.stripe_;
        other.harness_ = nullptr;
      }
      return *this;
    }

    ~ActiveHandleGuard() {
      if (harness_ != nullptr) {
        harness_->ReleaseHandle(stripe_);
      }
    }

    const LoaderHarness* harness() const { return harness_; }

   private:
    friend class LoaderHarness;
    ActiveHandleGuard(const LoaderHarness* harness, size_t stripe)
        : harness_(harness), stripe_(stripe) {}

    const LoaderHarness* harness_;
    size_t stripe_;
  };

  /// Records that a live ServableHandle has been acquired for this harness and
  /// returns an RAII guard that releases the handle count on destruction.
  ActiveHandleGuard AcquireHandle() const {
    const size_t stripe = ThreadHandleStripe();
    handle_stripes_[stripe].count.fetch_add(1, std::memory_order_relaxed);
    return ActiveHandleGuard(this, stripe);
  }

  /// Blocks until all ServableHandles acquired for this harness have been
  /// released.
  ///
  /// REQUIRES: Must be called at most once, and only after no further
  /// AcquireHandle() calls can occur for this harness (e.g. after it has been
  /// removed from the serving map and all readers of the previous map have
  /// finished).
  void WaitForNoActiveHandles() {
    CHECK(!wait_started_.exchange(true, std::memory_order_acq_rel))  // Crash OK
        << "WaitForNoActiveHandles() must be called at most once for " << id_;
    int64_t drained = 1;  // +1 for WaitForNoActiveHandles() itself.
    for (size_t s = 0; s < kNumHandleStripes; ++s) {
      if (handle_stripes_[s].count.fetch_sub(1, std::memory_order_acq_rel) ==
          1) {
        ++drained;
      }
    }
    if (active_stripes_.fetch_sub(drained, std::memory_order_acq_rel) >
        drained) {
      no_active_handles_.WaitForNotification();
    }
  }

  /// Transitions the state to kError and invokes 'options_.error_callback'.
  void Error(const Status& status) TF_LOCKS_EXCLUDED(mu_);

  /// Whether anything has gone wrong with this servable. If state is kError,
  /// this will be non-OK. If not OK, the error could be something that occurred
  /// in a Source or SourceAdapter, in the Loader, in the Manager, or elsewhere.
  /// All errors pertaining to the servable are reported here, regardless of
  /// origin.
  Status status() const TF_LOCKS_EXCLUDED(mu_);

  /// Gets the additional state. Returns nullptr if the type mismatches or if it
  /// wasn't set.
  template <typename T>
  T* additional_state() {
    return additional_state_.get<T>();
  }

  static string StateDebugString(State state);

 private:
  // Transitions the state to kError and invokes 'options_.error_callback'.
  // Private method to be used when we want to set an error from another method
  // in this class, where mu_ is already held.
  void ErrorInternal(const Status& status) TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Expects 'state_' to equal 'from', and if so transitions it to 'to'. If not,
  // DCHECK-fails, calls ErrorInternal() with a suitable error and returns the
  // same error.
  Status TransitionState(State from, State to) TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  Status UnloadInternal(State from_state) TF_LOCKS_EXCLUDED(mu_);
  Status UnloadDueToCancelledLoad() TF_LOCKS_EXCLUDED(mu_);

  const ServableId id_;
  const std::unique_ptr<Loader> loader_;
  // Additional state that the manager uses.
  const UniqueAnyPtr additional_state_;
  const Options options_;
  mutable mutex mu_;
  State state_ TF_GUARDED_BY(mu_) = State::kNew;
  // If state_ is kError, this will be non-OK.
  Status status_ TF_GUARDED_BY(mu_);
  // The retry policy for the servable. If the function returns false, we cancel
  // the next retry. This does not affect the current load action already
  // running.
  // There is no retry if the last action was successful.
  std::function<bool(absl::Status)> should_retry_ TF_GUARDED_BY(mu_);

  static constexpr size_t kNumHandleStripes = 64;
  static_assert((kNumHandleStripes & (kNumHandleStripes - 1)) == 0,
                "kNumHandleStripes must be a power of 2");

  // Assigns each thread a deterministic stripe index without syscalls.
  static size_t ThreadHandleStripe() {
    static std::atomic<size_t> next_stripe{0};
    thread_local const size_t kStripe =
        next_stripe.fetch_add(1, std::memory_order_relaxed) &
        (kNumHandleStripes - 1);
    return kStripe;
  }

  // Each stripe sits on its own cache line to avoid cross-core contention
  // during concurrent GetServableHandle() calls. Initialized to 1 (bias for
  // "not yet quiescing") so ReleaseHandle() never touches active_stripes_ on
  // the serving hot path.
  struct alignas(64) HandleStripe {
    std::atomic<int64_t> count{1};
  };

  // Records that a live ServableHandle for this harness has been destroyed.
  void ReleaseHandle(size_t stripe) const {
    DCHECK_LT(stripe, kNumHandleStripes);
    if (handle_stripes_[stripe].count.fetch_sub(1, std::memory_order_acq_rel) ==
        1) {
      if (active_stripes_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        no_active_handles_.Notify();
      }
    }
  }

  mutable std::array<HandleStripe, kNumHandleStripes> handle_stripes_;
  // Number of undrained stripes plus 1 for WaitForNoActiveHandles() itself.
  // Reaches 0 when WaitForNoActiveHandles() has drained all stripes and every
  // live handle acquired before quiescing has been released.
  alignas(64) mutable std::atomic<int64_t> active_stripes_{kNumHandleStripes +
                                                           1};
  std::atomic<bool> wait_started_{false};
  mutable absl::Notification no_active_handles_;

  TF_DISALLOW_COPY_AND_ASSIGN(LoaderHarness);
};

// START_SKIP_DOXYGEN

// A snapshot of a servable's state and aspiredness, from the LoaderHarness's
// perspective.
template <typename T = std::nullptr_t>
struct ServableStateSnapshot final {
  ServableId id;
  LoaderHarness::State state;
  absl::optional<T> additional_state;
};

template <typename T>
inline bool operator==(const ServableStateSnapshot<T>& a,
                       const ServableStateSnapshot<T>& b) {
  return a.id == b.id && a.state == b.state &&
         a.additional_state == b.additional_state;
}

template <typename T>
inline bool operator!=(const ServableStateSnapshot<T>& a,
                       const ServableStateSnapshot<T>& b) {
  return !(a == b);
}

inline std::ostream& operator<<(std::ostream& os, LoaderHarness::State state) {
  os << LoaderHarness::StateDebugString(state);
  return os;
}

////
// Implementation details. API readers may skip.
////

template <typename T>
ServableStateSnapshot<T> LoaderHarness::loader_state_snapshot() const {
  mutex_lock l(mu_);
  if (additional_state_.get<T>() == nullptr) {
    return {id_, state_, {}};
  } else {
    return {id_, state_, {*additional_state_.get<T>()}};
  }
}

// Specialization for std::nullptr_t.
//
// We mark this inline to follow ODR.
template <>
inline ServableStateSnapshot<std::nullptr_t>
LoaderHarness::loader_state_snapshot() const {
  mutex_lock l(mu_);
  return {id_, state_, {}};
}

// END_SKIP_DOXYGEN

}  // namespace serving
}  // namespace tensorflow

#endif  // TENSORFLOW_SERVING_CORE_LOADER_HARNESS_H_
