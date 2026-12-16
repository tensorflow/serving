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
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/synchronization/barrier.h"
#include "absl/synchronization/notification.h"
#include "absl/types/optional.h"
#include "tensorflow/core/lib/core/errors.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/lib/strings/strcat.h"
#include "tensorflow/core/platform/errors.h"
#include "tensorflow/core/platform/null_file_system.h"
#include "tensorflow/core/protobuf/error_codes.pb.h"
#include "tensorflow_serving/core/servable_state_monitor.h"
#include "tensorflow_serving/core/test_util/availability_test_util.h"
#include "tensorflow_serving/core/test_util/fake_loader.h"
#include "tensorflow_serving/core/test_util/manager_test_util.h"
#include "tensorflow_serving/core/test_util/mock_loader.h"
#include "tensorflow_serving/util/any_ptr.h"
#include "tensorflow_serving/util/event_bus.h"
#include "tensorflow_serving/util/threadpool_executor.h"

namespace tensorflow {
namespace serving {
namespace {

using test_util::FakeLoader;
using test_util::WaitUntilServableManagerStateIsOneOf;
using ::testing::_;
using ::testing::AnyOf;
using ::testing::HasSubstr;
using ::testing::InSequence;
using ::testing::Invoke;
using ::testing::InvokeWithoutArgs;
using ::testing::MockFunction;
using ::testing::NiceMock;
using ::testing::Return;
using ::testing::UnorderedElementsAre;
using ::testing::UnorderedElementsAreArray;

constexpr char kServableName[] = "kServableName";
constexpr char kServableName2[] = "kServableName2";
constexpr char kServableName3[] = "kServableName3";

constexpr int kNumVersionsPerServable = 2;

constexpr int kNumThreads = 10;

MATCHER_P(EqualsServableState, servable_state, servable_state.DebugString()) {
  if (arg == servable_state) {
    return true;
  }
  *result_listener << arg.DebugString();
  return false;
}

// Creates a ServableData around a FakeLoader.
ServableData<std::unique_ptr<Loader>> CreateServable(
    const ServableId& id, const absl::Status load_status = absl::OkStatus()) {
  std::unique_ptr<Loader> loader(new FakeLoader(id.version, load_status));
  return CreateServableData(id, std::move(loader));
}

// We parameterize this test with the number of load & unload threads. (Zero
// means use an in-line executor instead of a thread pool.)
struct ThreadPoolSizes {
  uint64_t num_load_threads;
  uint64_t num_unload_threads;
};
class BasicManagerTest : public ::testing::TestWithParam<ThreadPoolSizes> {
 protected:
  BasicManagerTest()
      : thread_pool_sizes_(GetParam()),
        servable_event_bus_(EventBus<ServableState>::CreateEventBus()),
        servable_state_monitor_(servable_event_bus_.get()) {
    BasicManager::Options options;
    options.num_load_threads = thread_pool_sizes_.num_load_threads;
    options.num_unload_threads = thread_pool_sizes_.num_unload_threads;
    options.servable_event_bus = servable_event_bus_.get();
    options.max_num_load_retries = 10;
    options.load_retry_interval_micros = 0;
    CHECK_OK(BasicManager::Create(std::move(options), &basic_manager_));
  }

  void SetUp() override {
    // We load the manager with two different servable streams, each with two
    // versions 0 and 1.
    std::set<ServableId> loaded_servables;
    for (const char* servable_name : {kServableName, kServableName2}) {
      for (int i = 1; i <= kNumVersionsPerServable; ++i) {
        const ServableId id = {servable_name, i};
        TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id)));
        basic_manager_->LoadServable(
            id, [](const absl::Status& status) { TF_ASSERT_OK(status); });
        loaded_servables.insert(id);
      }
    }
    for (const ServableId& loaded_servable : loaded_servables) {
      WaitUntilServableManagerStateIsOneOf(
          servable_state_monitor_, loaded_servable,
          {ServableState::ManagerState::kAvailable});
    }
  }

  ThreadPoolSizes thread_pool_sizes_;
  std::shared_ptr<EventBus<ServableState>> servable_event_bus_;
  ServableStateMonitor servable_state_monitor_;
  std::unique_ptr<BasicManager> basic_manager_;
};

INSTANTIATE_TEST_CASE_P(
    WithOrWithoutThreadPools, BasicManagerTest,
    ::testing::Values(
        ThreadPoolSizes{0, 0} /* without load or unload threadpools */,
        ThreadPoolSizes{2, 0} /* with just a load threadpool */,
        ThreadPoolSizes{0, 2} /* with just an unload threadpool */,
        ThreadPoolSizes{4, 4} /* with load and unload threadpools */));

TEST_P(BasicManagerTest, ServableHandleNotFoundMissingLoaderName) {
  ServableHandle<int64_t> handle;
  const absl::Status status = basic_manager_->GetServableHandle(
      ServableRequest::Latest(absl::StrCat(kServableName, "missing")), &handle);
  ASSERT_FALSE(status.ok()) << status;
  EXPECT_EQ(error::NOT_FOUND, status.code());
}

TEST_P(BasicManagerTest, ServableHandleNotFoundMissingVersion) {
  // This version is missing.
  const int64_t missing_version = 100;
  ServableHandle<int64_t> handle;
  const absl::Status status = basic_manager_->GetServableHandle(
      ServableRequest::Specific(kServableName, missing_version), &handle);
  ASSERT_FALSE(status.ok()) << status;
  EXPECT_EQ(error::NOT_FOUND, status.code());
}

TEST_P(BasicManagerTest, ServableHandleEarliest) {
  ASSERT_GT(kNumVersionsPerServable, 1);
  ServableHandle<int64_t> handle;
  const absl::Status status = basic_manager_->GetServableHandle(
      ServableRequest::Earliest(kServableName), &handle);
  TF_ASSERT_OK(status);
  EXPECT_EQ(1, *handle);
}

TEST_P(BasicManagerTest, ServableHandleLatest) {
  const ServableId id = {kServableName, kNumVersionsPerServable + 1};
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id)));
  basic_manager_->LoadServable(
      id, [](const absl::Status& status) { TF_ASSERT_OK(status); });
  WaitUntilServableManagerStateIsOneOf(
      servable_state_monitor_, id, {ServableState::ManagerState::kAvailable});

  ServableHandle<int64_t> handle;
  const absl::Status status = basic_manager_->GetServableHandle(
      ServableRequest::Latest(kServableName), &handle);
  TF_ASSERT_OK(status);
  EXPECT_EQ(kNumVersionsPerServable + 1, *handle);
}

TEST_P(BasicManagerTest, AlreadyManagedError) {
  const ServableId id = {"banana", 42};
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id)));
  EXPECT_FALSE(basic_manager_->ManageServable(CreateServable(id)).ok());
}

// Tests the case where the latest version of a servable available is 0.
TEST_P(BasicManagerTest, ServableHandleLatestVersionIsZero) {
  const ServableId id = {kServableName3, 1};
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id)));
  basic_manager_->LoadServable(
      id, [](const absl::Status& status) { TF_ASSERT_OK(status); });
  WaitUntilServableManagerStateIsOneOf(
      servable_state_monitor_, id, {ServableState::ManagerState::kAvailable});

  ServableHandle<int64_t> handle;
  const absl::Status status = basic_manager_->GetServableHandle(
      ServableRequest::Latest(kServableName3), &handle);
  TF_ASSERT_OK(status);
  EXPECT_EQ(1, *handle);
  EXPECT_EQ(id, handle.id());
}

TEST_P(BasicManagerTest, StopManagingUnknownId) {
  const ServableId id = {kServableName3, 1};
  EXPECT_FALSE(basic_manager_->StopManagingServable(id).ok());
}

TEST_P(BasicManagerTest, StopManagingActiveServable) {
  const ServableId id = {kServableName3, 1};
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id)));
  basic_manager_->LoadServable(
      id, [](const absl::Status& status) { TF_EXPECT_OK(status); });
  WaitUntilServableManagerStateIsOneOf(
      servable_state_monitor_, id, {ServableState::ManagerState::kAvailable});
  EXPECT_FALSE(basic_manager_->StopManagingServable(id).ok());
}

TEST_P(BasicManagerTest, StopManagingDisabledServable) {
  const ServableId id = {kServableName3, 1};
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id)));
  basic_manager_->LoadServable(
      id, [](const absl::Status& status) { TF_EXPECT_OK(status); });
  WaitUntilServableManagerStateIsOneOf(
      servable_state_monitor_, id, {ServableState::ManagerState::kAvailable});
  basic_manager_->UnloadServable(
      id, [](const absl::Status& status) { TF_EXPECT_OK(status); });
  WaitUntilServableManagerStateIsOneOf(servable_state_monitor_, id,
                                       {ServableState::ManagerState::kEnd});
  const absl::optional<ServableStateSnapshot<>> snapshot =
      basic_manager_->GetManagedServableStateSnapshot(id);
  EXPECT_EQ(LoaderHarness::State::kDisabled, snapshot->state);
  const ServableState expected_state = {id, ServableState::ManagerState::kEnd,
                                        absl::OkStatus()};
  EXPECT_THAT(*servable_state_monitor_.GetState(id),
              EqualsServableState(expected_state));

  TF_ASSERT_OK(basic_manager_->StopManagingServable(id));
  EXPECT_FALSE(basic_manager_->GetManagedServableStateSnapshot(id));
}

TEST_P(BasicManagerTest, DontStopManagingOnError) {
  const ServableId id = {kServableName, 7};
  const absl::Status error_status = absl::InternalError("An error.");
  std::unique_ptr<Loader> loader(new FakeLoader(7, error_status));
  TF_ASSERT_OK(basic_manager_->ManageServable({id, std::move(loader)}));
  basic_manager_->LoadServable(id, [error_status](const absl::Status& status) {
    EXPECT_EQ(error_status, status);
  });
  WaitUntilServableManagerStateIsOneOf(servable_state_monitor_, id,
                                       {ServableState::ManagerState::kEnd});
  const absl::optional<ServableStateSnapshot<>> snapshot =
      basic_manager_->GetManagedServableStateSnapshot(id);
  EXPECT_EQ(LoaderHarness::State::kError, snapshot->state);
  const ServableState expected_error_state = {
      id, ServableState::ManagerState::kEnd, error_status};
  EXPECT_THAT(*servable_state_monitor_.GetState(id),
              EqualsServableState(expected_error_state));
}

TEST_P(BasicManagerTest, ServableHandleSpecificVersion) {
  ServableHandle<int64_t> handle;
  const ServableId id = {kServableName2, 1};
  const absl::Status status =
      basic_manager_->GetServableHandle(ServableRequest::FromId(id), &handle);
  TF_ASSERT_OK(status);
  EXPECT_EQ(1, *handle);
  EXPECT_EQ(id, handle.id());
}

// Tests an edge-case when the serving map is updated and the last version of a
// stream is not in kReady state.
TEST_P(BasicManagerTest, UpdateServingMapServableHandleLatest) {
  // Using kServableName3 which doesn't have any servables loaded in the
  // manager, as opposed to kServableName which already has 2 loaded.
  const ServableId id0 = {kServableName3, 0};
  // Servable is int64_t with value 0.
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id0)));
  basic_manager_->LoadServable(
      id0, [](const absl::Status& status) { TF_ASSERT_OK(status); });
  WaitUntilServableManagerStateIsOneOf(
      servable_state_monitor_, id0, {ServableState::ManagerState::kAvailable});

  test_util::MockLoader* notify_to_unload = new NiceMock<test_util::MockLoader>;
  // Don't make it const otherwise servable types will mismatch: const int64_t
  // vs int64.
  int64_t servable = 1;
  ON_CALL(*notify_to_unload, servable())
      .WillByDefault(Return(AnyPtr(&servable)));
  ON_CALL(*notify_to_unload, EstimateResources(_))
      .WillByDefault(Return(absl::OkStatus()));
  ON_CALL(*notify_to_unload, LoadWithMetadata(Loader::Metadata{id0}))
      .WillByDefault(Return(absl::OkStatus()));
  const ServableId id1 = {kServableName3, 1};
  TF_ASSERT_OK(basic_manager_->ManageServable(
      {id1, std::unique_ptr<Loader>(notify_to_unload)}));
  basic_manager_->LoadServable(
      id1, [](const absl::Status& status) { TF_ASSERT_OK(status); });
  WaitUntilServableManagerStateIsOneOf(
      servable_state_monitor_, id1, {ServableState::ManagerState::kAvailable});

  // We have loaded both versions 0 and 1 of kServableName3, so the latest
  // handle should be that of v1.
  {
    ServableHandle<int64_t> handle;
    const absl::Status status = basic_manager_->GetServableHandle(
        ServableRequest::Latest(kServableName3), &handle);
    TF_ASSERT_OK(status);
    EXPECT_EQ(id1, handle.id());
  }

  // We will now try to unload v1, but we only allow it to move out from kReady
  // state, and not complete the unload. Also, after it moves out from kReady,
  // the serving map is also updated, so v0 would be the latest.
  absl::Notification unload_started;
  absl::Notification finish_unload;
  EXPECT_CALL(*notify_to_unload, Unload()).WillOnce([&]() {
    unload_started.Notify();
    finish_unload.WaitForNotification();
  });
  absl::Notification unload_finished;
  std::unique_ptr<Thread> unload_last_servable(
      Env::Default()->StartThread({}, "UnloadLastServable", [&]() {
        basic_manager_->UnloadServable(id1, [&](const absl::Status& status) {
          TF_EXPECT_OK(status);
          unload_finished.Notify();
        });
      }));
  unload_started.WaitForNotification();

  // Servable map should just have {kServableName3, 0} at this point.
  {
    ServableHandle<int64_t> handle;
    const absl::Status status = basic_manager_->GetServableHandle(
        ServableRequest::Latest(kServableName3), &handle);
    TF_EXPECT_OK(status);
    EXPECT_EQ(id0, handle.id());
  }
  finish_unload.Notify();
  // We have to ensure that the unload has finished completely, otherwise the
  // address of the notifications could be invalid in the load when we exit from
  // this scope.
  unload_finished.WaitForNotification();
}

TEST_P(BasicManagerTest, ListAvailableServableIds) {
  const std::vector<ServableId> expected_before = {{kServableName, 1},
                                                   {kServableName, 2},
                                                   {kServableName2, 1},
                                                   {kServableName2, 2}};
  EXPECT_THAT(basic_manager_->ListAvailableServableIds(),
              UnorderedElementsAreArray(expected_before));

  // Set stream kServableName to have servables 7 and unload 0 & 1, but 7 errors
  // on load, so never moves to a loaded state.
  const ServableId id = {kServableName, 7};
  std::unique_ptr<Loader> loader(
      new FakeLoader(7, absl::InternalError("An error.")));
  TF_ASSERT_OK(basic_manager_->ManageServable(
      CreateServableData(id, std::move(loader))));
  basic_manager_->LoadServable(id, [](const absl::Status& status) {
    EXPECT_EQ(absl::InternalError("An error."), status);
  });
  basic_manager_->UnloadServable(
      {kServableName, 1},
      [](const absl::Status& status) { TF_ASSERT_OK(status); });
  basic_manager_->UnloadServable(
      {kServableName, 2},
      [](const absl::Status& status) { TF_ASSERT_OK(status); });
  WaitUntilServableManagerStateIsOneOf(servable_state_monitor_, id,
                                       {ServableState::ManagerState::kEnd});
  WaitUntilServableManagerStateIsOneOf(servable_state_monitor_,
                                       {kServableName, 1},
                                       {ServableState::ManagerState::kEnd});
  WaitUntilServableManagerStateIsOneOf(servable_state_monitor_,
                                       {kServableName, 2},
                                       {ServableState::ManagerState::kEnd});

  const std::vector<ServableId> expected_after = {{kServableName2, 1},
                                                  {kServableName2, 2}};
  EXPECT_THAT(basic_manager_->ListAvailableServableIds(),
              UnorderedElementsAreArray(expected_after));
}

TEST_P(BasicManagerTest, GetAvailableServableHandles) {
  // Scoped to destruct handles at the end of it.
  {
    const std::map<ServableId, ServableHandle<int64_t>> handles_before =
        basic_manager_->GetAvailableServableHandles<int64_t>();
    ASSERT_EQ(kNumVersionsPerServable * 2, handles_before.size());

    const std::vector<ServableId> expected_ids_before = {{kServableName, 1},
                                                         {kServableName, 2},
                                                         {kServableName2, 1},
                                                         {kServableName2, 2}};
    for (const ServableId& expected_id : expected_ids_before) {
      const auto found_it = handles_before.find(expected_id);
      ASSERT_TRUE(found_it != handles_before.end());
      EXPECT_EQ(expected_id.version, *found_it->second);
    }
  }

  // Set stream kServableName to have servables 7 and unload 0 & 1, but 7 errors
  // on load, so never moves to a loaded state.
  const ServableId id = {kServableName, 7};
  std::unique_ptr<Loader> loader(
      new FakeLoader(7, absl::InternalError("An error.")));
  TF_ASSERT_OK(basic_manager_->ManageServable(
      CreateServableData(id, std::move(loader))));
  basic_manager_->LoadServable(id, [](const absl::Status& status) {
    EXPECT_EQ(absl::InternalError("An error."), status);
  });
  basic_manager_->UnloadServable(
      {kServableName, 1},
      [](const absl::Status& status) { TF_ASSERT_OK(status); });
  basic_manager_->UnloadServable(
      {kServableName, 2},
      [](const absl::Status& status) { TF_ASSERT_OK(status); });
  WaitUntilServableManagerStateIsOneOf(servable_state_monitor_, id,
                                       {ServableState::ManagerState::kEnd});
  WaitUntilServableManagerStateIsOneOf(servable_state_monitor_,
                                       {kServableName, 1},
                                       {ServableState::ManagerState::kEnd});
  WaitUntilServableManagerStateIsOneOf(servable_state_monitor_,
                                       {kServableName, 2},
                                       {ServableState::ManagerState::kEnd});

  {
    const std::map<ServableId, ServableHandle<int64_t>> handles_after =
        basic_manager_->GetAvailableServableHandles<int64_t>();
    ASSERT_EQ(kNumVersionsPerServable, handles_after.size());

    const std::vector<ServableId> expected_ids_after = {{kServableName2, 1},
                                                        {kServableName2, 2}};
    for (const ServableId& expected_id : expected_ids_after) {
      const auto found_it = handles_after.find(expected_id);
      ASSERT_TRUE(found_it != handles_after.end());
      EXPECT_EQ(expected_id.version, *found_it->second);
    }
  }
}

TEST_P(BasicManagerTest, GetAvailableServableHandlesWrongType) {
  const std::map<ServableId, ServableHandle<int>> wrong_type_handles =
      basic_manager_->GetAvailableServableHandles<int>();
  EXPECT_EQ(0, wrong_type_handles.size());
}

TEST_P(BasicManagerTest, GetManagedServableNames) {
  EXPECT_THAT(basic_manager_->GetManagedServableNames(),
              UnorderedElementsAre(kServableName, kServableName2));
}

TEST_P(BasicManagerTest,
       GetManagedServableStateSnapshotWithoutAdditionalState) {
  const std::vector<ServableStateSnapshot<>> expected = {
      {{kServableName, 1}, LoaderHarness::State::kReady, {}},
      {{kServableName, 2}, LoaderHarness::State::kReady, {}}};
  EXPECT_THAT(basic_manager_->GetManagedServableStateSnapshots(kServableName),
              UnorderedElementsAreArray(expected));
}

TEST_P(BasicManagerTest, GetManagedServableStateSnapshot) {
  // Check servable state snapshot corresponding to a servable-id that is in
  // ready state.
  const ServableId id_ready = {kServableName, 1};
  const absl::optional<ServableStateSnapshot<>> actual_ready_snapshot =
      basic_manager_->GetManagedServableStateSnapshot(id_ready);
  EXPECT_TRUE(actual_ready_snapshot);
  const ServableStateSnapshot<> expected_ready_snapshot = {
      id_ready, LoaderHarness::State::kReady, {}};
  EXPECT_EQ(actual_ready_snapshot, expected_ready_snapshot);

  // Check servable state snapshot corresponding to a servable-id that is not
  // managed by the basic-manager.
  const ServableId id_notmanaged = {kServableName, 8};
  EXPECT_FALSE(basic_manager_->GetManagedServableStateSnapshot(id_notmanaged));
}

TEST_P(BasicManagerTest, GetManagedServableStateSnapshotsWithAdditionalState) {
  CHECK_OK(basic_manager_->ManageServableWithAdditionalState(
      CreateServable({kServableName3, 0}), std::unique_ptr<int>(new int(0))));
  CHECK_OK(basic_manager_->ManageServableWithAdditionalState(
      CreateServable({kServableName3, 1}), std::unique_ptr<int>(new int(1))));
  const std::vector<ServableStateSnapshot<int>> expected = {
      {{kServableName3, 0}, LoaderHarness::State::kNew, {0}},
      {{kServableName3, 1}, LoaderHarness::State::kNew, {1}}};
  EXPECT_THAT(
      basic_manager_->GetManagedServableStateSnapshots<int>(kServableName3),
      UnorderedElementsAreArray(expected));
}

TEST_P(BasicManagerTest, MultipleManageCallsUsesFirstServable) {
  const ServableId id = {kServableName, 1};

  // Servable 'id' is already managed, so further ManageServable() calls should
  // fail (and not affect the status of the already-managed servable).
  std::unique_ptr<Loader> first_ignored_loader(
      new FakeLoader(1, absl::InternalError("An error.")));
  EXPECT_FALSE(basic_manager_
                   ->ManageServable(
                       CreateServableData(id, std::move(first_ignored_loader)))
                   .ok());

  // Same thing, but this time using a loader for a different servable version.
  std::unique_ptr<Loader> second_ignored_loader(
      new FakeLoader(2, absl::InternalError("An error.")));
  EXPECT_FALSE(basic_manager_
                   ->ManageServable(
                       CreateServableData(id, std::move(second_ignored_loader)))
                   .ok());

  ServableHandle<int64_t> handle;
  TF_ASSERT_OK(basic_manager_->GetServableHandle(
      ServableRequest::Specific(kServableName, 1), &handle));
  EXPECT_EQ(1, *handle);
}

// Tests to ensure the manager doesn't try to load or serve an incoming
// erroneous servable.
TEST_P(BasicManagerTest, ErroneousServable) {
  const ServableId id = {kServableName, 3};
  TF_ASSERT_OK(basic_manager_->ManageServable(
      ServableData<std::unique_ptr<Loader>>(id, absl::UnknownError("error"))));

  ServableHandle<int64_t> handle;
  absl::Status status = basic_manager_->GetServableHandle(
      ServableRequest::Specific(kServableName, 3), &handle);
  EXPECT_FALSE(status.ok()) << status;
  basic_manager_->LoadServable(id, [](const absl::Status& status) {
    EXPECT_FALSE(status.ok()) << status;
  });

  status = basic_manager_->GetServableHandle(
      ServableRequest::Specific(kServableName, 3), &handle);
  EXPECT_FALSE(status.ok()) << status;
}

// Tests to ensure that the deletion of a loader/servable occurs in a manager
// thread, and not a request thread.
TEST_P(BasicManagerTest, DestructOnNonServingThread) {
  const ServableId id = {kServableName, 7};
  TF_ASSERT_OK(basic_manager_->ManageServable(
      CreateServableData(id, std::unique_ptr<Loader>(new FakeLoader(7)))));
  basic_manager_->LoadServable(
      id, [](const absl::Status& status) { TF_ASSERT_OK(status); });
  WaitUntilServableManagerStateIsOneOf(
      servable_state_monitor_, id, {ServableState::ManagerState::kAvailable});

  std::unique_ptr<ServableHandle<int64_t>> latest_handle(
      new ServableHandle<int64_t>());
  const absl::Status status = basic_manager_->GetServableHandle(
      ServableRequest::Latest(kServableName), latest_handle.get());
  TF_ASSERT_OK(status);
  EXPECT_EQ(7, **latest_handle);

  absl::Notification done_unload_servable;
  std::unique_ptr<Thread> unload_servable(
      Env::Default()->StartThread({}, "UnloadServable", [&]() {
        // Unload the servable.
        basic_manager_->UnloadServable(
            id, [](const absl::Status& status) { TF_ASSERT_OK(status); });
        WaitUntilServableManagerStateIsOneOf(
            servable_state_monitor_, id, {ServableState::ManagerState::kEnd});
        TF_ASSERT_OK(basic_manager_->StopManagingServable(id));
        // The servable has been deleted in this thread if there is no
        // thread-pool for load/unload.
        if (thread_pool_sizes_.num_load_threads == 0) {
          EXPECT_TRUE(FakeLoader::was_deleted_in_this_thread());
        }
        done_unload_servable.Notify();
      }));

  // This will unblock the UnloadServable.
  latest_handle.reset();
  done_unload_servable.WaitForNotification();
  // The servable wasn't deleted in this thread.
  ASSERT_FALSE(FakeLoader::was_deleted_in_this_thread());
}

TEST_P(BasicManagerTest, AdditionalState) {
  const ServableId id = {kServableName, 3};
  std::unique_ptr<int> state(new int(1));
  CHECK_OK(basic_manager_->ManageServableWithAdditionalState(CreateServable(id),
                                                             std::move(state)));

  EXPECT_EQ(1, *basic_manager_->GetAdditionalServableState<int>(id));
  EXPECT_EQ(nullptr, basic_manager_->GetAdditionalServableState<float>(id));
}

TEST_P(BasicManagerTest, NoAdditionalState) {
  const ServableId id = {kServableName, 3};
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id)));

  // Will return nullptr when there is no metadata set.
  EXPECT_EQ(nullptr, basic_manager_->GetAdditionalServableState<int>(id));
  EXPECT_EQ(nullptr, basic_manager_->GetAdditionalServableState<float>(id));
}

TEST_P(BasicManagerTest, OutOfOrderLoadServable) {
  const ServableId id = {kServableName, 3};
  basic_manager_->LoadServable(id, [](const absl::Status& status) {
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(error::NOT_FOUND, status.code());
    EXPECT_THAT(status.message(), HasSubstr("is not being managed"));
  });
}

TEST_P(BasicManagerTest, MultipleLoadServables) {
  const ServableId id = {kServableName, 3};
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id)));
  basic_manager_->LoadServable(
      id, [](const absl::Status& status) { TF_ASSERT_OK(status); });
  WaitUntilServableManagerStateIsOneOf(
      servable_state_monitor_, id, {ServableState::ManagerState::kAvailable});
  basic_manager_->LoadServable(id, [](const absl::Status& status) {
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(error::FAILED_PRECONDITION, status.code());
    EXPECT_THAT(status.message(), HasSubstr("Duplicate load request"));
  });
}

TEST_P(BasicManagerTest, MultipleUnloadServables) {
  const ServableId id = {kServableName, 3};
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id)));
  basic_manager_->LoadServable(
      id, [](const absl::Status& status) { TF_ASSERT_OK(status); });
  WaitUntilServableManagerStateIsOneOf(
      servable_state_monitor_, id, {ServableState::ManagerState::kAvailable});
  basic_manager_->UnloadServable(
      id, [](const absl::Status& status) { TF_ASSERT_OK(status); });
  WaitUntilServableManagerStateIsOneOf(servable_state_monitor_, id,
                                       {ServableState::ManagerState::kEnd});
  basic_manager_->UnloadServable(id, [](const absl::Status& status) {
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(error::FAILED_PRECONDITION, status.code());
    EXPECT_THAT(status.message(),
                HasSubstr("unload already requested/ongoing"));
  });
}

TEST_P(BasicManagerTest, UnloadWithoutManage) {
  const ServableId id = {kServableName, 3};
  basic_manager_->UnloadServable(id, [](const absl::Status& status) {
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(error::NOT_FOUND, status.code());
    EXPECT_THAT(status.message(), HasSubstr("is not being managed"));
  });
}

TEST_P(BasicManagerTest, UnloadWithoutLoad) {
  const ServableId id = {kServableName, 3};
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id)));
  basic_manager_->UnloadServable(id, [](const absl::Status& status) {
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(error::FAILED_PRECONDITION, status.code());
    EXPECT_THAT(status.message(), HasSubstr("Servable not loaded"));
  });
}

TEST_P(BasicManagerTest, EventBusErroneousVersion) {
  const ServableId id = {kServableName, 3};
  TF_ASSERT_OK(basic_manager_->ManageServable(
      ServableData<std::unique_ptr<Loader>>(id, absl::UnknownError("error"))));

  const ServableState expected_published_state = {
      id, ServableState::ManagerState::kEnd, absl::UnknownError("error")};
  EXPECT_THAT(*servable_state_monitor_.GetState(id),
              EqualsServableState(expected_published_state));
}

TEST_P(BasicManagerTest, EventBusErrorOnLoad) {
  const ServableId id = {kServableName, 7};
  std::unique_ptr<Loader> loader(
      new FakeLoader(7, absl::InternalError("Error on load.")));
  TF_ASSERT_OK(basic_manager_->ManageServable({id, std::move(loader)}));

  const ServableState start_state = {id, ServableState::ManagerState::kStart,
                                     absl::OkStatus()};
  EXPECT_THAT(*servable_state_monitor_.GetState(id),
              EqualsServableState(start_state));

  basic_manager_->LoadServable(id, [](const absl::Status& status) {});
  WaitUntilServableManagerStateIsOneOf(servable_state_monitor_, id,
                                       {ServableState::ManagerState::kEnd});

  const ServableState error_state = {id, ServableState::ManagerState::kEnd,
                                     absl::InternalError("Error on load.")};
  EXPECT_THAT(*servable_state_monitor_.GetState(id),
              EqualsServableState(error_state));
}

TEST_P(BasicManagerTest, EventBusServableLifecycle) {
  const ServableId id = {kServableName, 7};
  test_util::MockLoader* loader = new NiceMock<test_util::MockLoader>();
  TF_ASSERT_OK(
      basic_manager_->ManageServable({id, std::unique_ptr<Loader>(loader)}));

  const ServableState start_state = {id, ServableState::ManagerState::kStart,
                                     absl::OkStatus()};
  EXPECT_THAT(*servable_state_monitor_.GetState(id),
              EqualsServableState(start_state));

  absl::Notification load_called;
  absl::Notification load_continue;
  EXPECT_CALL(*loader, LoadWithMetadata(Loader::Metadata{id})).WillOnce([&]() {
    load_called.Notify();
    load_continue.WaitForNotification();
    return absl::OkStatus();
  });

  std::unique_ptr<Thread> load_thread(
      Env::Default()->StartThread(ThreadOptions(), "LoadThread", [&]() {
        basic_manager_->LoadServable(id, [](const absl::Status& status) {});
      }));

  load_called.WaitForNotification();

  const ServableState loading_state = {
      id, ServableState::ManagerState::kLoading, absl::OkStatus()};
  EXPECT_THAT(*servable_state_monitor_.GetState(id),
              EqualsServableState(loading_state));

  load_continue.Notify();
  WaitUntilServableManagerStateIsOneOf(
      servable_state_monitor_, id, {ServableState::ManagerState::kAvailable});

  const ServableState available_state = {
      id, ServableState::ManagerState::kAvailable, absl::OkStatus()};
  EXPECT_THAT(*servable_state_monitor_.GetState(id),
              EqualsServableState(available_state));

  absl::Notification unload_called;
  absl::Notification unload_continue;
  EXPECT_CALL(*loader, Unload()).WillOnce([&]() {
    unload_called.Notify();
    unload_continue.WaitForNotification();
  });
  // Scoped to ensure UnloadServable() is scheduled.
  std::unique_ptr<Thread> unload_thread(
      Env::Default()->StartThread(ThreadOptions(), "UnloadThread", [&]() {
        basic_manager_->UnloadServable(id, [](const absl::Status& status) {});
      }));

  unload_called.WaitForNotification();

  const ServableState unloading_state = {
      id, ServableState::ManagerState::kUnloading, absl::OkStatus()};
  EXPECT_THAT(*servable_state_monitor_.GetState(id),
              EqualsServableState(unloading_state));

  unload_continue.Notify();
  WaitUntilServableManagerStateIsOneOf(servable_state_monitor_, id,
                                       {ServableState::ManagerState::kEnd});

  const ServableState end_state = {id, ServableState::ManagerState::kEnd,
                                   absl::OkStatus()};
  EXPECT_THAT(*servable_state_monitor_.GetState(id),
              EqualsServableState(end_state));
}

// Tests whether there are any errors if we don't have an event bus configured.
TEST_P(BasicManagerTest, NoEventBus) {
  BasicManager::Options options;
  // Single threaded execution.
  options.num_load_threads = 0;
  // No event bus.
  options.servable_event_bus = nullptr;
  std::unique_ptr<BasicManager> manager;
  TF_ASSERT_OK(BasicManager::Create(std::move(options), &manager));

  const ServableId id = {kServableName, 7};
  std::unique_ptr<Loader> loader(new FakeLoader(7));
  TF_ASSERT_OK(manager->ManageServable({id, std::move(loader)}));
  manager->LoadServable(
      id, [](const absl::Status& status) { TF_ASSERT_OK(status); });
  manager->UnloadServable(
      id, [](const absl::Status& status) { TF_ASSERT_OK(status); });
}

TEST_P(BasicManagerTest, LoadsThenUnloads) {
  std::set<ServableId> servables;
  // Scoped so that all loads can be scheduled before proceeding.
  {
    ThreadPoolExecutor load_executor(Env::Default(), "LoadServables",
                                     kNumThreads);
    for (int i = 0; i < 20; ++i) {
      const ServableId id = {kServableName3, i};
      servables.insert(id);
      load_executor.Schedule([this, id]() {
        TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id)));
        basic_manager_->LoadServable(
            id, [](const absl::Status& status) { TF_ASSERT_OK(status); });
      });
    }
  }

  // At this point, all loads may not have completed, so we wait for them.
  for (const ServableId& servable : servables) {
    WaitUntilServableManagerStateIsOneOf(
        servable_state_monitor_, servable,
        {ServableState::ManagerState::kAvailable});
  }

  {
    ThreadPoolExecutor unload_executor(Env::Default(), "UnloadServables",
                                       kNumThreads);
    // Doing in reverse.
    for (int i = 19; i >= 0; --i) {
      unload_executor.Schedule([this, i]() {
        const ServableId id = {kServableName3, i};
        basic_manager_->UnloadServable(
            id, [](const absl::Status& status) { TF_ASSERT_OK(status); });
      });
    }
  }
}

TEST_P(BasicManagerTest, InterleavedLoadsAndUnloads) {
  ThreadPoolExecutor executor(Env::Default(), "InterleavedLoadsAndUnloads",
                              kNumThreads);
  for (int i = 0; i < 20; ++i) {
    executor.Schedule([this, i]() {
      const ServableId id = {kServableName3, i};
      TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id)));
      absl::Notification load_done;
      basic_manager_->LoadServable(id,
                                   [&load_done](const absl::Status& status) {
                                     TF_ASSERT_OK(status);
                                     load_done.Notify();
                                   });
      load_done.WaitForNotification();
      basic_manager_->UnloadServable(
          id, [](const absl::Status& status) { TF_ASSERT_OK(status); });
    });
  }
}

class SetNumLoadThreadsBasicManagerTest : public ::testing::Test {
 protected:
  SetNumLoadThreadsBasicManagerTest() {
    BasicManager::Options options;
    options.num_load_threads = 0;
    options.max_num_load_retries = 10;
    options.load_retry_interval_micros = 0;
    CHECK_OK(BasicManager::Create(std::move(options), &basic_manager_));
  }

  std::unique_ptr<BasicManager> basic_manager_;
};

TEST_F(SetNumLoadThreadsBasicManagerTest, ThreadPoolSwapped) {
  test_util::BasicManagerTestAccess manager_test_access(basic_manager_.get());
  manager_test_access.SetNumLoadThreads(2);
  EXPECT_EQ(2, manager_test_access.num_load_threads());

  const auto load_done_fn = [&](const absl::Status& status) {
    TF_ASSERT_OK(status);
    // Tests whether the threadpools are actually swapped in
    // SetNumLoadThreads().
    static thread_local int per_thread_load_ctr = 0;
    ++per_thread_load_ctr;
    EXPECT_EQ(1, per_thread_load_ctr);
  };

  const ServableId id0 = {kServableName3, 0};
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id0)));
  basic_manager_->LoadServable(id0, load_done_fn);

  manager_test_access.SetNumLoadThreads(0);
  EXPECT_EQ(0, manager_test_access.num_load_threads());

  const ServableId id1 = {kServableName3, 1};
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id1)));
  basic_manager_->LoadServable(id1, load_done_fn);

  // Force the manager to finish before deleting the notifications.
  basic_manager_.reset();
}

TEST_F(SetNumLoadThreadsBasicManagerTest, ThreadPoolsNotAliveSimultaneously) {
  test_util::BasicManagerTestAccess manager_test_access(basic_manager_.get());
  manager_test_access.SetNumLoadThreads(1);
  EXPECT_EQ(1, manager_test_access.num_load_threads());

  std::set<std::string> data_race_set;
  const auto data_race_fn = [&](const absl::Status& status) {
    // This line will cause a data race if both the loads happen simultaneously
    // on different threads. This will be caught by the ThreadSanitizer, causing
    // the test to fail.
    data_race_set.insert("string");
  };

  const ServableId id0 = {kServableName3, 0};
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id0)));
  absl::Notification notify_for_setting;
  absl::Notification continue_load;
  basic_manager_->LoadServable(id0, [&](const absl::Status& status) {
    notify_for_setting.Notify();
    continue_load.WaitForNotification();
    data_race_fn(status);
  });

  {
    ThreadPoolExecutor executor(Env::Default(), "SetNumLoadThreads",
                                kNumThreads);
    executor.Schedule([&]() {
      notify_for_setting.WaitForNotification();
      manager_test_access.SetNumLoadThreads(1);
      EXPECT_EQ(1, manager_test_access.num_load_threads());
    });

    executor.Schedule([&]() {
      const ServableId id1 = {kServableName3, 1};
      TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id1)));
      continue_load.Notify();
      basic_manager_->LoadServable(
          id1, [&](const absl::Status& status) { data_race_fn(status); });
    });
  }

  // Force the manager to finish before deleting the notifications.
  basic_manager_.reset();
}

// Tests whether the fast-load scenario works. In the fast-load scenario we try
// to load a bunch of servables as fast as possible using a lot of threads.
TEST_F(SetNumLoadThreadsBasicManagerTest, FastLoad) {
  test_util::BasicManagerTestAccess manager_test_access(basic_manager_.get());
  const uint32_t prev_num_load_threads = manager_test_access.num_load_threads();
  manager_test_access.SetNumLoadThreads(32);
  EXPECT_EQ(32, manager_test_access.num_load_threads());

  {
    ThreadPoolExecutor executor(Env::Default(), "FirstThreadPoolLoads",
                                kNumThreads);
    for (int i = 0; i < 20; ++i) {
      executor.Schedule([this, i]() {
        const ServableId id = {kServableName3, i};
        TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id)));
        basic_manager_->LoadServable(
            id, [](const absl::Status& status) { TF_ASSERT_OK(status); });
        // We don't wait for load to be done here because we want to test that
        // SetNumLoadThreads() waits properly till all queued loads are
        // finished.  If a queued load hasn't been finished the corresponding
        // UnloadServable() will fail.
      });
    }
  }

  manager_test_access.SetNumLoadThreads(prev_num_load_threads);
  EXPECT_EQ(prev_num_load_threads, manager_test_access.num_load_threads());

  {
    ThreadPoolExecutor executor(Env::Default(), "Unloads", kNumThreads);
    for (int i = 0; i < 20; ++i) {
      executor.Schedule([this, i]() {
        const ServableId id = {kServableName3, i};
        basic_manager_->UnloadServable(
            id, [](const absl::Status& status) { TF_ASSERT_OK(status); });
      });
    }
  }
}

// This filesystem detects a call to FlushCaches(), which is triggered by the
// BasicManager's call to Env::Default()->FlushFileSystemCaches() after loading
// a servable.
class FlushDetectingFileSystem : public NullFileSystem {
 public:
  void FlushCaches() override { flushed = true; }
  static std::atomic<bool> flushed;
};

std::atomic<bool> FlushDetectingFileSystem::flushed;

REGISTER_FILE_SYSTEM("flush", FlushDetectingFileSystem);

// This test loads servables with BasicManager::Options::flush_filesystem_caches
// true or false, and verifies that filesystem caches were flushed (or not
// flushed) as expected.
class FlushFileSystemCachesTest : public ::testing::TestWithParam<bool> {
 protected:
  FlushFileSystemCachesTest() : flush_filesystem_caches_(GetParam()) {
    BasicManager::Options options;
    options.flush_filesystem_caches = flush_filesystem_caches_;
    CHECK_OK(BasicManager::Create(std::move(options), &basic_manager_));
  }

  std::unique_ptr<BasicManager> basic_manager_;
  bool flush_filesystem_caches_;
};

TEST_P(FlushFileSystemCachesTest, Load) {
  test_util::BasicManagerTestAccess manager_test_access(basic_manager_.get());
  // The number of load threads is initially zero, so filesystems should be
  // flushed if flush_filesystem_caches_ is true.
  FlushDetectingFileSystem::flushed.store(false);
  const ServableId id0 = {kServableName3, 0};
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id0)));
  basic_manager_->LoadServable(id0, [&](const absl::Status& status) {
    TF_ASSERT_OK(status);
    EXPECT_EQ(flush_filesystem_caches_,
              FlushDetectingFileSystem::flushed.load());
  });
  // Load another servable with two load threads. Filesystem caches should not
  // be flushed.
  manager_test_access.SetNumLoadThreads(2);
  FlushDetectingFileSystem::flushed.store(false);
  const ServableId id1 = {kServableName3, 1};
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id1)));
  basic_manager_->LoadServable(id1, [&](const absl::Status& status) {
    TF_ASSERT_OK(status);
    EXPECT_FALSE(FlushDetectingFileSystem::flushed.load());
  });
  // Now move to a single load thread and load a third servable. Filesystem
  // caches should once again be flushed if flush_filesystem_caches_ is true.
  manager_test_access.SetNumLoadThreads(1);
  FlushDetectingFileSystem::flushed.store(false);
  const ServableId id2 = {kServableName3, 2};
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id2)));
  basic_manager_->LoadServable(id2, [&](const absl::Status& status) {
    TF_ASSERT_OK(status);
    EXPECT_EQ(flush_filesystem_caches_,
              FlushDetectingFileSystem::flushed.load());
  });
  basic_manager_.reset();
}

INSTANTIATE_TEST_CASE_P(WithOrWithoutFlush, FlushFileSystemCachesTest,
                        ::testing::Bool());

TEST_P(BasicManagerTest, ConcurrentLoadsOnlyOneSucceeds) {
  const ServableId id = {kServableName3, 0};
  mutex status_mu;
  std::vector<absl::Status> statuses(4);
  {
    ThreadPoolExecutor load_executor(Env::Default(), "LoadServables",
                                     kNumThreads);
    for (int i = 0; i < 4; ++i) {
      load_executor.Schedule([this, id, i, &statuses, &status_mu]() {
        // (Suppress a possible "this servable is already managed" error.)
        basic_manager_->ManageServable(CreateServable(id)).IgnoreError();
        basic_manager_->LoadServable(
            id, [i, &statuses, &status_mu](const absl::Status& status) {
              mutex_lock l(status_mu);
              statuses[i] = status;
            });
      });
    }
  }

  // At this point, all loads may not have completed. Deleting BasicManager
  // would wait for all the scheduled loads to complete before deleting it.
  basic_manager_.reset();

  int num_status_ok = 0;
  for (int i = 0; i < 4; ++i) {
    mutex_lock l(status_mu);
    if (!statuses[i].ok()) {
      EXPECT_EQ(error::FAILED_PRECONDITION, statuses[i].code());
      EXPECT_THAT(statuses[i].message(), HasSubstr("Duplicate load request"));
    } else {
      ++num_status_ok;
    }
  }
  EXPECT_EQ(1, num_status_ok);
}

TEST_P(BasicManagerTest, ConcurrentUnloadsOnlyOneSucceeds) {
  const ServableId id = {kServableName3, 0};
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id)));
  basic_manager_->LoadServable(
      id, [](const absl::Status& status) { TF_ASSERT_OK(status); });
  // At this point, all loads may not have completed, so we wait for them.
  WaitUntilServableManagerStateIsOneOf(
      servable_state_monitor_, id, {ServableState::ManagerState::kAvailable});

  mutex status_mu;
  std::vector<absl::Status> statuses(4);
  {
    ThreadPoolExecutor load_executor(Env::Default(), "LoadServables",
                                     kNumThreads);
    for (int i = 0; i < 4; ++i) {
      load_executor.Schedule([this, id, i, &statuses, &status_mu]() {
        basic_manager_->UnloadServable(
            id, [i, &statuses, &status_mu](const absl::Status& status) {
              mutex_lock l(status_mu);
              statuses[i] = status;
            });
      });
    }
  }

  // At this point, all unloads may not have completed. Deleting BasicManager
  // would wait for all the scheduled unloads to complete before deleting it.
  basic_manager_.reset();

  int num_status_ok = 0;
  for (int i = 0; i < 4; ++i) {
    mutex_lock l(status_mu);
    // The error can be either of 2.
    if (!statuses[i].ok()) {
      ASSERT_THAT(statuses[i].code(),
                  AnyOf(error::NOT_FOUND, error::FAILED_PRECONDITION));
      if (statuses[i].code() == error::NOT_FOUND) {
        EXPECT_THAT(statuses[i].message(), HasSubstr("not being managed"));
      } else {
        EXPECT_THAT(statuses[i].message(),
                    HasSubstr("unload already requested/ongoing"));
      }
    } else {
      ++num_status_ok;
    }
  }
  EXPECT_EQ(1, num_status_ok);
}

TEST_P(BasicManagerTest, RetryOnLoadErrorFinallySucceeds) {
  const ServableId id = {kServableName, 7};
  test_util::MockLoader* loader = new NiceMock<test_util::MockLoader>();
  TF_ASSERT_OK(
      basic_manager_->ManageServable({id, std::unique_ptr<Loader>(loader)}));
  EXPECT_CALL(*loader, LoadWithMetadata(Loader::Metadata{id}))
      .WillOnce(Return(absl::InternalError("Load error.")))
      .WillRepeatedly(Return(absl::OkStatus()));
  basic_manager_->LoadServable(
      id, [](const absl::Status& status) { TF_ASSERT_OK(status); });
}

TEST_P(BasicManagerTest, RetryOnLoadErrorFinallyFails) {
  const ServableId id = {kServableName, 7};
  test_util::MockLoader* loader = new NiceMock<test_util::MockLoader>();
  TF_ASSERT_OK(
      basic_manager_->ManageServable({id, std::unique_ptr<Loader>(loader)}));
  EXPECT_CALL(*loader, LoadWithMetadata(Loader::Metadata{id}))
      .WillRepeatedly(Return(absl::InternalError("Load error.")));
  basic_manager_->LoadServable(id, [](const absl::Status& status) {
    EXPECT_EQ(absl::InternalError("Load error."), status);
  });
}

// Tests cancelling load retries.
TEST_P(BasicManagerTest, RetryOnLoadErrorCancelledLoad) {
  const ServableId id = {kServableName, 7};
  test_util::MockLoader* loader = new NiceMock<test_util::MockLoader>();
  TF_ASSERT_OK(
      basic_manager_->ManageServable({id, std::unique_ptr<Loader>(loader)}));

  absl::Notification load_called;
  absl::Notification load_should_return;
  EXPECT_CALL(*loader, LoadWithMetadata(Loader::Metadata{id}))
      .WillOnce([&load_called, &load_should_return]() {
        load_called.Notify();
        load_should_return.WaitForNotification();
        return absl::InternalError("Load error.");
      })
      .WillRepeatedly(Return(absl::OkStatus()));
  std::unique_ptr<Thread> load_thread(
      Env::Default()->StartThread(ThreadOptions(), "LoadServable", [&]() {
        basic_manager_->LoadServable(id, [](const absl::Status& status) {
          EXPECT_EQ(absl::InternalError("Load error."), status);
        });
      }));
  load_called.WaitForNotification();
  basic_manager_->CancelLoadServableRetry(id);
  load_should_return.Notify();
  WaitUntilServableManagerStateIsOneOf(servable_state_monitor_, id,
                                       {ServableState::ManagerState::kEnd});
}

TEST_P(BasicManagerTest, LoadAfterCancelledLoad) {
  const ServableId id = {kServableName, 7};
  test_util::MockLoader* loader = new NiceMock<test_util::MockLoader>();
  TF_ASSERT_OK(
      basic_manager_->ManageServable({id, std::unique_ptr<Loader>(loader)}));

  absl::Notification load_called;
  absl::Notification load_should_return;
  EXPECT_CALL(*loader, LoadWithMetadata(Loader::Metadata{id}))
      .WillOnce([&load_called, &load_should_return]() {
        load_called.Notify();
        load_should_return.WaitForNotification();
        return absl::InternalError("Load error.");
      })
      .WillRepeatedly(Return(absl::OkStatus()));

  std::unique_ptr<Thread> load_thread(
      Env::Default()->StartThread(ThreadOptions(), "LoadServable", [&]() {
        basic_manager_->LoadServable(id, [](const absl::Status& status) {
          EXPECT_EQ(absl::InternalError("Load error."), status);
        });
      }));
  load_called.WaitForNotification();
  basic_manager_->CancelLoadServableRetry(id);
  load_should_return.Notify();
  WaitUntilServableManagerStateIsOneOf(servable_state_monitor_, id,
                                       {ServableState::ManagerState::kEnd});

  basic_manager_->LoadServable(id, [](const absl::Status& status) {
    EXPECT_FALSE(status.ok()) << status;
  });
}

TEST(NonParameterizedBasicManagerTest, PreLoadHook) {
  BasicManager::Options options;
  // Single threaded execution.
  options.num_load_threads = 0;
  // No event bus.
  options.servable_event_bus = nullptr;
  MockFunction<void(const ServableId&)> mock_pre_load_hook;
  options.pre_load_hook = mock_pre_load_hook.AsStdFunction();
  std::unique_ptr<BasicManager> manager;
  TF_ASSERT_OK(BasicManager::Create(std::move(options), &manager));

  const ServableId id = {kServableName, 7};
  test_util::MockLoader* loader = new NiceMock<test_util::MockLoader>();
  TF_ASSERT_OK(manager->ManageServable({id, std::unique_ptr<Loader>(loader)}));

  bool pre_load_hook_called = false;
  EXPECT_CALL(mock_pre_load_hook, Call(id)).WillOnce([&]() {
    pre_load_hook_called = true;
  });
  EXPECT_CALL(*loader, LoadWithMetadata(Loader::Metadata{id})).WillOnce([&]() {
    EXPECT_TRUE(pre_load_hook_called);
    return absl::OkStatus();
  });
  manager->LoadServable(
      id, [](const absl::Status& status) { TF_ASSERT_OK(status); });
  manager->UnloadServable(
      id, [](const absl::Status& status) { TF_ASSERT_OK(status); });
}

// Creates a ResourceAllocation proto with 'quantity' units of RAM.
ResourceAllocation CreateResourceQuantity(const int quantity) {
  ResourceAllocation allocation;
  auto* ram_resource = allocation.add_resource_quantities();
  ram_resource->mutable_resource()->set_device("main");
  ram_resource->mutable_resource()->set_kind("ram");
  ram_resource->set_quantity(quantity);
  return allocation;
}

// Creates a resource tracker that deals with just a single resource (RAM) and
// initially has 'total_ram_resources' quantity of that resource.
std::unique_ptr<ResourceTracker> CreateSimpleResourceTracker(
    const int resource_quantity) {
  std::unique_ptr<ResourceUtil> util(new ResourceUtil({{{"main", 1}}}));
  std::unique_ptr<ResourceTracker> tracker;
  CHECK_OK(ResourceTracker::Create(CreateResourceQuantity(resource_quantity),
                                   std::move(util), &tracker));
  return tracker;
}

class ResourceConstrainedBasicManagerTest : public ::testing::Test {
 protected:
  ResourceConstrainedBasicManagerTest()
      : servable_event_bus_(EventBus<ServableState>::CreateEventBus()),
        servable_state_monitor_(servable_event_bus_.get()) {
    BasicManager::Options options;
    // Seed the manager with ten resource units.
    options.resource_tracker = CreateSimpleResourceTracker(10);
    options.servable_event_bus = servable_event_bus_.get();
    // Allow up to two loads and two unloads to be processed concurrently.
    options.num_load_threads = 2;
    options.num_unload_threads = 2;
    // We don't want retries.
    options.max_num_load_retries = 0;
    CHECK_OK(BasicManager::Create(std::move(options), &basic_manager_));
  }

  std::shared_ptr<EventBus<ServableState>> servable_event_bus_;
  ServableStateMonitor servable_state_monitor_;
  std::unique_ptr<BasicManager> basic_manager_;
};

// A loader whose Load() method calls into a blocking counter. It requires 5
// resource units, i.e. half of the total system resources.
class BarrierLoader : public Loader {
 public:
  explicit BarrierLoader(absl::Barrier* barrier) : barrier_(barrier) {}
  ~BarrierLoader() override = default;

  absl::Status EstimateResources(ResourceAllocation* estimate) const override {
    *estimate = CreateResourceQuantity(5);
    return absl::OkStatus();
  }

  absl::Status Load() override {
    barrier_->Block();
    return absl::OkStatus();
  }

  void Unload() override {}

  AnyPtr servable() override { return AnyPtr(); }

 private:
  absl::Barrier* const barrier_;

  TF_DISALLOW_COPY_AND_ASSIGN(BarrierLoader);
};

TEST_F(ResourceConstrainedBasicManagerTest, ConcurrentLoads) {
  // Two loads that each require half the system resources should be handled
  // concurrently (i.e. the manager should not serialize them needlessly).
  // BarrierLoader verifies that the Load() calls occur concurrently.
  int kNumLoaders = 2;
  absl::Barrier barrier(kNumLoaders);
  for (int i = 0; i < kNumLoaders; ++i) {
    std::unique_ptr<Loader> loader(new BarrierLoader(&barrier));
    const ServableId id = {"barrier", i};
    TF_ASSERT_OK(basic_manager_->ManageServable(
        CreateServableData(id, std::move(loader))));
    basic_manager_->LoadServable(
        id, [](const absl::Status& status) { TF_EXPECT_OK(status); });
  }
  // Force the manager to finish before deleting 'barrier'.
  basic_manager_.reset();
}

TEST_F(ResourceConstrainedBasicManagerTest, InsufficientResources) {
  // A first loader that succeeds and consumes all of the serving system's
  // resources.
  const ServableId hogging_id = {"hogging", 0};
  test_util::MockLoader* hogging_loader = new NiceMock<test_util::MockLoader>;
  ON_CALL(*hogging_loader, EstimateResources(_))
      .WillByDefault([](ResourceAllocation* estimate) {
        *estimate = CreateResourceQuantity(10 /* = total system resources */);
        return absl::OkStatus();
      });
  EXPECT_CALL(*hogging_loader, LoadWithMetadata(Loader::Metadata{hogging_id}))
      .WillOnce(Return(absl::OkStatus()));
  TF_ASSERT_OK(basic_manager_->ManageServable(
      CreateServableData(hogging_id, std::unique_ptr<Loader>(hogging_loader))));
  absl::Notification hogging_loaded;
  basic_manager_->LoadServable(hogging_id,
                               [&hogging_loaded](const absl::Status& status) {
                                 TF_EXPECT_OK(status);
                                 hogging_loaded.Notify();
                               });
  hogging_loaded.WaitForNotification();

  // A second loader that gets rejected due to insufficient resources.
  const ServableId rejected_id = {"rejected", 0};
  test_util::MockLoader* rejected_loader = new NiceMock<test_util::MockLoader>;
  ON_CALL(*rejected_loader, EstimateResources(_))
      .WillByDefault([](ResourceAllocation* estimate) {
        *estimate = CreateResourceQuantity(1);
        return absl::OkStatus();
      });
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServableData(
      rejected_id, std::unique_ptr<Loader>(rejected_loader))));
  absl::Notification rejection_received;
  absl::Status rejected_status;
  basic_manager_->LoadServable(
      rejected_id,
      [&rejection_received, &rejected_status](const absl::Status& status) {
        ASSERT_FALSE(status.ok());
        ASSERT_EQ(error::RESOURCE_EXHAUSTED, status.code());
        rejected_status = status;
        rejection_received.Notify();
      });
  rejection_received.WaitForNotification();
  const ServableState expected_error_state = {
      rejected_id, ServableState::ManagerState::kEnd, rejected_status};
  EXPECT_THAT(*servable_state_monitor_.GetState(rejected_id),
              EqualsServableState(expected_error_state));

  // Make sure we're still managing the rejected servable.
  const absl::optional<ServableStateSnapshot<>> snapshot =
      basic_manager_->GetManagedServableStateSnapshot(rejected_id);
  EXPECT_EQ(LoaderHarness::State::kError, snapshot->state);
}

TEST_F(ResourceConstrainedBasicManagerTest, ResourcesReleasedIfLoadFails) {
  // A first loader that fails. Its resource reservation should get released.
  const ServableId failing_id = {"failing", 0};
  test_util::MockLoader* failing_loader = new NiceMock<test_util::MockLoader>;
  ON_CALL(*failing_loader, EstimateResources(_))
      .WillByDefault([](ResourceAllocation* estimate) {
        *estimate = CreateResourceQuantity(10);
        return absl::OkStatus();
      });
  EXPECT_CALL(*failing_loader, LoadWithMetadata(Loader::Metadata{failing_id}))
      .WillOnce(Return(absl::UnknownError("Load failure")));
  TF_ASSERT_OK(basic_manager_->ManageServable(
      CreateServableData(failing_id, std::unique_ptr<Loader>(failing_loader))));
  absl::Notification failing_failed;
  basic_manager_->LoadServable(failing_id,
                               [&failing_failed](const absl::Status& status) {
                                 EXPECT_FALSE(status.ok());
                                 failing_failed.Notify();
                               });
  failing_failed.WaitForNotification();

  // A second loader that succeeds. The failure of the first loader should
  // enable this one to get loaded (versus rejection with a resource exhaustion
  // error).
  const ServableId succeeding_id = {"succeeding", 0};
  test_util::MockLoader* succeeding_loader =
      new NiceMock<test_util::MockLoader>;
  ON_CALL(*succeeding_loader, EstimateResources(_))
      .WillByDefault([](ResourceAllocation* estimate) {
        *estimate = CreateResourceQuantity(10);
        return absl::OkStatus();
      });
  EXPECT_CALL(*succeeding_loader,
              LoadWithMetadata(Loader::Metadata{succeeding_id}))
      .WillOnce(Return(absl::OkStatus()));
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServableData(
      succeeding_id, std::unique_ptr<Loader>(succeeding_loader))));
  basic_manager_->LoadServable(
      succeeding_id, [](const absl::Status& status) { TF_EXPECT_OK(status); });
}

TEST_F(ResourceConstrainedBasicManagerTest,
       ResourcesReleasedIfEstimateDecreasesAfterLoad) {
  // A first loader that succeeds and then lowers its resource estimate.
  const ServableId overestimating_id = {"overestimating", 0};
  test_util::MockLoader* overestimating_loader =
      new NiceMock<test_util::MockLoader>;
  {
    InSequence sequence;
    EXPECT_CALL(*overestimating_loader, EstimateResources(_))
        .WillOnce([](ResourceAllocation* estimate) {
          *estimate = CreateResourceQuantity(10);
          return absl::OkStatus();
        })
        .RetiresOnSaturation();
    EXPECT_CALL(*overestimating_loader,
                LoadWithMetadata(Loader::Metadata{overestimating_id}))
        .WillOnce(Return(absl::OkStatus()));
    EXPECT_CALL(*overestimating_loader, EstimateResources(_))
        .WillOnce([](ResourceAllocation* estimate) {
          *estimate = CreateResourceQuantity(5 /* lower estimate after load */);
          return absl::OkStatus();
        })
        .RetiresOnSaturation();
  }
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServableData(
      overestimating_id, std::unique_ptr<Loader>(overestimating_loader))));
  absl::Notification overestimating_loaded;
  basic_manager_->LoadServable(
      overestimating_id, [&overestimating_loaded](const absl::Status& status) {
        TF_EXPECT_OK(status);
        overestimating_loaded.Notify();
      });
  overestimating_loaded.WaitForNotification();

  // A second loader that succeeds. The re-estimation of the first loader should
  // enable this one to get loaded (versus rejection with a resource exhaustion
  // error).
  const ServableId succeeding_id = {"succeeding", 0};
  test_util::MockLoader* succeeding_loader =
      new NiceMock<test_util::MockLoader>;
  ON_CALL(*succeeding_loader, EstimateResources(_))
      .WillByDefault([](ResourceAllocation* estimate) {
        *estimate = CreateResourceQuantity(5);
        return absl::OkStatus();
      });
  EXPECT_CALL(*succeeding_loader,
              LoadWithMetadata(Loader::Metadata{succeeding_id}))
      .WillOnce(Return(absl::OkStatus()));
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServableData(
      succeeding_id, std::unique_ptr<Loader>(succeeding_loader))));
  basic_manager_->LoadServable(
      succeeding_id, [](const absl::Status& status) { TF_EXPECT_OK(status); });
}

TEST_F(ResourceConstrainedBasicManagerTest, ResourcesReleasedAfterUnload) {
  const ServableId unloading_id = {"unloading", 0};
  test_util::MockLoader* unloading_loader = new NiceMock<test_util::MockLoader>;
  ON_CALL(*unloading_loader, EstimateResources(_))
      .WillByDefault([](ResourceAllocation* estimate) {
        *estimate = CreateResourceQuantity(10);
        return absl::OkStatus();
      });
  absl::Notification load_done;
  EXPECT_CALL(*unloading_loader,
              LoadWithMetadata(Loader::Metadata{unloading_id}))
      .WillOnce(Return(absl::OkStatus()));
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServableData(
      unloading_id, std::unique_ptr<Loader>(unloading_loader))));
  basic_manager_->LoadServable(unloading_id,
                               [&load_done](const absl::Status& status) {
                                 TF_EXPECT_OK(status);
                                 load_done.Notify();
                               });
  load_done.WaitForNotification();
  absl::Notification unload_started;
  absl::Notification finish_unload;
  EXPECT_CALL(*unloading_loader, Unload())
      .WillOnce([&unload_started, &finish_unload] {
        unload_started.Notify();
        finish_unload.WaitForNotification();
      });
  basic_manager_->UnloadServable(
      unloading_id, [](const absl::Status& status) { TF_EXPECT_OK(status); });
  unload_started.WaitForNotification();

  // A second loader that succeeds. The unloading of the first loader should
  // enable this one to get loaded (versus rejection with a resource exhaustion
  // error).
  const ServableId succeeding_id = {"succeeding", 0};
  test_util::MockLoader* succeeding_loader =
      new NiceMock<test_util::MockLoader>;
  EXPECT_CALL(*succeeding_loader, EstimateResources(_))
      .WillOnce([&finish_unload](ResourceAllocation* estimate) {
        finish_unload.Notify();
        *estimate = CreateResourceQuantity(10);
        return absl::OkStatus();
      })
      .WillOnce([](ResourceAllocation* estimate) {
        *estimate = CreateResourceQuantity(10);
        return absl::OkStatus();
      });
  EXPECT_CALL(*succeeding_loader,
              LoadWithMetadata(Loader::Metadata{succeeding_id}))
      .WillOnce(Return(absl::OkStatus()));
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServableData(
      succeeding_id, std::unique_ptr<Loader>(succeeding_loader))));
  basic_manager_->LoadServable(
      succeeding_id, [](const absl::Status& status) { TF_EXPECT_OK(status); });

  // Force the manager to finish before deleting the notifications.
  basic_manager_.reset();
}

TEST_F(ResourceConstrainedBasicManagerTest, FirstLoadDeniedSecondOneApproved) {
  // A first loader that gets rejected due to insufficient resources.
  const ServableId denied_id = {"denied", 0};
  test_util::MockLoader* denied_loader = new NiceMock<test_util::MockLoader>;
  absl::Notification denied_estimate_started;
  absl::Notification finish_denied_estimate;
  EXPECT_CALL(*denied_loader, EstimateResources(_))
      .WillOnce([&denied_estimate_started,
                 &finish_denied_estimate](ResourceAllocation* estimate) {
        denied_estimate_started.Notify();
        finish_denied_estimate.WaitForNotification();
        *estimate = CreateResourceQuantity(11 /* more than the system total */);
        return absl::OkStatus();
      });
  // Load won't be called because resources are not enough to load it.
  EXPECT_CALL(*denied_loader, LoadWithMetadata(Loader::Metadata{denied_id}))
      .Times(0);
  TF_ASSERT_OK(basic_manager_->ManageServable(
      CreateServableData(denied_id, std::unique_ptr<Loader>(denied_loader))));

  // A second loader that succeeds.
  const ServableId succeeding_id = {"succeeding", 0};
  test_util::MockLoader* succeeding_loader =
      new NiceMock<test_util::MockLoader>;
  ON_CALL(*succeeding_loader, EstimateResources(_))
      .WillByDefault([](ResourceAllocation* estimate) {
        *estimate = CreateResourceQuantity(10);
        return absl::OkStatus();
      });
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServableData(
      succeeding_id, std::unique_ptr<Loader>(succeeding_loader))));

  absl::Status denied_load_status;
  // Place the first servable into a load request decision phase.
  basic_manager_->LoadServable(
      denied_id, [&denied_load_status](const absl::Status& status) {
        denied_load_status = status;
        ASSERT_FALSE(status.ok());
        EXPECT_EQ(error::RESOURCE_EXHAUSTED, status.code());
      });
  denied_estimate_started.WaitForNotification();
  // The second servable's Load() call shouldn't occur until after the first
  // servable's load request exits its decision phase.
  EXPECT_CALL(*succeeding_loader,
              LoadWithMetadata(Loader::Metadata{succeeding_id}))
      .WillOnce([&finish_denied_estimate]() {
        // Ensure that the first servable's load request has been given
        // permission to exit its decision phase.
        EXPECT_TRUE(finish_denied_estimate.HasBeenNotified());
        return absl::OkStatus();
      });

  // Scoping ensures that the thread is run by the end of this scope.
  {
    // Have to run this in a thread otherwise we enter a deadlock because
    // LoadServable() locks a mutex which is already locked by the denied
    // servable's decision phase, and is waiting for finish_denied_estimate to
    // be notified.
    std::unique_ptr<Thread> load_servable(
        Env::Default()->StartThread({}, "LoadServable", [&]() {
          basic_manager_->LoadServable(
              succeeding_id,
              [](const absl::Status& status) { TF_EXPECT_OK(status); });
        }));

    finish_denied_estimate.Notify();
  }

  // Force the manager to finish before deleting the notifications.
  basic_manager_.reset();

  const ServableState expected_error_state = {
      denied_id, ServableState::ManagerState::kEnd, denied_load_status};
  EXPECT_THAT(*servable_state_monitor_.GetState(denied_id),
              EqualsServableState(expected_error_state));
}

TEST_F(ResourceConstrainedBasicManagerTest, EventBusErrorOnEstimateResources) {
  const ServableId id = {kServableName, 7};
  test_util::MockLoader* loader = new NiceMock<test_util::MockLoader>;
  EXPECT_CALL(*loader, EstimateResources(_))
      .WillOnce(Return(absl::InternalError("Error on estimate resources.")));
  TF_ASSERT_OK(basic_manager_->ManageServable(
      CreateServableData(id, std::unique_ptr<Loader>(loader))));
  basic_manager_->LoadServable(
      id, [](const absl::Status& status) { EXPECT_FALSE(status.ok()); });
  WaitUntilServableManagerStateIsOneOf(servable_state_monitor_, id,
                                       {ServableState::ManagerState::kEnd});
  const ServableState error_state = {
      id, ServableState::ManagerState::kEnd,
      absl::InternalError(absl::StrCat(
          "Error while attempting to reserve resources to load servable ",
          id.DebugString(), ": Error on estimate resources."))};
  EXPECT_THAT(*servable_state_monitor_.GetState(id),
              EqualsServableState(error_state));
}

TEST(EstimateResourcesRetriedTest, Succeeds) {
  std::shared_ptr<EventBus<ServableState>> servable_event_bus =
      EventBus<ServableState>::CreateEventBus();
  ServableStateMonitor servable_state_monitor(servable_event_bus.get());

  BasicManager::Options options;
  // Seed the manager with ten resource units.
  options.resource_tracker = CreateSimpleResourceTracker(10);
  options.servable_event_bus = servable_event_bus.get();
  options.num_load_threads = 0;
  options.num_unload_threads = 0;

  options.max_num_load_retries = 1;
  options.load_retry_interval_micros = 0;

  std::unique_ptr<BasicManager> basic_manager;
  CHECK_OK(BasicManager::Create(std::move(options), &basic_manager));

  const ServableId id = {kServableName, 7};
  test_util::MockLoader* loader = new NiceMock<test_util::MockLoader>;
  EXPECT_CALL(*loader, EstimateResources(_))
      .WillOnce(Return(absl::InternalError("Error on estimate resources.")))
      .WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*loader, LoadWithMetadata(Loader::Metadata{id}))
      .WillRepeatedly(Return(absl::OkStatus()));
  TF_ASSERT_OK(basic_manager->ManageServable(
      CreateServableData(id, std::unique_ptr<Loader>(loader))));
  basic_manager->LoadServable(
      id, [](const absl::Status& status) { EXPECT_TRUE(status.ok()); });
  WaitUntilServableManagerStateIsOneOf(
      servable_state_monitor, id, {ServableState::ManagerState::kAvailable});
  const ServableState available_state = {
      id, ServableState::ManagerState::kAvailable, absl::OkStatus()};
  EXPECT_THAT(*servable_state_monitor.GetState(id),
              EqualsServableState(available_state));
}

TEST(EstimateResourcesRetriedTest, Fails) {
  std::shared_ptr<EventBus<ServableState>> servable_event_bus =
      EventBus<ServableState>::CreateEventBus();
  ServableStateMonitor servable_state_monitor(servable_event_bus.get());

  BasicManager::Options options;
  // Seed the manager with ten resource units.
  options.resource_tracker = CreateSimpleResourceTracker(10);
  options.servable_event_bus = servable_event_bus.get();
  options.num_load_threads = 0;
  options.num_unload_threads = 0;

  options.max_num_load_retries = 1;
  options.load_retry_interval_micros = 0;

  std::unique_ptr<BasicManager> basic_manager;
  CHECK_OK(BasicManager::Create(std::move(options), &basic_manager));

  const ServableId id = {kServableName, 7};
  test_util::MockLoader* loader = new NiceMock<test_util::MockLoader>;
  EXPECT_CALL(*loader, EstimateResources(_))
      .WillOnce(Return(absl::InternalError("Error on estimate resources.")))
      .WillOnce(Return(absl::InternalError("Error on estimate resources.")))
      .WillRepeatedly(Return(absl::OkStatus()));
  TF_ASSERT_OK(basic_manager->ManageServable(
      CreateServableData(id, std::unique_ptr<Loader>(loader))));
  basic_manager->LoadServable(
      id, [](const absl::Status& status) { EXPECT_FALSE(status.ok()); });
  WaitUntilServableManagerStateIsOneOf(servable_state_monitor, id,
                                       {ServableState::ManagerState::kEnd});
  EXPECT_FALSE(servable_state_monitor.GetState(id)->health.ok());
}

TEST(EstimateResourcesRetriedTest, NonRetriableError) {
  std::shared_ptr<EventBus<ServableState>> servable_event_bus =
      EventBus<ServableState>::CreateEventBus();
  ServableStateMonitor servable_state_monitor(servable_event_bus.get());

  BasicManager::Options options;
  // Seed the manager with ten resource units.
  options.resource_tracker = CreateSimpleResourceTracker(10);
  options.servable_event_bus = servable_event_bus.get();
  options.num_load_threads = 0;
  options.num_unload_threads = 0;
  options.should_retry_model_load =
      ([](absl::Status status) { return !absl::IsInvalidArgument(status); });

  options.max_num_load_retries = 10;
  options.load_retry_interval_micros = 100000000;

  std::unique_ptr<BasicManager> basic_manager;
  CHECK_OK(BasicManager::Create(std::move(options), &basic_manager));

  const ServableId id = {kServableName, 7};
  test_util::MockLoader* loader = new NiceMock<test_util::MockLoader>;
  EXPECT_CALL(*loader, LoadWithMetadata(_))
      .WillOnce(Return(absl::InvalidArgumentError("Non-retriable error.")))
      .WillRepeatedly(Return(absl::OkStatus()));
  TF_ASSERT_OK(basic_manager->ManageServable(
      CreateServableData(id, std::unique_ptr<Loader>(loader))));
  basic_manager->LoadServable(
      id, [](const auto& status) { EXPECT_FALSE(status.ok()); });

  // Make sure the final state is kEnd.
  WaitUntilServableManagerStateIsOneOf(
      servable_state_monitor, id,
      {ServableState::ManagerState::kEnd,
       ServableState::ManagerState::kAvailable});
  const auto final_state = servable_state_monitor.GetState(id);
  ASSERT_TRUE(final_state.has_value());
  EXPECT_EQ(final_state->manager_state, ServableState::ManagerState::kEnd);
  EXPECT_FALSE(final_state->health.ok());
  EXPECT_EQ(final_state->health.message(), "Non-retriable error.");
}

// Holding a ServableHandle for servable A must not block loading servable B.
TEST_P(BasicManagerTest, ActiveHandleDoesNotBlockUnrelatedLoad) {
  ServableHandle<int64_t> handle_a;
  TF_ASSERT_OK(basic_manager_->GetServableHandle(
      ServableRequest::Specific(kServableName, 1), &handle_a));
  ASSERT_EQ(1, *handle_a);

  const ServableId id_b = {kServableName3, 1};
  TF_ASSERT_OK(basic_manager_->ManageServable(CreateServable(id_b)));
  absl::Notification load_done;
  basic_manager_->LoadServable(id_b, [&](const absl::Status& status) {
    TF_EXPECT_OK(status);
    load_done.Notify();
  });
  load_done.WaitForNotification();
  WaitUntilServableManagerStateIsOneOf(
      servable_state_monitor_, id_b, {ServableState::ManagerState::kAvailable});

  ServableHandle<int64_t> handle_b;
  TF_ASSERT_OK(basic_manager_->GetServableHandle(ServableRequest::FromId(id_b),
                                                 &handle_b));
  EXPECT_EQ(1, *handle_b);
  EXPECT_EQ(1, *handle_a);
}

// Holding a ServableHandle for servable A must not block unloading unrelated
// servable B.
TEST_P(BasicManagerTest, ActiveHandleDoesNotBlockUnrelatedUnload) {
  ServableHandle<int64_t> handle_a;
  TF_ASSERT_OK(basic_manager_->GetServableHandle(
      ServableRequest::Specific(kServableName, 1), &handle_a));
  ASSERT_EQ(1, *handle_a);

  const ServableId id_b = {kServableName2, 1};
  absl::Notification unload_done;
  basic_manager_->UnloadServable(id_b, [&](const absl::Status& status) {
    TF_EXPECT_OK(status);
    unload_done.Notify();
  });
  unload_done.WaitForNotification();
  WaitUntilServableManagerStateIsOneOf(servable_state_monitor_, id_b,
                                       {ServableState::ManagerState::kEnd});

  ServableHandle<int64_t> handle_b;
  EXPECT_EQ(error::NOT_FOUND,
            basic_manager_
                ->GetServableHandle(ServableRequest::FromId(id_b), &handle_b)
                .code());
  EXPECT_EQ(1, *handle_a);
}

// Holding a ServableHandle for servable A must block Unload() of servable A
// until the handle is released, without holding BasicManager::mu_ or blocking
// loads/unloads of unrelated servables.
TEST(BasicManagerHandleQuiescingTest,
     ActiveHandleBlocksOwnUnloadWithoutBlockingOthers) {
  std::shared_ptr<EventBus<ServableState>> servable_event_bus =
      EventBus<ServableState>::CreateEventBus();
  ServableStateMonitor servable_state_monitor(servable_event_bus.get());

  BasicManager::Options options;
  options.servable_event_bus = servable_event_bus.get();
  options.num_load_threads = 2;
  options.num_unload_threads = 2;
  std::unique_ptr<BasicManager> manager;
  TF_ASSERT_OK(BasicManager::Create(std::move(options), &manager));

  const ServableId id_a = {kServableName, 1};
  int64_t servable_a_value = 42;
  absl::Notification unload_a_called;
  auto* loader_a = new NiceMock<test_util::MockLoader>;
  ON_CALL(*loader_a, servable())
      .WillByDefault(Return(AnyPtr(&servable_a_value)));
  ON_CALL(*loader_a, EstimateResources(_))
      .WillByDefault(Return(absl::OkStatus()));
  ON_CALL(*loader_a, LoadWithMetadata(_))
      .WillByDefault(Return(absl::OkStatus()));
  EXPECT_CALL(*loader_a, Unload()).WillOnce([&]() {
    unload_a_called.Notify();
  });

  TF_ASSERT_OK(manager->ManageServable(
      CreateServableData(id_a, std::unique_ptr<Loader>(loader_a))));
  absl::Notification load_a_done;
  manager->LoadServable(id_a, [&](const absl::Status& status) {
    TF_EXPECT_OK(status);
    load_a_done.Notify();
  });
  load_a_done.WaitForNotification();

  const ServableId id_b = {kServableName2, 1};
  TF_ASSERT_OK(manager->ManageServable(CreateServable(id_b)));
  absl::Notification load_b_done;
  manager->LoadServable(id_b, [&](const absl::Status& status) {
    TF_EXPECT_OK(status);
    load_b_done.Notify();
  });
  load_b_done.WaitForNotification();

  // Acquire and hold a handle to servable A.
  ServableHandle<int64_t> handle_a;
  TF_ASSERT_OK(
      manager->GetServableHandle(ServableRequest::FromId(id_a), &handle_a));
  ASSERT_EQ(42, *handle_a);

  // Start unloading servable A; it must remove A from the serving map and wait
  // for handle_a without calling Loader::Unload().
  absl::Notification unload_a_done;
  manager->UnloadServable(id_a, [&](const absl::Status& status) {
    TF_EXPECT_OK(status);
    unload_a_done.Notify();
  });
  WaitUntilServableManagerStateIsOneOf(
      servable_state_monitor, id_a, {ServableState::ManagerState::kUnloading});

  // Unload servable B and load servable C while A's unload is waiting on
  // handle_a. Both must complete promptly without blocking on mu_.
  absl::Notification unload_b_done;
  manager->UnloadServable(id_b, [&](const absl::Status& status) {
    TF_EXPECT_OK(status);
    unload_b_done.Notify();
  });
  unload_b_done.WaitForNotification();

  const ServableId id_c = {kServableName3, 1};
  TF_ASSERT_OK(manager->ManageServable(CreateServable(id_c)));
  absl::Notification load_c_done;
  manager->LoadServable(id_c, [&](const absl::Status& status) {
    TF_EXPECT_OK(status);
    load_c_done.Notify();
  });
  load_c_done.WaitForNotification();

  ServableHandle<int64_t> handle_c;
  TF_ASSERT_OK(
      manager->GetServableHandle(ServableRequest::FromId(id_c), &handle_c));
  EXPECT_EQ(1, *handle_c);

  // Servable A must no longer be in the serving map, and Loader::Unload() must
  // not have been called yet while handle_a is still alive.
  ServableHandle<int64_t> handle_a_again;
  EXPECT_EQ(
      error::NOT_FOUND,
      manager->GetServableHandle(ServableRequest::FromId(id_a), &handle_a_again)
          .code());
  EXPECT_FALSE(unload_a_called.HasBeenNotified());
  EXPECT_EQ(42, *handle_a);

  // Releasing handle_a allows Loader::Unload() and UnloadServable() to finish.
  handle_a = ServableHandle<int64_t>();
  unload_a_called.WaitForNotification();
  unload_a_done.WaitForNotification();
}

// Loader that mutates its non-atomic servable payload in Unload() so TSAN
// detects any use-after-unload race with live ServableHandles.
class TsanCheckLoader : public Loader {
 public:
  explicit TsanCheckLoader(int64_t value) : value_(value) {}
  absl::Status EstimateResources(ResourceAllocation* estimate) const override {
    estimate->Clear();
    return absl::OkStatus();
  }
  absl::Status Load() override { return absl::OkStatus(); }
  void Unload() override { value_ = -1; }
  AnyPtr servable() override { return AnyPtr(&value_); }

 private:
  int64_t value_;
};

// Stress test with concurrent readers acquiring/releasing ServableHandles while
// writers load and unload servables and a long-lived handle stays pinned.
TEST(BasicManagerHandleQuiescingTest, ConcurrentHandlesAndLoadsUnloads) {
  BasicManager::Options options;
  options.num_load_threads = 4;
  options.num_unload_threads = 4;
  std::unique_ptr<BasicManager> manager;
  TF_ASSERT_OK(BasicManager::Create(std::move(options), &manager));

  // Keep a long-lived handle to a pinned servable open for the entire test.
  const ServableId pinned_id = {"pinned", 1};
  TF_ASSERT_OK(manager->ManageServable(CreateServableData(
      pinned_id, std::unique_ptr<Loader>(new TsanCheckLoader(999)))));
  absl::Notification pinned_loaded;
  manager->LoadServable(pinned_id, [&](const absl::Status& status) {
    TF_EXPECT_OK(status);
    pinned_loaded.Notify();
  });
  pinned_loaded.WaitForNotification();
  ServableHandle<int64_t> pinned_handle;
  TF_ASSERT_OK(manager->GetServableHandle(ServableRequest::FromId(pinned_id),
                                          &pinned_handle));
  ASSERT_EQ(999, *pinned_handle);

  constexpr int kNumStreams = 3;
  constexpr int kVersionsPerStream = 20;
  constexpr int kNumReaderThreads = 4;
  std::atomic<bool> stop_readers{false};

  std::vector<std::unique_ptr<Thread>> reader_threads;
  reader_threads.reserve(kNumReaderThreads);
  for (int t = 0; t < kNumReaderThreads; ++t) {
    reader_threads.emplace_back(
        Env::Default()->StartThread({}, "Reader", [&, t]() {
          int iter = 0;
          while (!stop_readers.load(std::memory_order_acquire)) {
            const std::string name =
                absl::StrCat("stream_", (t + iter) % kNumStreams);
            ServableHandle<int64_t> handle;
            if (manager
                    ->GetServableHandle(ServableRequest::Latest(name), &handle)
                    .ok()) {
              // Reading non-atomic *handle races under TSAN if Unload() runs
              // before handle is destroyed.
              EXPECT_GE(*handle, 0);
            }
            if (iter % 10 == 0) {
              auto all_handles =
                  manager->GetAvailableServableHandles<int64_t>();
              for (const auto& entry : all_handles) {
                EXPECT_GE(*entry.second, 0);
              }
            }
            ++iter;
          }
        }));
  }

  std::vector<std::unique_ptr<Thread>> writer_threads;
  writer_threads.reserve(kNumStreams);
  for (int s = 0; s < kNumStreams; ++s) {
    writer_threads.emplace_back(
        Env::Default()->StartThread({}, "Writer", [&, s]() {
          const std::string name = absl::StrCat("stream_", s);
          for (int v = 1; v <= kVersionsPerStream; ++v) {
            const ServableId id = {name, v};
            TF_ASSERT_OK(manager->ManageServable(CreateServableData(
                id, std::unique_ptr<Loader>(new TsanCheckLoader(v)))));
            absl::Notification loaded;
            manager->LoadServable(id, [&](const absl::Status& status) {
              TF_EXPECT_OK(status);
              loaded.Notify();
            });
            loaded.WaitForNotification();

            if (v > 1) {
              const ServableId prev_id = {name, v - 1};
              absl::Notification unloaded;
              manager->UnloadServable(prev_id, [&](const absl::Status& status) {
                TF_EXPECT_OK(status);
                unloaded.Notify();
              });
              unloaded.WaitForNotification();
              TF_ASSERT_OK(manager->StopManagingServable(prev_id));
            }
          }
        }));
  }

  writer_threads.clear();
  stop_readers.store(true, std::memory_order_release);
  reader_threads.clear();

  EXPECT_EQ(999, *pinned_handle);
}

// Destroying BasicManager (via UnloadAllServables()) must wait for all live
// ServableHandles on other threads to be released before calling
// Loader::Unload() and destroying the LoaderHarness.
TEST(BasicManagerHandleQuiescingTest, DestructorWaitsForActiveHandles) {
  BasicManager::Options options;
  options.num_load_threads = 2;
  options.num_unload_threads = 2;
  std::unique_ptr<BasicManager> manager;
  TF_ASSERT_OK(BasicManager::Create(std::move(options), &manager));

  const ServableId id = {kServableName, 1};
  int64_t servable_value = 77;
  absl::Notification unload_called;
  auto* loader = new NiceMock<test_util::MockLoader>;
  ON_CALL(*loader, servable()).WillByDefault(Return(AnyPtr(&servable_value)));
  ON_CALL(*loader, EstimateResources(_))
      .WillByDefault(Return(absl::OkStatus()));
  ON_CALL(*loader, LoadWithMetadata(_)).WillByDefault(Return(absl::OkStatus()));
  EXPECT_CALL(*loader, Unload()).WillOnce([&]() {
    // Mutate servable_value in Unload() so TSAN flags any read-after-unload.
    servable_value = -1;
    unload_called.Notify();
  });

  TF_ASSERT_OK(manager->ManageServable(
      CreateServableData(id, std::unique_ptr<Loader>(loader))));
  absl::Notification load_done;
  manager->LoadServable(id, [&](const absl::Status& status) {
    TF_EXPECT_OK(status);
    load_done.Notify();
  });
  load_done.WaitForNotification();

  // Acquire handles on multiple threads to exercise multiple stripes, then
  // destroy the manager on a separate thread while handles are still held.
  constexpr int kNumHolderThreads = 8;
  absl::Notification release_handles;
  std::atomic<int> holders_ready{0};
  absl::Notification all_holders_ready;
  std::vector<std::unique_ptr<Thread>> holder_threads;
  holder_threads.reserve(kNumHolderThreads);
  for (int t = 0; t < kNumHolderThreads; ++t) {
    holder_threads.emplace_back(
        Env::Default()->StartThread({}, "HandleHolder", [&]() {
          ServableHandle<int64_t> handle;
          TF_ASSERT_OK(
              manager->GetServableHandle(ServableRequest::FromId(id), &handle));
          EXPECT_EQ(77, *handle);
          if (holders_ready.fetch_add(1, std::memory_order_acq_rel) + 1 ==
              kNumHolderThreads) {
            all_holders_ready.Notify();
          }
          release_handles.WaitForNotification();
          // Must still be valid and unmutated until all handles are released.
          EXPECT_EQ(77, *handle);
        }));
  }
  all_holders_ready.WaitForNotification();

  absl::Notification destructor_started;
  absl::Notification destructor_done;
  std::unique_ptr<Thread> destructor_thread(
      Env::Default()->StartThread({}, "DestroyManager", [&]() {
        destructor_started.Notify();
        manager.reset();
        destructor_done.Notify();
      }));
  destructor_started.WaitForNotification();

  // Give ~BasicManager() a brief moment to enter WaitForNoActiveHandles(), and
  // confirm Loader::Unload() has not fired while handles are held.
  Env::Default()->SleepForMicroseconds(50 * 1000);
  EXPECT_FALSE(unload_called.HasBeenNotified());
  EXPECT_FALSE(destructor_done.HasBeenNotified());

  release_handles.Notify();
  holder_threads.clear();
  unload_called.WaitForNotification();
  destructor_done.WaitForNotification();
}

// Acquiring a ServableHandle on one thread and releasing it on a different
// thread must decrement the original stripe and unblock UnloadServable().
TEST(BasicManagerHandleQuiescingTest, CrossThreadHandleAcquireAndRelease) {
  BasicManager::Options options;
  options.num_load_threads = 2;
  options.num_unload_threads = 2;
  std::unique_ptr<BasicManager> manager;
  TF_ASSERT_OK(BasicManager::Create(std::move(options), &manager));

  const ServableId id = {kServableName, 1};
  TF_ASSERT_OK(manager->ManageServable(CreateServableData(
      id, std::unique_ptr<Loader>(new TsanCheckLoader(123)))));
  absl::Notification load_done;
  manager->LoadServable(id, [&](const absl::Status& status) {
    TF_EXPECT_OK(status);
    load_done.Notify();
  });
  load_done.WaitForNotification();

  constexpr int kNumHandles = 16;
  std::vector<ServableHandle<int64_t>> handles(kNumHandles);
  std::vector<std::unique_ptr<Thread>> acquirers;
  acquirers.reserve(kNumHandles);
  for (int i = 0; i < kNumHandles; ++i) {
    acquirers.emplace_back(
        Env::Default()->StartThread({}, "Acquirer", [&, i]() {
          TF_ASSERT_OK(manager->GetServableHandle(ServableRequest::FromId(id),
                                                  &handles[i]));
          EXPECT_EQ(123, *handles[i]);
        }));
  }
  acquirers.clear();

  absl::Notification unload_done;
  manager->UnloadServable(id, [&](const absl::Status& status) {
    TF_EXPECT_OK(status);
    unload_done.Notify();
  });

  // Release each handle on a brand-new thread (different from the acquirer).
  std::vector<std::unique_ptr<Thread>> releasers;
  releasers.reserve(kNumHandles);
  for (int i = 0; i < kNumHandles; ++i) {
    releasers.emplace_back(
        Env::Default()->StartThread({}, "Releaser", [&, i]() {
          EXPECT_EQ(123, *handles[i]);
          handles[i] = ServableHandle<int64_t>();
        }));
  }
  releasers.clear();

  unload_done.WaitForNotification();
}

}  // namespace
}  // namespace serving
}  // namespace tensorflow
