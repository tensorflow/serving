/* Copyright 2017 Google Inc. All Rights Reserved.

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

#include "tensorflow_serving/core/request_logger.h"

#include <memory>
#include <string>
#include <vector>

#include "google/protobuf/any.pb.h"
#include "google/protobuf/wrappers.pb.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "tensorflow/cc/saved_model/tag_constants.h"
#include "tensorflow/core/framework/tensor.pb.h"
#include "tensorflow/core/lib/core/errors.h"
#include "tensorflow/core/lib/core/status.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/env.h"
#include "tensorflow/core/platform/threadpool.h"
#include "tensorflow_serving/apis/logging.pb.h"
#include "tensorflow_serving/apis/model.pb.h"
#include "tensorflow_serving/apis/predict.pb.h"
#include "tensorflow_serving/config/logging_config.pb.h"
#include "tensorflow_serving/core/log_collector.h"
#include "tensorflow_serving/core/stream_logger.h"
#include "tensorflow_serving/core/test_util/mock_log_collector.h"
#include "tensorflow_serving/core/test_util/mock_prediction_stream_logger.h"
#include "tensorflow_serving/core/test_util/mock_request_logger.h"
#include "tensorflow_serving/test_util/test_util.h"

namespace tensorflow {
namespace serving {
namespace {

using test_util::MockPredictionStreamLogger;
using ::testing::_;
using ::testing::DoAll;
using ::testing::HasSubstr;
using ::testing::Invoke;
using ::testing::NiceMock;
using ::testing::Return;
using ::testing::WithArg;

class RequestLoggerTest : public ::testing::Test {
 protected:
  RequestLoggerTest() {
    LoggingConfig logging_config;
    logging_config.mutable_sampling_config()->set_sampling_rate(1.0);
    log_collector_ = new NiceMock<MockLogCollector>();
    request_logger_ = std::shared_ptr<NiceMock<MockRequestLogger>>(
        new NiceMock<MockRequestLogger>(logging_config, model_tags_,
                                        log_collector_, "", -1));
  }

  const std::vector<std::string> model_tags_ = {kSavedModelTagServe,
                                                kSavedModelTagTpu};
  NiceMock<MockLogCollector>* log_collector_;
  std::shared_ptr<NiceMock<MockRequestLogger>> request_logger_;
};

TEST_F(RequestLoggerTest, Simple) {
  ModelSpec model_spec;
  model_spec.set_name("model");
  model_spec.mutable_version()->set_value(10);

  PredictRequest request;
  *request.mutable_model_spec() = model_spec;

  PredictResponse response;
  response.mutable_outputs()->insert({"tensor", TensorProto()});
  LogMetadata log_metadata;
  *log_metadata.mutable_model_spec() = model_spec;

  EXPECT_CALL(*request_logger_, CreateLogMessage(_, _, _, _))
      .WillOnce([&](const google::protobuf::Message& actual_request,
                    const google::protobuf::Message& actual_response,
                    const LogMetadata& actual_log_metadata,
                    std::unique_ptr<google::protobuf::Message>* log) {
        EXPECT_THAT(static_cast<const PredictRequest&>(actual_request),
                    test_util::EqualsProto(request));
        EXPECT_THAT(static_cast<const PredictResponse&>(actual_response),
                    test_util::EqualsProto(PredictResponse()));
        LogMetadata expected_log_metadata = log_metadata;
        expected_log_metadata.mutable_sampling_config()->set_sampling_rate(1.0);
        *expected_log_metadata.mutable_saved_model_tags() = {
            model_tags_.begin(), model_tags_.end()};
        EXPECT_THAT(actual_log_metadata,
                    test_util::EqualsProto(expected_log_metadata));
        *log =
            std::unique_ptr<google::protobuf::Any>(new google::protobuf::Any());
        return absl::OkStatus();
      });
  EXPECT_CALL(*log_collector_, CollectMessage(_))
      .WillOnce(Return(absl::OkStatus()));
  TF_ASSERT_OK(request_logger_->Log(request, PredictResponse(), log_metadata));
}

TEST_F(RequestLoggerTest, ErroringCreateLogMessage) {
  EXPECT_CALL(*request_logger_, CreateLogMessage(_, _, _, _))
      .WillRepeatedly(Return(absl::InternalError("Error")));
  EXPECT_CALL(*log_collector_, CollectMessage(_)).Times(0);
  const auto error_status =
      request_logger_->Log(PredictRequest(), PredictResponse(), LogMetadata());
  ASSERT_FALSE(error_status.ok());
  EXPECT_THAT(error_status.message(), HasSubstr("Error"));
}

TEST_F(RequestLoggerTest, ErroringCollectMessage) {
  EXPECT_CALL(*request_logger_, CreateLogMessage(_, _, _, _))
      .WillRepeatedly([&](const google::protobuf::Message& actual_request,
                          const google::protobuf::Message& actual_response,
                          const LogMetadata& actual_log_metadata,
                          std::unique_ptr<google::protobuf::Message>* log) {
        *log =
            std::unique_ptr<google::protobuf::Any>(new google::protobuf::Any());
        return absl::OkStatus();
      });
  EXPECT_CALL(*log_collector_, CollectMessage(_))
      .WillRepeatedly(Return(absl::InternalError("Error")));
  const auto error_status =
      request_logger_->Log(PredictRequest(), PredictResponse(), LogMetadata());
  ASSERT_FALSE(error_status.ok());
  EXPECT_THAT(error_status.message(), HasSubstr("Error"));
}

TEST_F(RequestLoggerTest, LoggingStreamSucceeds) {
  auto logger = std::make_unique<MockPredictionStreamLogger>();

  LogMetadata input_log_metadata;
  input_log_metadata.mutable_model_spec()->set_name("model");

  LogMetadata expected_log_metadata = input_log_metadata;
  expected_log_metadata.mutable_sampling_config()->set_sampling_rate(1.0);
  *expected_log_metadata.mutable_saved_model_tags() = {model_tags_.begin(),
                                                       model_tags_.end()};

  EXPECT_CALL(*request_logger_,
              FillLogMetadata(test_util::EqualsProto(expected_log_metadata)))
      .WillOnce(Return(expected_log_metadata));

  request_logger_->MaybeStartLoggingStream<PredictRequest, PredictResponse>(
      input_log_metadata, [logger_ptr = logger.get()]() { return logger_ptr; });

  EXPECT_CALL(*logger, CreateLogMessage(
                           test_util::EqualsProto(expected_log_metadata), _))
      .WillOnce(DoAll(WithArg<1>([](std::unique_ptr<google::protobuf::Message>* log) {
                        *log = std::make_unique<google::protobuf::Any>();
                      }),
                      Return(absl::OkStatus())));
  EXPECT_CALL(*log_collector_, CollectMessage(_))
      .WillOnce(Return(absl::OkStatus()));
  TF_ASSERT_OK(logger->LogMessage());
}

TEST_F(RequestLoggerTest, LoggingStreamRequestLoggerDiesBeforeStreamCloses) {
  auto logger = std::make_unique<MockPredictionStreamLogger>();

  LogMetadata input_log_metadata;
  input_log_metadata.mutable_model_spec()->set_name("model");

  LogMetadata expected_log_metadata = input_log_metadata;
  expected_log_metadata.mutable_sampling_config()->set_sampling_rate(1.0);
  *expected_log_metadata.mutable_saved_model_tags() = {model_tags_.begin(),
                                                       model_tags_.end()};

  EXPECT_CALL(*request_logger_,
              FillLogMetadata(test_util::EqualsProto(expected_log_metadata)))
      .WillOnce(Return(expected_log_metadata));
  request_logger_->MaybeStartLoggingStream<PredictRequest, PredictResponse>(
      input_log_metadata, [logger_ptr = logger.get()]() { return logger_ptr; });

  EXPECT_CALL(*logger, CreateLogMessage(
                           test_util::EqualsProto(expected_log_metadata), _))
      .WillOnce(DoAll(WithArg<1>([](std::unique_ptr<google::protobuf::Message>* log) {
                        *log = std::make_unique<google::protobuf::Any>();
                      }),
                      Return(absl::OkStatus())));
  EXPECT_CALL(*log_collector_, CollectMessage(_)).Times(0);

  request_logger_.reset();
  TF_ASSERT_OK(logger->LogMessage());
}

TEST_F(RequestLoggerTest, LoggingStreamStampsPerTaskSamplingConfig) {
  // Create a logger with per-task sampling config (dc="aa", rate=1.0) and a
  // top-level rate of 0.0. The constructor resolves per-task config for dc="aa"
  // and sets the effective sampling_rate to 1.0.
  LoggingConfig logging_config;
  logging_config.mutable_sampling_config()->set_sampling_rate(0.0);
  auto* per_task =
      logging_config.mutable_sampling_config()->add_per_task_sampling_configs();
  per_task->set_dc("aa");
  per_task->set_sampling_rate(1.0);

  auto* collector = new NiceMock<MockLogCollector>();
  auto request_logger = std::shared_ptr<NiceMock<MockRequestLogger>>(
      new NiceMock<MockRequestLogger>(logging_config, model_tags_, collector,
                                      "aa", 0));

  auto logger = std::make_unique<MockPredictionStreamLogger>();
  LogMetadata input_log_metadata;
  input_log_metadata.mutable_model_spec()->set_name("model");

  // The effective rate should be 1.0 (resolved from per-task config), and the
  // per_task_sampling_configs should be propagated.
  LogMetadata expected_log_metadata = input_log_metadata;
  *expected_log_metadata.mutable_sampling_config() =
      request_logger->logging_config().sampling_config();
  *expected_log_metadata.mutable_saved_model_tags() = {model_tags_.begin(),
                                                       model_tags_.end()};

  EXPECT_CALL(*request_logger,
              FillLogMetadata(test_util::EqualsProto(expected_log_metadata)))
      .WillOnce(Return(expected_log_metadata));

  request_logger->MaybeStartLoggingStream<PredictRequest, PredictResponse>(
      input_log_metadata, [logger_ptr = logger.get()]() { return logger_ptr; });

  EXPECT_CALL(*logger, CreateLogMessage(
                           test_util::EqualsProto(expected_log_metadata), _))
      .WillOnce(DoAll(WithArg<1>([](std::unique_ptr<google::protobuf::Message>* log) {
                        *log = std::make_unique<google::protobuf::Any>();
                      }),
                      Return(absl::OkStatus())));
  EXPECT_CALL(*collector, CollectMessage(_)).WillOnce(Return(absl::OkStatus()));
  TF_ASSERT_OK(logger->LogMessage());
}

// A stream logger that records the LoggingConfig passed for each callback.
class LoggingConfigCapturingStreamLogger
    : public StreamLogger<PredictRequest, PredictResponse> {
 public:
  void LogStreamRequest(PredictRequest request) override {}
  void LogStreamResponse(PredictResponse response) override {}

  const std::vector<LoggingConfig>& logging_configs() const {
    return logging_configs_;
  }

 private:
  absl::Status CreateLogMessage(
      const LogMetadata& log_metadata,
      std::unique_ptr<google::protobuf::Message>* log) override {
    return errors::Internal("Unexpected call without a logging config.");
  }

  absl::Status CreateLogMessageForLoggingConfig(
      const LogMetadata& log_metadata, const LoggingConfig& logging_config,
      std::unique_ptr<google::protobuf::Message>* log) override {
    logging_configs_.push_back(logging_config);
    *log = std::make_unique<google::protobuf::Any>();
    return absl::OkStatus();
  }

  std::vector<LoggingConfig> logging_configs_;
};

TEST_F(RequestLoggerTest, LoggingStreamPassesLoggingConfigToStreamLogger) {
  LoggingConfig logging_config;
  logging_config.mutable_sampling_config()->set_sampling_rate(1.0);
  google::protobuf::StringValue custom_logging_config;
  custom_logging_config.set_value("custom");
  logging_config.mutable_custom_logging_config()->PackFrom(
      custom_logging_config);
  auto* collector = new NiceMock<MockLogCollector>();
  auto request_logger = std::shared_ptr<NiceMock<MockRequestLogger>>(
      new NiceMock<MockRequestLogger>(logging_config, model_tags_, collector));
  ON_CALL(*request_logger, FillLogMetadata(_))
      .WillByDefault([](const LogMetadata& lm) { return lm; });

  LoggingConfigCapturingStreamLogger logger;
  request_logger->MaybeStartLoggingStream<PredictRequest, PredictResponse>(
      LogMetadata(), [&logger]() { return &logger; });

  EXPECT_CALL(*collector, CollectMessage(_)).WillOnce(Return(absl::OkStatus()));
  TF_ASSERT_OK(logger.LogMessage());
  ASSERT_EQ(logger.logging_configs().size(), 1);
  EXPECT_THAT(logger.logging_configs()[0],
              test_util::EqualsProto(request_logger->logging_config()));
}

class PerTaskSamplingTest : public ::testing::Test {
 protected:
  std::shared_ptr<NiceMock<MockRequestLogger>> CreateLogger(
      const LoggingConfig& logging_config, const std::string& dc = "",
      int task_index = -1) {
    auto* collector = new NiceMock<MockLogCollector>();
    log_collector_ = collector;

    return std::shared_ptr<NiceMock<MockRequestLogger>>(
        new NiceMock<MockRequestLogger>(logging_config,
                                        std::vector<std::string>{}, collector,
                                        dc, task_index));
  }

  NiceMock<MockLogCollector>* log_collector_ = nullptr;
};

TEST_F(PerTaskSamplingTest, DcEnforcedWhenSet) {
  LoggingConfig config;
  config.mutable_sampling_config()->set_sampling_rate(0.0);
  auto* per_task =
      config.mutable_sampling_config()->add_per_task_sampling_configs();
  per_task->set_dc("aa");
  per_task->set_sampling_rate(1.0);

  auto logger = CreateLogger(config, "aa", 0);
  EXPECT_CALL(*logger, CreateLogMessage(_, _, _, _))
      .WillRepeatedly([](const google::protobuf::Message&, const google::protobuf::Message&,
                         const LogMetadata&,
                         std::unique_ptr<google::protobuf::Message>* log) {
        *log = std::make_unique<google::protobuf::Any>();
        return absl::OkStatus();
      });

  EXPECT_CALL(*log_collector_, CollectMessage(_)).Times(100);

  LogMetadata log_metadata;
  log_metadata.mutable_model_spec()->set_name("model");
  for (int i = 0; i < 100; ++i) {
    TF_ASSERT_OK(
        logger->Log(PredictRequest(), PredictResponse(), log_metadata));
  }

  auto logger_bb = CreateLogger(config, "bb", 0);
  EXPECT_CALL(*log_collector_, CollectMessage(_)).Times(0);
  for (int i = 0; i < 100; ++i) {
    TF_ASSERT_OK(
        logger_bb->Log(PredictRequest(), PredictResponse(), log_metadata));
  }
}

TEST_F(PerTaskSamplingTest, TaskIndexEnforcedWhenSet) {
  LoggingConfig config;
  config.mutable_sampling_config()->set_sampling_rate(0.0);
  auto* per_task =
      config.mutable_sampling_config()->add_per_task_sampling_configs();
  per_task->set_task_index(0);
  per_task->set_sampling_rate(1.0);

  auto logger = CreateLogger(config, "aa", 0);
  EXPECT_CALL(*logger, CreateLogMessage(_, _, _, _))
      .WillRepeatedly([](const google::protobuf::Message&, const google::protobuf::Message&,
                         const LogMetadata&,
                         std::unique_ptr<google::protobuf::Message>* log) {
        *log = std::make_unique<google::protobuf::Any>();
        return absl::OkStatus();
      });

  EXPECT_CALL(*log_collector_, CollectMessage(_)).Times(100);

  LogMetadata log_metadata;
  log_metadata.mutable_model_spec()->set_name("model");
  for (int i = 0; i < 100; ++i) {
    TF_ASSERT_OK(
        logger->Log(PredictRequest(), PredictResponse(), log_metadata));
  }

  auto logger_task1 = CreateLogger(config, "aa", 1);
  EXPECT_CALL(*log_collector_, CollectMessage(_)).Times(0);
  for (int i = 0; i < 100; ++i) {
    TF_ASSERT_OK(
        logger_task1->Log(PredictRequest(), PredictResponse(), log_metadata));
  }
}

TEST_F(PerTaskSamplingTest, FirstMatchingConfigIsPicked) {
  LoggingConfig config;
  config.mutable_sampling_config()->set_sampling_rate(0.0);

  auto* per_task1 =
      config.mutable_sampling_config()->add_per_task_sampling_configs();
  per_task1->set_dc("aa");
  per_task1->set_sampling_rate(1.0);

  auto* per_task2 =
      config.mutable_sampling_config()->add_per_task_sampling_configs();
  per_task2->set_dc("aa");
  per_task2->set_task_index(0);
  per_task2->set_sampling_rate(0.0);

  auto logger = CreateLogger(config, "aa", 0);
  EXPECT_CALL(*logger, CreateLogMessage(_, _, _, _))
      .WillRepeatedly([](const google::protobuf::Message&, const google::protobuf::Message&,
                         const LogMetadata&,
                         std::unique_ptr<google::protobuf::Message>* log) {
        *log = std::make_unique<google::protobuf::Any>();
        return absl::OkStatus();
      });

  EXPECT_CALL(*log_collector_, CollectMessage(_)).Times(100);

  LogMetadata log_metadata;
  log_metadata.mutable_model_spec()->set_name("model");
  for (int i = 0; i < 100; ++i) {
    TF_ASSERT_OK(
        logger->Log(PredictRequest(), PredictResponse(), log_metadata));
  }
}

TEST_F(PerTaskSamplingTest, FallsBackToTopLevelSamplingRate) {
  LoggingConfig config;
  config.mutable_sampling_config()->set_sampling_rate(1.0);
  auto* per_task =
      config.mutable_sampling_config()->add_per_task_sampling_configs();
  per_task->set_dc("aa");
  per_task->set_sampling_rate(0.0);

  auto logger = CreateLogger(config, "bb", 0);
  EXPECT_CALL(*logger, CreateLogMessage(_, _, _, _))
      .WillRepeatedly([](const google::protobuf::Message&, const google::protobuf::Message&,
                         const LogMetadata&,
                         std::unique_ptr<google::protobuf::Message>* log) {
        *log = std::make_unique<google::protobuf::Any>();
        return absl::OkStatus();
      });

  EXPECT_CALL(*log_collector_, CollectMessage(_)).Times(100);

  LogMetadata log_metadata;
  log_metadata.mutable_model_spec()->set_name("model");
  for (int i = 0; i < 100; ++i) {
    TF_ASSERT_OK(
        logger->Log(PredictRequest(), PredictResponse(), log_metadata));
  }
}

TEST_F(RequestLoggerTest, ConcurrentLogging) {
  LoggingConfig logging_config;
  logging_config.mutable_sampling_config()->set_sampling_rate(0.5);
  auto* collector = new NiceMock<MockLogCollector>();
  auto logger = std::shared_ptr<NiceMock<MockRequestLogger>>(
      new NiceMock<MockRequestLogger>(logging_config, model_tags_, collector,
                                      "", -1));

  EXPECT_CALL(*logger, CreateLogMessage(_, _, _, _))
      .WillRepeatedly([](const google::protobuf::Message&, const google::protobuf::Message&,
                         const LogMetadata&,
                         std::unique_ptr<google::protobuf::Message>* log) {
        *log = std::make_unique<google::protobuf::Any>();
        return absl::OkStatus();
      });

  EXPECT_CALL(*collector, CollectMessage(_))
      .WillRepeatedly(Return(absl::OkStatus()));

  LogMetadata log_metadata;
  log_metadata.mutable_model_spec()->set_name("model");

  constexpr int kNumThreads = 8;
  constexpr int kNumRequestsPerThread = 1000;
  {
    thread::ThreadPool pool(Env::Default(), "test", kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      pool.Schedule([&]() {
        for (int i = 0; i < kNumRequestsPerThread; ++i) {
          TF_ASSERT_OK(
              logger->Log(PredictRequest(), PredictResponse(), log_metadata));
        }
      });
    }
  }
}

}  // namespace
}  // namespace serving
}  // namespace tensorflow
