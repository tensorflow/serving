/* Copyright 2026 Google Inc. All Rights Reserved.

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

#include "tensorflow_serving/model_servers/prediction_service_impl.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>

#include "grpcpp/server_context.h"
#include "grpcpp/support/status.h"
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/lib/monitoring/collected_metrics.h"
#include "tensorflow/core/lib/monitoring/collection_registry.h"
#include "tensorflow_serving/apis/classification.pb.h"
#include "tensorflow_serving/apis/predict.pb.h"
#include "tensorflow_serving/apis/regression.pb.h"
#include "tensorflow_serving/core/availability_preserving_policy.h"
#include "tensorflow_serving/model_servers/metric_util.h"
#include "tensorflow_serving/model_servers/model_platform_types.h"
#include "tensorflow_serving/model_servers/platform_config_util.h"
#include "tensorflow_serving/model_servers/prediction_service_util.h"
#include "tensorflow_serving/model_servers/server_core.h"
#include "tensorflow_serving/servables/tensorflow/session_bundle_config.pb.h"
#include "tensorflow_serving/test_util/test_util.h"

namespace tensorflow {
namespace serving {
namespace {

constexpr absl::string_view kTestModelBasePath =
    "cc/saved_model/testdata/half_plus_two";
constexpr absl::string_view kTestModelName = "saved_model_half_plus_two";
constexpr int kTestModelVersion = 123;
constexpr absl::string_view kRequestCountMetricName =
    "/tensorflow/serving/request_count";

std::map<std::pair<std::string, std::string>, int64_t> GetRequestCountCells() {
  monitoring::CollectionRegistry::CollectMetricsOptions options;
  std::unique_ptr<monitoring::CollectedMetrics> collected_metrics =
      monitoring::CollectionRegistry::Default()->CollectMetrics(options);
  std::map<std::pair<std::string, std::string>, int64_t> counts;
  auto it = collected_metrics->point_set_map.find(
      std::string(kRequestCountMetricName));
  if (it == collected_metrics->point_set_map.end()) {
    return counts;
  }
  for (const auto& point : it->second->points) {
    std::string model_name;
    std::string status;
    for (const auto& label : point->labels) {
      if (label.name == "model_name") {
        model_name = label.value;
      } else if (label.name == "status") {
        status = label.value;
      }
    }
    counts[{model_name, status}] = point->int64_value;
  }
  return counts;
}

int64_t GetCount(
    const std::map<std::pair<std::string, std::string>, int64_t>& counts,
    absl::string_view model_name, absl::string_view status) {
  auto it = counts.find({std::string(model_name), std::string(status)});
  return it == counts.end() ? 0 : it->second;
}

class PredictionServiceImplTest : public ::testing::Test {
 public:
  static void SetUpTestSuite() {
    TF_ASSERT_OK(CreateServerCore(&server_core_));
    ASSERT_FALSE(server_core_->ListAvailableServableIds().empty());
  }

  static void TearDownTestSuite() { server_core_.reset(); }

 protected:
  PredictionServiceImplTest() {
    PredictionServiceOptions options;
    options.server_core = server_core_.get();
    options.enforce_session_run_timeout = false;
    service_ = std::make_unique<PredictionServiceImpl>(options);
  }

  static absl::Status CreateServerCore(
      std::unique_ptr<ServerCore>* server_core) {
    ModelServerConfig config;
    auto* model_config = config.mutable_model_config_list()->add_config();
    model_config->set_name(std::string(kTestModelName));
    model_config->set_base_path(
        test_util::TensorflowTestSrcDirPath(std::string(kTestModelBasePath)));
    model_config->mutable_model_version_policy()
        ->mutable_specific()
        ->add_versions(kTestModelVersion);
    model_config->set_model_platform(kTensorFlowModelPlatform);

    ServerCore::Options options;
    options.model_server_config = config;
    options.platform_config_map =
        CreateTensorFlowPlatformConfigMap(SessionBundleConfig());
    options.num_initial_load_threads = options.num_load_threads;
    options.aspired_version_policy =
        std::make_unique<AvailabilityPreservingPolicy>();
    return ServerCore::Create(std::move(options), server_core);
  }

  static std::unique_ptr<ServerCore> server_core_;
  std::unique_ptr<PredictionServiceImpl> service_;
};

std::unique_ptr<ServerCore> PredictionServiceImplTest::server_core_;

TEST_F(PredictionServiceImplTest, UnknownModelNamesRecordedUnderSentinel) {
  const auto before = GetRequestCountCells();

  {
    ::grpc::ServerContext context;
    PredictRequest request;
    request.mutable_model_spec()->set_name("unknown_predict_model");
    PredictResponse response;
    EXPECT_EQ(service_->Predict(&context, &request, &response).error_code(),
              ::grpc::StatusCode::NOT_FOUND);
  }
  {
    ::grpc::ServerContext context;
    ClassificationRequest request;
    request.mutable_model_spec()->set_name("unknown_classify_model");
    ClassificationResponse response;
    EXPECT_EQ(service_->Classify(&context, &request, &response).error_code(),
              ::grpc::StatusCode::NOT_FOUND);
  }
  {
    ::grpc::ServerContext context;
    RegressionRequest request;
    request.mutable_model_spec()->set_name("unknown_regress_model");
    RegressionResponse response;
    EXPECT_EQ(service_->Regress(&context, &request, &response).error_code(),
              ::grpc::StatusCode::NOT_FOUND);
  }
  {
    ::grpc::ServerContext context;
    PredictRequest request;
    request.mutable_model_spec()->set_name("unknown_label_model");
    request.mutable_model_spec()->set_version_label("nonexistent_label");
    PredictResponse response;
    EXPECT_EQ(service_->Predict(&context, &request, &response).error_code(),
              ::grpc::StatusCode::INVALID_ARGUMENT);
  }
  {
    ::grpc::ServerContext context;
    PredictRequest request;
    PredictResponse response;
    EXPECT_EQ(service_->Predict(&context, &request, &response).error_code(),
              ::grpc::StatusCode::INVALID_ARGUMENT);
  }

  const auto after = GetRequestCountCells();
  EXPECT_EQ(after.count({"unknown_predict_model", "NOT_FOUND"}), 0);
  EXPECT_EQ(after.count({"unknown_classify_model", "NOT_FOUND"}), 0);
  EXPECT_EQ(after.count({"unknown_regress_model", "NOT_FOUND"}), 0);
  EXPECT_EQ(after.count({"unknown_label_model", "INVALID_ARGUMENT"}), 0);
  EXPECT_EQ(after.count({"", "INVALID_ARGUMENT"}), 0);

  EXPECT_EQ(GetCount(after, kUnknownModelName, "NOT_FOUND") -
                GetCount(before, kUnknownModelName, "NOT_FOUND"),
            3);
  EXPECT_EQ(GetCount(after, kUnknownModelName, "INVALID_ARGUMENT") -
                GetCount(before, kUnknownModelName, "INVALID_ARGUMENT"),
            2);
}

TEST_F(PredictionServiceImplTest,
       KnownModelSuccessAndErrorsRecordedUnderModelName) {
  const auto before = GetRequestCountCells();

  // Successful prediction on known model.
  {
    ::grpc::ServerContext context;
    PredictRequest request;
    request.mutable_model_spec()->set_name(std::string(kTestModelName));
    Tensor input_tensor(DT_FLOAT, TensorShape({1}));
    input_tensor.flat<float>()(0) = 2.0f;
    input_tensor.AsProtoField(&(*request.mutable_inputs())["x"]);
    PredictResponse response;
    EXPECT_TRUE(service_->Predict(&context, &request, &response).ok());
  }

  // Failed prediction on known model with bad signature.
  {
    ::grpc::ServerContext context;
    PredictRequest request;
    request.mutable_model_spec()->set_name(std::string(kTestModelName));
    request.mutable_model_spec()->set_signature_name("nonexistent_signature");
    PredictResponse response;
    EXPECT_EQ(service_->Predict(&context, &request, &response).error_code(),
              ::grpc::StatusCode::FAILED_PRECONDITION);
  }

  // Failed prediction on known model with bad version.
  {
    ::grpc::ServerContext context;
    PredictRequest request;
    request.mutable_model_spec()->set_name(std::string(kTestModelName));
    request.mutable_model_spec()->mutable_version()->set_value(999);
    PredictResponse response;
    EXPECT_EQ(service_->Predict(&context, &request, &response).error_code(),
              ::grpc::StatusCode::NOT_FOUND);
  }

  const auto after = GetRequestCountCells();
  EXPECT_EQ(GetCount(after, kTestModelName, "OK") -
                GetCount(before, kTestModelName, "OK"),
            1);
  EXPECT_EQ(GetCount(after, kTestModelName, "FAILED_PRECONDITION") -
                GetCount(before, kTestModelName, "FAILED_PRECONDITION"),
            1);
  EXPECT_EQ(GetCount(after, kTestModelName, "NOT_FOUND") -
                GetCount(before, kTestModelName, "NOT_FOUND"),
            1);
}

}  // namespace
}  // namespace serving
}  // namespace tensorflow
