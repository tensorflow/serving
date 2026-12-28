/* Copyright 2023 Google Inc. All Rights Reserved.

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

#include "tensorflow_serving/servables/tensorflow/tfrt_servable.h"

#include <stdint.h>

#include <functional>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>

#include "absl/base/call_once.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "tensorflow/cc/saved_model/signature_constants.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/threadpool_options.h"
#include "tensorflow/core/framework/function.h"
#include "tensorflow/core/framework/function.pb.h"
#include "tensorflow/core/framework/graph.pb.h"
#include "tensorflow/core/framework/node_def.pb.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor.pb.h"
#include "tensorflow/core/graph/graph.h"
#include "tensorflow/core/platform/tracing.h"  // NOLINT
#include "tensorflow/core/tfrt/graph_executor/graph_executor.h"
#include "tensorflow/core/tfrt/saved_model/saved_model.h"
#include "tensorflow/core/tfrt/utils/tfrt_graph_execution_state.h"
#include "tensorflow_serving/apis/classification.pb.h"
#include "tensorflow_serving/apis/get_model_metadata.pb.h"
#include "tensorflow_serving/apis/inference.pb.h"
#include "tensorflow_serving/apis/predict.pb.h"
#include "tensorflow_serving/apis/regression.pb.h"
#include "tensorflow_serving/servables/tensorflow/predict_response_tensor_serialization_option.h"
#include "tensorflow_serving/servables/tensorflow/saved_model_config_util.h"
#include "tensorflow_serving/servables/tensorflow/servable.h"
#include "tensorflow_serving/servables/tensorflow/tfrt_classifier.h"
#include "tensorflow_serving/servables/tensorflow/tfrt_multi_inference.h"
#include "tensorflow_serving/servables/tensorflow/tfrt_predict_util.h"
#include "tensorflow_serving/servables/tensorflow/tfrt_regressor.h"
#include "tensorflow_serving/servables/tensorflow/tfrt_saved_model_source_adapter.pb.h"
#include "tensorflow_serving/servables/tensorflow/thread_pool_factory.h"
#include "tensorflow_serving/util/oss_or_google.h"

namespace tensorflow {
namespace serving {
namespace {

constexpr absl::string_view kStreamResultsOp = "PwStreamResults";

bool HasStreamResultsOp(const GraphDef& graph_def) {
  for (const NodeDef& node : graph_def.node()) {
    if (node.op() == kStreamResultsOp) {
      return true;
    }
  }
  for (const FunctionDef& function : graph_def.library().function()) {
    for (const NodeDef& node : function.node_def()) {
      if (node.op() == kStreamResultsOp) {
        return true;
      }
    }
  }
  return false;
}

bool HasStreamResultsOp(
    const tfrt_stub::TfrtGraphExecutionState& execution_state) {
  if (const GraphDef* original_graph_def = execution_state.original_graph_def();
      original_graph_def != nullptr) {
    return HasStreamResultsOp(*original_graph_def);
  }
  const FunctionLibraryDefinition& flib_def = execution_state.flib_def();
  for (const std::string& func_name : flib_def.ListFunctionNames()) {
    const FunctionDef* fdef = flib_def.Find(func_name);
    if (fdef == nullptr) continue;
    for (const NodeDef& node : fdef->node_def()) {
      if (node.op() == kStreamResultsOp) {
        return true;
      }
    }
  }
  for (const Node* node : execution_state.graph().op_nodes()) {
    if (node->type_string() == kStreamResultsOp) {
      return true;
    }
  }
  return false;
}

bool SavedModelHasStreamResultsOp(const tfrt_stub::SavedModel& saved_model) {
  if (HasStreamResultsOp(saved_model.GetMetaGraphDef().graph_def())) {
    return true;
  }
  if (const auto* saved_model_impl =
          dynamic_cast<const tfrt_stub::SavedModelImpl*>(&saved_model);
      saved_model_impl != nullptr) {
    return HasStreamResultsOp(
        saved_model_impl->graph_executor().graph_execution_state());
  }
  return false;
}

}  // namespace

TfrtSavedModelServable::TfrtSavedModelServable(
    absl::string_view name, int64_t version, const TfrtSavedModelConfig& config,
    const SavedModelConfig& model_config,
    std::unique_ptr<tfrt_stub::SavedModel> saved_model,
    ThreadPoolFactory* thread_pool_factory,
    std::function<std::unique_ptr<RequestRecorder>(TfrtSavedModelServable&)>
        recorder_creator)
    : Servable(name, version, model_config.critical()),
      saved_model_(std::move(saved_model)),
      config_(config),
      thread_pool_factory_(thread_pool_factory),
      recorder_creator_(std::move(recorder_creator)) {
  switch (config_.predict_response_tensor_serialization_option()) {
    case TfrtSavedModelConfig::AS_PROTO_FIELD: {
      predict_response_tensor_serialization_option_ =
          internal::PredictResponseTensorSerializationOption::kAsProtoField;
      break;
    }
    case TfrtSavedModelConfig::AS_PROTO_CONTENT: {
      predict_response_tensor_serialization_option_ =
          internal::PredictResponseTensorSerializationOption::kAsProtoContent;
      break;
    }
    default: {
      predict_response_tensor_serialization_option_ =
          internal::PredictResponseTensorSerializationOption::kAsProtoField;
      break;
    }
  }
}

tfrt_stub::SavedModel::RunOptions
TfrtSavedModelServable::GetTFRTSavedModelRunOptions(
    const Servable::RunOptions& run_options) const {
  tfrt_stub::SavedModel::RunOptions options;
  if (run_options.deadline != absl::InfiniteFuture()) {
    options.deadline = absl::ToChronoTime(run_options.deadline);
  }
  options.validate_input_specs = config_.validate_input_specs();
  options.validate_input_specs_dry_run = config_.validate_input_specs_dry_run();
  if (run_options.disable_host_compilation) {
    options.disable_compilation = true;
  }
  options.priority = run_options.priority;
#ifdef TENSORFLOW_SERVING_GOOGLE
  // Not in the open source build: its TensorFlow version does not have these
  // options yet, and its RunOptions has no admission order.
  if (config_.enable_latency_priority()) {
    options.latency_priority = run_options.latency_priority;
    if (run_options.admission_order != 0) {
      options.admission_order = run_options.admission_order;
    }
  }
#endif
  options.rpc_deadline_for_batching_task_cancellation =
      run_options.rpc_deadline_for_batching_task_cancellation;
  options.is_rpc_cancelled_callback = run_options.is_rpc_cancelled_callback;
  return options;
}

absl::Status TfrtSavedModelServable::Classify(
    const RunOptions& run_options, const ClassificationRequest& request,
    ClassificationResponse* response) {
  TRACELITERAL("TfrtSavedModelServable::Classify");
  auto recorder = CreateRecorder();
  return RunClassify(GetTFRTSavedModelRunOptions(run_options), version(),
                     saved_model_.get(), request, response);
}

absl::Status TfrtSavedModelServable::Regress(const RunOptions& run_options,
                                             const RegressionRequest& request,
                                             RegressionResponse* response) {
  TRACELITERAL("TfrtSavedModelServable::Regress");
  auto recorder = CreateRecorder();
  return RunRegress(GetTFRTSavedModelRunOptions(run_options), version(),
                    saved_model_.get(), request, response);
}

absl::Status TfrtSavedModelServable::Predict(const RunOptions& run_options,
                                             const PredictRequest& request,
                                             PredictResponse* response) {
  TRACELITERAL("TfrtSavedModelServable::Predict");
  auto recorder = CreateRecorder();
  return internal::RunPredict(
      GetTFRTSavedModelRunOptions(run_options), version(),
      predict_response_tensor_serialization_option_, saved_model_.get(),
      request, response,
      thread_pool_factory_ == nullptr
          ? tsl::thread::ThreadPoolOptions()
          : thread_pool_factory_->GetThreadPools().get());
}

bool TfrtSavedModelServable::SupportsStreamedOutputs() {
  absl::call_once(supports_streamed_outputs_once_, [this]() {
    supports_streamed_outputs_ = SavedModelHasStreamResultsOp(*saved_model_);
  });
  return supports_streamed_outputs_;
}

// TODO(b/288096487): Add a unit test once we have the streaming model in OSS.
absl::StatusOr<std::unique_ptr<PredictStreamedContext>>
TfrtSavedModelServable::PredictStreamed(
    const RunOptions& run_options,
    absl::AnyInvocable<void(absl::StatusOr<PredictResponse>)>
        response_callback) {
  auto recorder = CreateRecorder();
  const bool supports_streamed_outputs = SupportsStreamedOutputs();
  return std::make_unique<HandshakeEnabledPredictStreamedContext>(
      [this, run_options, supports_streamed_outputs,
       response_callback = std::move(response_callback)](
          const PredictRequest& request) mutable -> absl::Status {
        TRACELITERAL("TfrtSavedModelServable::PredictStreamed");

        auto tfrt_run_options = GetTFRTSavedModelRunOptions(run_options);

        std::string signature_name =
            request.model_spec().signature_name().empty()
                ? kDefaultServingSignatureDefKey
                : request.model_spec().signature_name();

        tensorflow::serving::ModelSpec model_spec = request.model_spec();
        model_spec.set_signature_name(signature_name);
        model_spec.mutable_version()->set_value(version());

        // TFRT fails the whole run with "does not support streaming" if a
        // streamed output callback is set for a model without stream ops, so
        // only install it for models that can use it.
        if (supports_streamed_outputs) {
          tfrt_run_options.streamed_output_callback =
              [&](absl::flat_hash_map<std::string, tensorflow::Tensor>
                      outputs) {
                tensorflow::serving::PredictResponse response;
                *response.mutable_model_spec() = model_spec;

                for (const auto& [output_key, output_tensor] : outputs) {
                  tensorflow::TensorProto& tensor_proto =
                      (*response.mutable_outputs())[output_key];

                  // TODO(b/288096487): We are assuming
                  // predict_response_tensor_serialization_option_ ==
                  // kAsProtoField. The proper way is to check serialize based
                  // on the value of
                  // predict_response_tensor_serialization_option_.
                  output_tensor.AsProtoField(&tensor_proto);
                }

                response_callback(std::move(response));
                // TODO(b/288096487): Add streamz support.
              };
        }

        // Streaming graphs emit their responses through
        // `tfrt_run_options.streamed_output_callback` above (their signature
        // return tensors are ignored). Non-streaming graphs return their
        // single response here.
        PredictResponse response;
        TF_RETURN_IF_ERROR(internal::RunPredict(
            tfrt_run_options, version(),
            predict_response_tensor_serialization_option_, saved_model_.get(),
            request, &response,
            thread_pool_factory_ == nullptr
                ? tsl::thread::ThreadPoolOptions()
                : thread_pool_factory_->GetThreadPools().get()));
        if (!supports_streamed_outputs && response.outputs_size() > 0) {
          response_callback(std::move(response));
        }
        return absl::OkStatus();
      });
}

absl::Status TfrtSavedModelServable::MultiInference(
    const RunOptions& run_options, const MultiInferenceRequest& request,
    MultiInferenceResponse* response) {
  TRACELITERAL("TfrtSavedModelServable::MultiInference");
  auto recorder = CreateRecorder();
  return RunMultiInference(GetTFRTSavedModelRunOptions(run_options), version(),
                           saved_model_.get(), request, response);
}

absl::Status TfrtSavedModelServable::Suspend() {
  TRACELITERAL("TfrtSavedModelServable::Suspend");
  absl::MutexLock lock(paging_mu_);
  if (!suspend_fn_) {
    return absl::UnimplementedError("Suspend is not implemented");
  }
  if (suspended_) {
    return absl::OkStatus();
  }
  absl::Status status = suspend_fn_(this);
  if (status.ok()) {
    suspended_ = true;
  }
  return status;
}

absl::Status TfrtSavedModelServable::Resume() {
  TRACELITERAL("TfrtSavedModelServable::Resume");
  absl::MutexLock lock(paging_mu_);
  if (!resume_fn_) {
    return absl::UnimplementedError("Resume is not implemented");
  }
  if (!suspended_) {
    return absl::OkStatus();
  }
  absl::Status status = resume_fn_(this);
  if (status.ok()) {
    suspended_ = false;
  }
  return status;
}

namespace {

absl::Status ValidateGetModelMetadataRequest(
    const GetModelMetadataRequest& request) {
  for (const auto& metadata_field : request.metadata_field()) {
    if (metadata_field != kSignatureDef) {
      return absl::InvalidArgumentError(
          absl::StrCat("Metadata field ", metadata_field, " is not supported"));
    }
  }
  return absl::OkStatus();
}

}  // namespace

RequestRecorder::~RequestRecorder() = default;

absl::Status TfrtSavedModelServable::GetModelMetadata(
    const GetModelMetadataRequest& request,
    GetModelMetadataResponse* response) {
  TRACELITERAL("TfrtSavedModelServable::GetModelMetadata");

  TF_RETURN_IF_ERROR(ValidateGetModelMetadataRequest(request));

  for (const auto& metadata_field : request.metadata_field()) {
    if (metadata_field == kSignatureDef) {
      SignatureDefMap signature_def_map;
      for (const auto& signature :
           saved_model_->GetMetaGraphDef().signature_def()) {
        // Explicitly avoid copying `SignatureDef.defaults` as they can be big.
        SignatureDef& def =
            (*signature_def_map.mutable_signature_def())[signature.first];
        def.set_method_name(signature.second.method_name());
        *def.mutable_inputs() = signature.second.inputs();
        *def.mutable_outputs() = signature.second.outputs();
      }

      auto* response_model_spec = response->mutable_model_spec();
      response_model_spec->set_name(std::string(name()));
      response_model_spec->mutable_version()->set_value(version());
      (*response->mutable_metadata())[kSignatureDef].PackFrom(
          signature_def_map);
    } else {
      return absl::InvalidArgumentError(
          absl::StrCat("MetadataField ", metadata_field, " is not supported"));
    }
  }

  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<TfrtSavedModelServable>>
CreateTfrtSavedModelServable(
    const tensorflow::tfrt_stub::SavedModel::Options& options,
    absl::string_view name, int64_t version, absl::string_view saved_model_dir,
    absl::flat_hash_set<std::string> tags) {
  TF_ASSIGN_OR_RETURN(
      auto saved_model,
      tensorflow::tfrt_stub::SavedModelImpl::LoadSavedModel(
          options, saved_model_dir,
          std::unordered_set<std::string>(tags.begin(), tags.end())));

  TF_ASSIGN_OR_RETURN(
      auto saved_model_config,
      LoadSavedModelConfigOrDefault(std::string(saved_model_dir)));

  TfrtSavedModelConfig config;
  return std::make_unique<TfrtSavedModelServable>(
      name, version, config, saved_model_config, std::move(saved_model),
      /*thread_pool_factory=*/nullptr);
}

}  // namespace serving
}  // namespace tensorflow
