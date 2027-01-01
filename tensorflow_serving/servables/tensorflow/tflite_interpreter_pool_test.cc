/* Copyright 2021 Google Inc. All Rights Reserved.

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
#include "tensorflow_serving/servables/tensorflow/tflite_interpreter_pool.h"

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/attributes.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "tensorflow/core/example/example.pb.h"
#include "tensorflow/core/example/feature.pb.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/lite/kernels/parse_example/parse_example.h"
#include "tensorflow/lite/kernels/register.h"
#include "tensorflow_serving/test_util/test_util.h"

namespace tensorflow {
namespace serving {
namespace internal {

using tensorflow::gtl::ArraySlice;

constexpr char kParseExampleModel[] =
    "/servables/tensorflow/testdata/parse_example_tflite/00000123/"
    "model.tflite";

[[maybe_unused]] constexpr char kMobileNetModel[] =
    "/servables/tensorflow/testdata/mobilenet_v1_quant_tflite/00000123/"
    "model.tflite";

TEST(TfLiteInterpreterPool, CreateTfLiteInterpreterPoolTest) {
  std::string model_bytes;
  TF_ASSERT_OK(ReadFileToString(Env::Default(),
                                test_util::TestSrcDirPath(kParseExampleModel),
                                &model_bytes));
#if FLATBUFFERS_LITTLEENDIAN == 0
  tflite::FlatBufferModel::ByteSwapSerializedModel(&model_bytes, false);
#endif
  auto model = tflite::FlatBufferModel::BuildFromModel(
      flatbuffers::GetRoot<tflite::Model>(model_bytes.data()));
  int pool_size = 1;
  const tensorflow::SessionOptions options;
  std::unique_ptr<TfLiteInterpreterPool> interpreter_pool;
  TF_ASSERT_OK(TfLiteInterpreterPool::CreateTfLiteInterpreterPool(
      model.get(), options, pool_size, interpreter_pool));

  auto interpreter = interpreter_pool->GetInterpreter();
  interpreter_pool->ReturnInterpreter(std::move(interpreter));
  interpreter_pool.reset();

  pool_size = 2;
  TF_ASSERT_OK(TfLiteInterpreterPool::CreateTfLiteInterpreterPool(
      model.get(), options, pool_size, interpreter_pool));
  interpreter = interpreter_pool->GetInterpreter();
  interpreter_pool->ReturnInterpreter(std::move(interpreter));
  auto next_interpreter = interpreter_pool->GetInterpreter();
  interpreter_pool->ReturnInterpreter(std::move(next_interpreter));
  interpreter = interpreter_pool->GetInterpreter();
  next_interpreter = interpreter_pool->GetInterpreter();
  interpreter_pool->ReturnInterpreter(std::move(interpreter));
  interpreter_pool->ReturnInterpreter(std::move(next_interpreter));
  interpreter_pool.reset();
}

int GetTensorSize(const TfLiteTensor* tflite_tensor) {
  int size = 1;
  for (int i = 0; i < tflite_tensor->dims->size; ++i) {
    size *= tflite_tensor->dims->data[i];
  }
  return size;
}

template <typename T>
std::vector<T> ExtractVector(const TfLiteTensor* tflite_tensor) {
  const T* v = reinterpret_cast<T*>(tflite_tensor->data.raw);
  return std::vector<T>(v, v + GetTensorSize(tflite_tensor));
}

template <>
std::vector<std::string> ExtractVector(const TfLiteTensor* tflite_tensor) {
  std::vector<std::string> out;
  for (int i = 0; i < tflite::GetStringCount(tflite_tensor); ++i) {
    auto ref = tflite::GetString(tflite_tensor, i);
    out.emplace_back(ref.str, ref.len);
  }
  return out;
}

TEST(TfLiteInterpreterWrapper, TfLiteInterpreterWrapperTest) {
  std::string model_bytes;
  TF_ASSERT_OK(ReadFileToString(Env::Default(),
                                test_util::TestSrcDirPath(kParseExampleModel),
                                &model_bytes));
#if FLATBUFFERS_LITTLEENDIAN == 0
  tflite::FlatBufferModel::ByteSwapSerializedModel(&model_bytes, false);
#endif
  auto model = tflite::FlatBufferModel::BuildFromModel(
      flatbuffers::GetRoot<tflite::Model>(model_bytes.data()));
  tflite::ops::builtin::BuiltinOpResolver resolver;
  tflite::ops::custom::AddParseExampleOp(&resolver);
  std::unique_ptr<tflite::Interpreter> interpreter;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter,
                                                         /*num_threads=*/1),
            kTfLiteOk);
  ASSERT_EQ(interpreter->inputs().size(), 1);
  const int idx = interpreter->inputs()[0];
  auto* tensor = interpreter->tensor(idx);
  ASSERT_EQ(tensor->type, kTfLiteString);
  int fixed_batch_size = 10;
  int actual_batch_size = 3;
  interpreter->ResizeInputTensor(idx, {fixed_batch_size});
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  auto interpreter_wrapper =
      std::make_unique<TfLiteInterpreterWrapper>(std::move(interpreter));
  interpreter_wrapper->SetBatchSize(fixed_batch_size);
  ASSERT_EQ(interpreter_wrapper->GetBatchSize(), fixed_batch_size);
  std::vector<const Tensor*> data;
  std::vector<float> expected_floats;
  std::vector<std::string> expected_strs;
  std::vector<std::string> expected_input_strs;
  TensorShape shape;
  shape.AddDim(actual_batch_size);
  Tensor t(DT_STRING, shape);
  for (int i = 0; i < actual_batch_size; ++i) {
    tensorflow::Example example;
    std::string str;
    auto* features = example.mutable_features();
    const float f = i % 2 == 1 ? 1.0 : -1.0;
    const std::string s = i % 2 == 1 ? "test" : "missing";
    expected_floats.push_back(f);
    expected_strs.push_back(s);
    (*features->mutable_feature())["x"].mutable_float_list()->add_value(
        expected_floats.back());
    (*features->mutable_feature())["y"].mutable_bytes_list()->add_value(
        expected_strs.back());
    example.SerializeToString(&str);
    t.flat<tstring>()(i) = str;
    expected_input_strs.push_back(str);
  }
  data.push_back(&t);
  ASSERT_FALSE(interpreter_wrapper->SetStringData(data, tensor, -1) ==
               absl::OkStatus());
  TF_ASSERT_OK(interpreter_wrapper->SetStringData(data, tensor, idx));
  auto wrapped = interpreter_wrapper->Get();
  ASSERT_EQ(wrapped->inputs().size(), 1);
  int input_idx = wrapped->inputs()[0];
  auto tflite_input_tensor = wrapped->tensor(input_idx);
  ASSERT_EQ(GetTensorSize(tflite_input_tensor), fixed_batch_size);
  ASSERT_EQ(tflite::GetStringCount(tflite_input_tensor), actual_batch_size);
  auto input_strs = ExtractVector<std::string>(tflite_input_tensor);
  EXPECT_THAT(input_strs, ::testing::ElementsAreArray(expected_input_strs));
  ASSERT_EQ(interpreter_wrapper->Invoke(), kTfLiteOk);
  const std::vector<int>& indices = wrapped->outputs();
  auto* tflite_tensor = wrapped->tensor(indices[0]);
  ASSERT_EQ(tflite_tensor->type, kTfLiteFloat32);
  ASSERT_EQ(GetTensorSize(tflite_tensor), fixed_batch_size);
  EXPECT_THAT(
      absl::Span<const float>(ExtractVector<float>(tflite_tensor).data(),
                              actual_batch_size),
      ::testing::ElementsAreArray(expected_floats));
  tflite_tensor = wrapped->tensor(indices[1]);
  ASSERT_EQ(tflite_tensor->type, kTfLiteString);
  ASSERT_EQ(GetTensorSize(tflite_tensor), fixed_batch_size);
  EXPECT_THAT(
      absl::Span<const std::string>(
          ExtractVector<std::string>(tflite_tensor).data(), actual_batch_size),
      ::testing::ElementsAreArray(expected_strs));
}

// Regression test: SetStringData must not heap-overflow when the input string
// tensor has rank > 1. Verifies that the buffer is not under-allocated when
// the offset table is filled for all flattened elements.
TEST(TfLiteInterpreterWrapper, SetStringDataRank2NoBufOverflow) {
  std::string model_bytes;
  TF_ASSERT_OK(ReadFileToString(Env::Default(),
                                test_util::TestSrcDirPath(kParseExampleModel),
                                &model_bytes));
  auto model = tflite::FlatBufferModel::BuildFromModel(
      flatbuffers::GetRoot<tflite::Model>(model_bytes.data()));
  tflite::ops::builtin::BuiltinOpResolver resolver;
  tflite::ops::custom::AddParseExampleOp(&resolver);
  std::unique_ptr<tflite::Interpreter> interpreter;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter,
                                                         /*num_threads=*/1),
            kTfLiteOk);
  ASSERT_EQ(interpreter->inputs().size(), 1);
  const int idx = interpreter->inputs()[0];
  auto* tflite_tensor = interpreter->tensor(idx);
  ASSERT_EQ(tflite_tensor->type, kTfLiteString);

  // Resize to accommodate a [1, K] batch: the first dimension is 1 but the
  // flattened element count is K.
  constexpr int kBatchSize = 1;
  constexpr int kK = 4;
  interpreter->ResizeInputTensor(idx, {kBatchSize * kK});
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  auto interpreter_wrapper =
      std::make_unique<TfLiteInterpreterWrapper>(std::move(interpreter));
  interpreter_wrapper->SetBatchSize(kBatchSize * kK);

  // Build a rank-2 TF tensor with shape [kBatchSize, kK] filled with strings.
  TensorShape shape;
  shape.AddDim(kBatchSize);
  shape.AddDim(kK);
  Tensor t(DT_STRING, shape);
  for (int i = 0; i < kBatchSize * kK; ++i) {
    t.flat<tstring>()(i) = absl::StrCat("s", i);
  }
  std::vector<const Tensor*> data = {&t};

  // With the fix, SetStringData must succeed without heap corruption and encode
  // all kBatchSize * kK strings into the TFLite buffer.
  TF_ASSERT_OK(interpreter_wrapper->SetStringData(data, tflite_tensor, idx));
  EXPECT_EQ(tflite::GetStringCount(tflite_tensor), kBatchSize * kK);
  for (int i = 0; i < kBatchSize * kK; ++i) {
    auto ref = tflite::GetString(tflite_tensor, i);
    EXPECT_EQ(absl::string_view(ref.str, ref.len), absl::StrCat("s", i));
  }
}

// SetStringData must reject input that does not fit the int32_t offsets of the
// tflite string buffer, without touching the previously set buffer.
TEST(TfLiteInterpreterWrapper, SetStringDataRejectsOversizedInput) {
  std::string model_bytes;
  TF_ASSERT_OK(ReadFileToString(Env::Default(),
                                test_util::TestSrcDirPath(kParseExampleModel),
                                &model_bytes));
  auto model = tflite::FlatBufferModel::BuildFromModel(
      flatbuffers::GetRoot<tflite::Model>(model_bytes.data()));
  tflite::ops::builtin::BuiltinOpResolver resolver;
  tflite::ops::custom::AddParseExampleOp(&resolver);
  std::unique_ptr<tflite::Interpreter> interpreter;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter,
                                                         /*num_threads=*/1),
            kTfLiteOk);
  ASSERT_EQ(interpreter->inputs().size(), 1);
  const int idx = interpreter->inputs()[0];
  auto* tflite_tensor = interpreter->tensor(idx);
  ASSERT_EQ(tflite_tensor->type, kTfLiteString);
  interpreter->ResizeInputTensor(idx, {1});
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
  auto interpreter_wrapper =
      std::make_unique<TfLiteInterpreterWrapper>(std::move(interpreter));

  Tensor small(DT_STRING, TensorShape({1}));
  small.flat<tstring>()(0) = "small";
  TF_ASSERT_OK(
      interpreter_wrapper->SetStringData({&small}, tflite_tensor, idx));
  const char* const buffer_before = tflite_tensor->data.raw;
  const size_t bytes_before = tflite_tensor->bytes;

  // Reference the same tensor many times, so the packed size crosses the limit
  // without the test allocating that much memory.
  constexpr int kNumRefs = 2048;
  constexpr size_t kMebibyte = size_t{1} << 20;

  // 2048 strings of 1 MiB: the string bytes alone are 2^31, one more than fits.
  Tensor strings_too_large(DT_STRING, TensorShape({1}));
  strings_too_large.flat<tstring>()(0) = std::string(kMebibyte, 'x');
  const std::vector<const Tensor*> strings_too_large_refs(kNumRefs,
                                                          &strings_too_large);
  EXPECT_FALSE(interpreter_wrapper
                   ->SetStringData(strings_too_large_refs, tflite_tensor, idx)
                   .ok());

  // 2048 strings of 1 MiB - 4 bytes: the string bytes fit (2^31 - 8192), but
  // not together with the 8200 byte header.
  Tensor header_too_large(DT_STRING, TensorShape({1}));
  header_too_large.flat<tstring>()(0) = std::string(kMebibyte - 4, 'x');
  const std::vector<const Tensor*> header_too_large_refs(kNumRefs,
                                                         &header_too_large);
  EXPECT_FALSE(interpreter_wrapper
                   ->SetStringData(header_too_large_refs, tflite_tensor, idx)
                   .ok());

  // The rejected calls left the previously set buffer in place and intact.
  EXPECT_EQ(tflite_tensor->data.raw, buffer_before);
  EXPECT_EQ(tflite_tensor->bytes, bytes_before);
  ASSERT_EQ(tflite::GetStringCount(tflite_tensor), 1);
  auto ref = tflite::GetString(tflite_tensor, 0);
  EXPECT_EQ(absl::string_view(ref.str, ref.len), "small");

  // The wrapper is still usable afterwards.
  TF_ASSERT_OK(
      interpreter_wrapper->SetStringData({&small}, tflite_tensor, idx));
}

}  // namespace internal
}  // namespace serving
}  // namespace tensorflow
