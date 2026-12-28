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

#ifndef TENSORFLOW_SERVING_MODEL_SERVERS_METRIC_UTIL_H_
#define TENSORFLOW_SERVING_MODEL_SERVERS_METRIC_UTIL_H_

#include <string>

#include "absl/base/attributes.h"
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "tensorflow_serving/core/servable_state_monitor.h"
#include "tensorflow_serving/model_servers/server_core.h"

namespace tensorflow {
namespace serving {

// Sentinel label used in request metrics when the requested model name does
// not match any servable known to the server. Note that if a server loads a
// model literally named "__unknown__", its metrics will share this bucket.
inline constexpr absl::string_view kUnknownModelName = "__unknown__";

// Returns `model_name` for request metrics if the request succeeded or if
// `model_name` has been observed by `core`'s servable state monitor; otherwise
// returns `kUnknownModelName` to bound metric label cardinality.
inline absl::string_view GetMetricModelName(const ServerCore& core,
                                            const std::string& model_name
                                                ABSL_ATTRIBUTE_LIFETIME_BOUND,
                                            const absl::Status& status) {
  if (status.ok()) {
    return model_name;
  }
  if (!model_name.empty()) {
    const ServableStateMonitor* monitor = core.servable_state_monitor();
    if (monitor != nullptr && monitor->HasServable(model_name)) {
      return model_name;
    }
  }
  return kUnknownModelName;
}

}  // namespace serving
}  // namespace tensorflow

#endif  // TENSORFLOW_SERVING_MODEL_SERVERS_METRIC_UTIL_H_
