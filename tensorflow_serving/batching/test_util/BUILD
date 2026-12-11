# Description: Tensorflow Serving batching test utilities.

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
# Placeholder: load py_binary

package(
    default_visibility = ["//tensorflow_serving:internal"],
    features = ["-layering_check"],
)

licenses(["notice"])

filegroup(
    name = "all_files",
    srcs = glob(
        ["**/*"],
        exclude = [
            "**/METADATA",
            "**/OWNERS",
        ],
    ),
)

cc_library(
    name = "puppet_batch_scheduler",
    testonly = 1,
    hdrs = ["puppet_batch_scheduler.h"],
    visibility = ["//visibility:private"],
    deps = [
        "@org_tensorflow//tensorflow/core:tensorflow",
        "@org_tensorflow//tensorflow/core/kernels/batching_util:batch_scheduler",
    ],
)

cc_test(
    name = "puppet_batch_scheduler_test",
    srcs = [
        "puppet_batch_scheduler_test.cc",
    ],
    deps = [
        ":puppet_batch_scheduler",
        "//tensorflow_serving/core/test_util:test_main",
        "@org_tensorflow//tensorflow/core:lib",
        "@org_tensorflow//tensorflow/core:test",
    ],
)

# script that generates saved_model for matrix_half_plus_two model.
py_binary(
    name = "matrix_half_plus_two_saved_model",
    srcs = ["matrix_half_plus_two_saved_model.py"],
    exec_properties = select({
        # copybara:uncomment_begin(google-only)
        # "//tools/cpp:asan_build": {"cpp_link.mem": "20g"},
        # copybara:uncomment_end
        "//conditions:default": None,
    }),
    srcs_version = "PY3",
    type_checking = False,
)
