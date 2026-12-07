/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#ifdef __cplusplus
#include <cstddef>

extern "C" {
#else
#include <stddef.h>
#endif

typedef struct {
  const char* data;
  size_t size;
} MQT_CUDAQ_Buffer;

typedef struct {
  /// NUL-separated paths to provider manifests discovered by the frontend.
  MQT_CUDAQ_Buffer manifests;
  const char* device;
  const char* format;
  /// A null data pointer leaves the custom parameter unset.
  MQT_CUDAQ_Buffer custom[5];
  const MQT_CUDAQ_Buffer* programs;
  size_t programCount;
  size_t shots;
} MQT_CUDAQ_Request;

typedef struct {
  const char* bits;
  size_t count;
} MQT_CUDAQ_Outcome;

typedef struct {
  const void* outcomes;
  size_t outcomeCount;
  MQT_CUDAQ_Outcome (*getOutcome)(const void* outcomes, size_t index);
  const size_t* order;
  size_t orderSize;
} MQT_CUDAQ_Readout;

/// Receive borrowed measurement results for one program.
///
/// A null readout carries an error. Return zero to stop collection.
typedef int (*MQT_CUDAQ_Receiver)(void* context, size_t programIndex,
                                  const MQT_CUDAQ_Readout* readout,
                                  const char* error);

/// Execute specialized Quake MLIR.
///
/// Inputs are borrowed for the call. The receiver must copy results it retains.
__attribute__((visibility("default"))) void
executeMQTCUDAQRequestV3(const MQT_CUDAQ_Request* input, void* context,
                         MQT_CUDAQ_Receiver receive);
#ifdef __cplusplus
}
#endif
