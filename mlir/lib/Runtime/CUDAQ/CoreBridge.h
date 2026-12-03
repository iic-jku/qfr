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
} MqtCudaqQdmiBuffer;

typedef struct {
  const char* device;
  const char* format;
  const char* custom[5];
  const MqtCudaqQdmiBuffer* programs;
  size_t programCount;
  size_t shots;
} MqtCudaqQdmiRequest;

typedef struct {
  const char* bits;
  size_t count;
} MqtCudaqQdmiOutcome;

typedef struct {
  const void* outcomes;
  size_t outcomeCount;
  MqtCudaqQdmiOutcome (*getOutcome)(const void* outcomes, size_t index);
  const size_t* order;
  size_t orderSize;
} MqtCudaqQdmiReadout;

/// Borrowed logical counts and optional ordered outcome indices for a program,
/// or an error when readout is null. The receiver returns zero to stop.
typedef int (*MqtCudaqQdmiReceiver)(void* context, size_t programIndex,
                                    const MqtCudaqQdmiReadout* readout,
                                    const char* error);

/// Execute specialized Quake MLIR. Inputs are borrowed for the call.
/// The synchronous receiver may copy any results it retains.
void mqtCudaqQdmiExecuteV1(const MqtCudaqQdmiRequest* input, void* context,
                           MqtCudaqQdmiReceiver receive);
#ifdef __cplusplus
}
#endif
