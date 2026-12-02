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
#include <cstdint>

extern "C" {
#else
#include <stddef.h>
#include <stdint.h>
#endif

/// Fixed-width event kinds shared with C.
// NOLINTNEXTLINE(cppcoreguidelines-use-enum-class)
enum {
  MqtCudaqQdmiShot,
  MqtCudaqQdmiHistogram,
  MqtCudaqQdmiError,
};

typedef struct {
  const char* data;
  size_t size;
} MqtCudaqQdmiText;

typedef struct {
  const char* device;
  const char* format;
  const char* custom[5];
  const MqtCudaqQdmiText* programs;
  size_t programCount;
  size_t shots;
} MqtCudaqQdmiRequest;

/// A borrowed result row or error message. Shot events repeat the row count
/// times in sequence. The receiver must return normally.
typedef void (*MqtCudaqQdmiReceiver)(void* context, uint8_t kind,
                                     size_t programIndex, MqtCudaqQdmiText text,
                                     size_t count);

/// Execute specialized generic Quake MLIR text. Inputs are borrowed for this
/// call. The receiver runs synchronously and may copy the results it retains.
void mqtCudaqQdmiExecute(const MqtCudaqQdmiRequest* request, void* context,
                         MqtCudaqQdmiReceiver receive);
#ifdef __cplusplus
}
#endif
