# Copyright 2026 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Host-side caches of fixed model metadata for the reverse mode.

The diff API records each call with shallow copies of its Model, so a cache keyed by the Model
object would miss on every recorded call. These caches are keyed by the identities of the model
arrays a value is computed from, which the copies share, and their entries are dropped with the
first of those arrays.

A view of the same memory, such as the fresh wp.array views an FFI callback receives, misses these
caches. create_backward_context records the values it caches (record), and the backward answers
misses from that record (use), so that it needs no device reads under CUDA graph capture.
"""

import contextlib
import contextvars
import weakref
from typing import Callable, Iterator, TypeVar

import warp as wp

T = TypeVar("T")
# The record being filled, and the one answering misses, by cache and call site.
_RECORDING: contextvars.ContextVar[dict | None] = contextvars.ContextVar("recording", default=None)
_RECORD: contextvars.ContextVar[dict | None] = contextvars.ContextVar("record", default=None)


@contextlib.contextmanager
def record() -> Iterator[dict]:
  """Collects the values cached() returns in the block, for use()."""
  values = {}
  token = _RECORDING.set(values)
  try:
    yield values
  finally:
    _RECORDING.reset(token)


@contextlib.contextmanager
def use(values: dict | None) -> Iterator[None]:
  """Answers cached() misses in the block from a record() of the same model."""
  token = _RECORD.set(values)
  try:
    yield
  finally:
    _RECORD.reset(token)


def cached(cache: dict, arrays: tuple[wp.array, ...], compute: Callable[[], T]) -> T:
  """Returns compute(), cached in cache by the identities of the arrays it reads.

  Computing reads device memory, so it raises during CUDA graph capture: fill the cache before,
  for example with create_backward_context. A miss inside use() returns the recorded value of the
  same call site instead.
  """
  site = (id(cache), compute.__code__)
  key = id(arrays[0])
  entry = cache.get(key)
  if entry is not None and len(entry[0]) == len(arrays) and all(ref() is a for ref, a in zip(entry[0], arrays)):
    value = entry[1]
  else:
    recorded = _RECORD.get()
    if recorded is not None and site in recorded:
      return recorded[site]
    if wp.get_device().is_capturing:
      raise NotImplementedError("call create_backward_context or record a supported step before CUDA graph capture")
    value = compute()
    refs = (weakref.ref(arrays[0], lambda _: cache.pop(key, None)),) + tuple(weakref.ref(a) for a in arrays[1:])
    cache[key] = (refs, value)
  recording = _RECORDING.get()
  if recording is not None:
    recording[site] = value
  return value
