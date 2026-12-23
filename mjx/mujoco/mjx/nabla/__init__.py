# Copyright 2026 DeepMind Technologies Limited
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
"""MJX with NablaEngine's dynamics (impl='nabla').

NablaEngine (https://github.com/sailab-ai/NablaEngine) simulates the step's
dynamics on the GPU with an analytic adjoint; MJX JAX computes every other Data
field from the state the step leaves. See forward.step.
"""

import importlib.util

NABLA_INSTALLED = importlib.util.find_spec('nablaengine') is not None
