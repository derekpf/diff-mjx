#!/bin/bash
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
#
# Vendors a mujoco_warp git checkout into mujoco/mjx/third_party/mujoco_warp.
#
# Usage, from the root `mjx/` directory:
#
#   bash mujoco/mjx/codegen/vendor_mujoco_warp.sh <mujoco_warp repo> [<ref>]
#
# <ref> defaults to HEAD. The vendored copy is exported with `git archive`, so
# uncommitted changes in the checkout are not picked up. It applies the same
# transformation as the GitHub imports of google-deepmind/mujoco_warp:
#
# - Keeps mujoco_warp/__init__.py, mujoco_warp/viewer.py, mujoco_warp/_src
#   without its tests, and the repository's pyproject.toml. Tests, test data,
#   conftest.py, record.py and testspeed.py are left out.
# - Rewrites `from mujoco_warp ...` and `import mujoco_warp as ...` to
#   mujoco.mjx.third_party.mujoco_warp, and the test data resource path in
#   _src/cli.py to the mjx package.
#
# The pyproject.toml version gets the source commit as a local version label,
# and a header comment records the source repository, ref and commit.
#
# Run update_for_mujoco_warp.sh afterwards to regenerate the MJX Warp shims.

set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: $0 <mujoco_warp repo> [<ref>]" >&2
  exit 1
fi

src_repo="$1"
ref="${2:-HEAD}"
dest="mujoco/mjx/third_party/mujoco_warp"

if [[ ! -d "mujoco/mjx/codegen" ]]; then
  echo "Run this script from the root mjx/ directory." >&2
  exit 1
fi

commit=$(git -C "${src_repo}" rev-parse --verify "${ref}^{commit}")
short_commit=$(git -C "${src_repo}" rev-parse --short=8 "${commit}")
origin=$(git -C "${src_repo}" remote get-url origin 2>/dev/null || echo "")

tmp=$(mktemp -d)
trap 'rm -rf "${tmp}"' EXIT
git -C "${src_repo}" archive "${commit}" pyproject.toml mujoco_warp \
  | tar -x -C "${tmp}"

echo "Vendoring mujoco_warp ${ref} (${commit}) into ${dest}"

rm -rf "${dest}"
mkdir -p "${dest}"
cp "${tmp}/mujoco_warp/__init__.py" "${tmp}/mujoco_warp/viewer.py" "${dest}/"
(cd "${tmp}/mujoco_warp" && find _src -name '*.py' ! -name '*_test.py') \
  | while read -r f; do
      mkdir -p "${dest}/$(dirname "${f}")"
      cp "${tmp}/mujoco_warp/${f}" "${dest}/${f}"
    done

# Rewrite the package imports.
find "${dest}" -name '*.py' -print0 | xargs -0 sed -i -E \
  -e 's/\bfrom mujoco_warp\b/from mujoco.mjx.third_party.mujoco_warp/' \
  -e 's/^(\s*)import mujoco_warp as /\1import mujoco.mjx.third_party.mujoco_warp as /'
sed -i -E \
  -e 's|epath\.resource_path\("mujoco_warp"\) / path|epath.resource_path("mjx") / "third_party/mujoco_warp" / path|' \
  "${dest}/_src/cli.py"

if leftover=$(grep -rnE '^\s*(from|import) mujoco_warp\b|resource_path\("mujoco_warp"\)' "${dest}"); then
  echo "Unrewritten mujoco_warp references:" >&2
  echo "${leftover}" >&2
  exit 1
fi

# pyproject.toml: record the source and tag the version with the commit.
{
  echo "# Vendored by mujoco/mjx/codegen/vendor_mujoco_warp.sh from"
  echo "# ${origin:-${src_repo}} ${ref} at commit ${commit}."
  sed -E "s/^version = \"([^\"+]+)\"/version = \"\1+${short_commit}\"/" \
    "${tmp}/pyproject.toml"
} > "${dest}/pyproject.toml"

echo "Done. Now run: bash mujoco/mjx/codegen/update_for_mujoco_warp.sh"
