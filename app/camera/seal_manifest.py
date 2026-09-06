# SPDX-License-Identifier: Apache-2.0
"""Seal actual camera deployment files; no compiler, model load or qualification."""
import argparse
import json
import sys
from pathlib import Path

import camera_agent as camera


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment-root", type=Path, required=True)
    parser.add_argument("--context", type=int, choices=camera.CONTEXTS, required=True)
    parser.add_argument("--prefill-context", type=int, default=1024)
    parser.add_argument("--artifact-paths", type=Path, required=True,
                        help="JSON mapping the seven required roles to deployment-relative paths")
    parser.add_argument("--executor", type=Path, required=True)
    parser.add_argument("--library", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        camera.require(not args.output.exists(), "refusing to overwrite a manifest")
        paths = camera.load_json(args.artifact_paths)
        camera.require(isinstance(paths, dict)
                       and set(paths) == {*camera.ROLES, "conversion_evidence"},
                       "artifact-paths must provide the exact seven roles")
        value = camera.create_manifest(args.deployment_root, args.context,
                                       args.prefill_context, paths, args.executor, args.library)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        item = camera.record(args.output)
        camera.admit_manifest(args.output, item["sha256"], args.deployment_root, args.context)
        print(json.dumps({"status": "SEALED_FILES_NOT_QUALIFICATION", "manifest": item}))
        return 0
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"manifest sealing failed: {error}; no model was loaded. "
              "If a new manifest was written before validation failed, it is not admitted.",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
