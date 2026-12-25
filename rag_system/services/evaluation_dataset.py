"""Read a local evaluation question set without modifying it."""
import hashlib
import json
from pathlib import Path


DATASET_DIR = Path(__file__).resolve().parents[2] / "evaluation_data"


def load_local_questions(directory: Path = DATASET_DIR) -> tuple[list[dict], dict]:
    manifest = json.loads((directory / "active_benchmark.json").read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict):
        raise ValueError("题集配置必须是 JSON 对象")
    filename = manifest.get("file")
    if not isinstance(filename, str) or Path(filename).name != filename:
        raise ValueError("题集配置中的文件名无效")
    dataset = json.loads((directory / filename).read_text(encoding="utf-8-sig"))
    if not isinstance(dataset, dict) or not all(
        isinstance(manifest.get(key), str) and manifest[key].strip() for key in ("benchmark_id", "version")
    ):
        raise ValueError("题集内容或配置标识无效")
    if any(dataset.get(key) != manifest.get(key) for key in ("benchmark_id", "version")):
        raise ValueError("题集标识或版本与配置不一致")
    cases = dataset.get("cases")
    if not isinstance(cases, list) or len(cases) != 100 or dataset.get("case_count") != len(cases):
        raise ValueError("本地题集必须包含 100 道题")
    ids = set()
    for case in cases:
        if not isinstance(case, dict) or not all(
            isinstance(case.get(k), str) and case[k].strip() for k in ("id", "query", "ground_truth")
        ) or case["id"] in ids:
            raise ValueError("题目 ID、问题或参考答案缺失，或题目 ID 重复")
        ids.add(case["id"])
    digest = hashlib.sha256(json.dumps(dataset, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return cases, {"benchmark_id": dataset["benchmark_id"], "version": dataset["version"],
                   "dataset_sha256": digest}
