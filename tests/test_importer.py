import torch
from safetensors.torch import load_file, save_file

from crova import importer, io
from crova.workload import Workload


def test_import_with_prompt_map(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    cases = {"arc/validation/A": [1, 2, 3], "arc/validation/B": [4, 5]}
    for cid in cases:
        save_file({"logits": torch.randn(3, 11).to(torch.bfloat16),
                   "response": torch.tensor([7, 8, 3], dtype=torch.int32),
                   "router_logits": torch.randn(2, 3, 4).to(torch.bfloat16)},
                  str(io.case_file(source, cid, ".safetensors")))
    io.write_json(tmp_path / "prompts.json", cases)
    out = tmp_path / "out"
    result = importer.run({"output": str(out), "model": "tiny", "eos_token_id": 3,
                           "logits": str(source), "prompts": str(tmp_path / "prompts.json")})
    assert result == {"cases": 2, "positions": 6}
    workload = Workload(out / "workload")
    assert sorted(workload.ids("development")) == sorted(cases)
    assert workload.cases["arc/validation/B"]["input_ids"] == [4, 5]
    copied = load_file(str(io.case_file(out / "logits", "arc/validation/A", ".safetensors")))
    original = load_file(str(io.case_file(source, "arc/validation/A", ".safetensors")))
    assert torch.equal(copied["logits"], original["logits"])
    assert io.read_json(io.case_file(out / "responses", "arc/validation/A", ".json"))["eos"]


def test_import_with_prompt_in_file(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    save_file({"logits": torch.randn(2, 11).to(torch.bfloat16), "prompt_ids": torch.tensor([1, 9]),
               "response_tokens": torch.tensor([5, 6])}, str(source / "development-000000.safetensors"))
    importer.run({"output": str(tmp_path / "out"), "model": "tiny", "eos_token_id": 3,
                  "logits": str(source)})
    workload = Workload(tmp_path / "out" / "workload")
    assert workload.cases["development-000000"]["input_ids"] == [1, 9]
