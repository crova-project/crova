"""Video models: campaign expansion, configs, prompt drawing and command targets (CPU, no images needed)."""
import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

from crova.video import campaign, draw_prompts
from crova.video.target import run_target

REPO = Path(__file__).resolve().parents[1]
CAMPAIGNS = sorted(REPO.glob("experiments/video_*/configs/*.yaml"))


def _target_exists(target: str) -> bool:
    if target.endswith(".py"):
        return (REPO / target).is_file()
    return importlib.util.find_spec(target) is not None


def test_campaign_configs_exist():
    assert len(CAMPAIGNS) >= 7


@pytest.mark.parametrize("config", CAMPAIGNS, ids=lambda p: p.stem)
def test_campaign_config_expands(config):
    cfg, runs = campaign.load(config)
    assert cfg["campaign"] == config.stem
    assert runs, "a campaign has at least one run"
    names = [r.name for r in runs]
    assert len(names) == len(set(names))
    for r in runs:
        image, target, *args = r.cmd
        assert image in {"diffusers", "fastvideo", "cosmos", "scorer", "vbench"}
        assert _target_exists(target), target
        # a wrapper's own target (prefix_args) must exist too
        assert all(_target_exists(a) for a in args if a.startswith("crova.video.")), args
        assert args[-2:] == ["--out", str(r.out)]
        assert r.out == Path("runs") / cfg["campaign"] / r.condition / f"{r.prompt_id}_s{r.seed}"


def test_bridge_v2_shape():
    cfg, runs = campaign.load(REPO / "experiments/video_bridge/configs/wan5b-bridge-v2.yaml")
    assert len(runs) == 3 * 48 * 4
    full = [r for r in runs if "--save-full" in r.cmd]
    assert {r.seed for r in full} == {1001}
    shipped = next(r for r in runs if r.condition == "fastvideo-shipped")
    assert shipped.cmd[:2] == ["fastvideo", "crova.video.generate.wan_fastvideo"]
    assert "--schedule" in shipped.cmd and shipped.cmd[shipped.cmd.index("--schedule") + 1] == "shipped"


def test_prompt_subset_and_condition_subset():
    cfg, runs = campaign.load(REPO / "experiments/video_crossvendor/configs/nvidia-wan5b-tf32.yaml")
    assert cfg["launcher"] == "bin/crova-video-cuda"
    repeat = [r for r in runs if r.condition == "heuristic-tf32off-repeat"]
    assert [r.prompt_id for r in repeat] == ["p000"]
    assert {r.prompt_id for r in runs} == set(cfg["prompt_ids"])


def test_unknown_prompt_ids_fail(tmp_path):
    cfg = yaml.safe_load((REPO / "experiments/video_bridge/configs/wan5b-bridge-v2.yaml").read_text())
    cfg["prompt_ids"] = ["p999"]
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True))
    with pytest.raises(SystemExit, match="p999"):
        campaign.load(path)


def test_unknown_launcher_fails(tmp_path):
    cfg = yaml.safe_load((REPO / "experiments/video_bridge/configs/wan5b-bridge-v2.yaml").read_text())
    cfg["launcher"] = "bin/wmvm"
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True))
    with pytest.raises(SystemExit, match="launcher"):
        campaign.load(path)


def test_parse_gpus():
    assert campaign.parse_gpus("0-3") == [0, 1, 2, 3]
    assert campaign.parse_gpus("0,2,5") == [0, 2, 5]
    assert campaign.parse_gpus("4") == [4]


def test_prompt_sets():
    full = yaml.safe_load((REPO / "configs/video/prompts/vbench48_v1.yaml").read_text())
    sub = yaml.safe_load((REPO / "configs/video/prompts/vbench48_v1_selection16.yaml").read_text())
    ids = [p["id"] for p in full["prompts"]]
    assert ids == [f"p{i:03d}" for i in range(48)]
    assert sub["prompt_set"] == "configs/video/prompts/vbench48_v1.yaml"
    assert len(sub["ids"]) == 16 and set(sub["ids"]) <= set(ids)


def test_draw_prompts_is_deterministic(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    for cat in draw_prompts.CATEGORIES:
        (src / f"{cat}.txt").write_text("".join(f"{cat} prompt {i}: \"quoted\" text\n" for i in range(10)))
    outs = []
    for k in range(2):
        out, sub = tmp_path / f"set{k}.yaml", tmp_path / f"sub{k}.yaml"
        monkeypatch.setattr(sys, "argv", ["draw_prompts", "--source-dir", str(src), "--vbench-commit", "abc",
                                          "--per-category", "3", "--seed", "7", "--out", str(out),
                                          "--subset-per-category", "1", "--subset-out", str(sub)])
        draw_prompts.main()
        outs.append((out.read_text().replace(str(out), ""), sub.read_text().replace(str(out), "")))
    assert outs[0] == outs[1]
    data = yaml.safe_load(outs[0][0])
    assert len(data["prompts"]) == 3 * len(draw_prompts.CATEGORIES)
    assert data["prompts"][0]["text"].endswith('"quoted" text')


def test_run_target_module_and_path(tmp_path, monkeypatch, capsys):
    script = tmp_path / "hello.py"
    script.write_text("import sys\nprint('path', sys.argv[1:])\n")
    run_target(str(script), ["a", "b"])
    pkg = tmp_path / "pkg_for_target_test"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "mod.py").write_text("import sys\nprint('module', sys.argv[1:])\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    run_target("pkg_for_target_test.mod", ["c"])
    out = capsys.readouterr().out
    assert "path ['a', 'b']" in out and "module ['c']" in out


def test_launchers_point_at_existing_files():
    for name in ("bin/crova-video", "bin/crova-video-cuda", "tools/run.sh", "tools/build.sh", "tools/pool.sh",
                 "containers/run.conf"):
        assert (REPO / name).is_file(), name


def test_move_failed_moves_unfinished_runs_aside(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "REPO", tmp_path)
    cfg = {"campaign": "c"}

    def mk(cond, pid):
        out = Path("runs/c") / cond / f"{pid}_s1001"
        return campaign.Run(cond, pid, "text", 1001, out, Path("noise/n.pt"), [])

    done, failed, todo_with_log, todo = mk("a", "p000"), mk("a", "p001"), mk("a", "p002"), mk("a", "p003")
    for r in (done, failed):
        (tmp_path / r.out).mkdir(parents=True)
    (tmp_path / done.out / "manifest.json").write_text("{}")
    (tmp_path / failed.out / "final_latent.pt").write_text("partial")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/c_a_p001_s1001_20261218T010203Z.log").write_text("interrupted")
    (tmp_path / "logs/c_a_p002_s1001_20261218T010203Z.log").write_text("died before mkdir")
    assert campaign.move_failed(cfg, [done, failed, todo_with_log, todo]) == 2
    assert done.state() == "done" and failed.state() == "todo"
    assert not campaign.run_logs(cfg, failed) and not campaign.run_logs(cfg, todo_with_log)
    moved = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    assert any(m.startswith("runs/c/_interrupted/") and m.endswith("a/p001_s1001/final_latent.pt")
               for m in moved)
    assert sum(m.startswith("logs/_interrupted/") for m in moved) == 2
    assert campaign.log_name(cfg, failed) == "c_a_p001_s1001"
