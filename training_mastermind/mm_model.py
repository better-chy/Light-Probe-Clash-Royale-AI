"""External actor, separate value function and portable run paths."""

import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "training_stage2/data"
DEFAULT = HERE / "configs/config_mm_furnace_4090.json"
WEIGHTS_SHA = "b6cdfdbeb722ad5202749f63187d874ef12c1113d7c7d38af689fc4946186514"
TABLES_SHA = "cae81bb2f7bc44603aacb1c399b3f40faf4fe5724f3be24a70be196a652d9f7e"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup(config=DEFAULT):
    cfg = read(config)
    # Keep imports from external model/engine/agent trees read-only.
    sys.dont_write_bytecode = True
    mm = Path(cfg["mastermind_dir"])
    forge = Path(cfg["crforge_dir"])
    root = Path(cfg["runs_dir"])
    if not all(x.is_absolute() and x.is_relative_to(root) for x in (mm, forge)):
        raise ValueError("Check runs_dir and external model and engine roots")
    cfg["orig"] = str(mm / "weights/mastermind_v1.pt")
    if (
        sha(cfg["orig"]) != WEIGHTS_SHA
        or sha(mm / "mastermind/data/tables.json.gz") != TABLES_SHA
    ):
        raise ValueError("Unexpected upstream checkpoint or tables")
    if not cfg["live_queue"] or cfg["amp"] != "bf16" or cfg["epochs"] != 1:
        raise ValueError("Only restricted queue, BF16 and one PPO epoch supported")
    sys.path[:0] = [str(mm), str(forge / "python")]
    if not os.getenv("JAVA_HOME"):
        java = next((Path.home() / ".gradle/jdks").glob("*21*/bin/java"), None)
        if java:
            os.environ["JAVA_HOME"] = str(java.parents[1])
    return cfg


def run_dir(cfg, name):
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Expected a single run name")
    p = Path(cfg["runs_dir"]) / name
    if p.is_symlink():
        raise ValueError("Refusing symlink")
    return p


def load_actor(path, device="cpu"):
    from mastermind.model import MastermindActor, MastermindConfig

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format"] != "mastermind-actor-v1":
        raise ValueError("Expected mastermind-actor-v1")
    actor = MastermindActor(MastermindConfig.from_dict(payload["config"]))
    actor.load_state_dict(payload["state_dict"], strict=True)
    return actor.to(device).eval()


class TrainingPolicy:
    """AMP boundary shared by unmodified StreamingHistory and chunk replay.

    Let temporal attention, FFNs, decision fusion and gate/candidate heads use
    BF16. Spatial errors propagate through both rings and the hybrid tile CNN,
    so keep these sensitive projections in FP32, independent of batch shape.
    This view does not own, copy, rename or re-register any parameters.
    """

    def __init__(self, actor):
        self.actor = actor

    def __getattr__(self, name):
        return getattr(self.actor, name)

    def encode_board(self, *xs):
        with torch.autocast(xs[0].device.type, enabled=False):
            return self.actor.encode_board(*xs)

    def extract_scene_tokens(self, board, mask):
        with torch.autocast(board.device.type, enabled=False):
            return self.actor.extract_scene_tokens(board, mask)

    def short_pool_proj(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return self.actor.short_pool_proj(x.float())

    def make_long_token(self, *xs):
        with torch.autocast(xs[0].device.type, enabled=False):
            return self.actor.make_long_token(*xs)

    def tile_head(self, *xs):
        with torch.autocast(xs[0].device.type, enabled=False):
            return self.actor.tile_head(
                *(x.float() if x.is_floating_point() else x for x in xs)
            )


class MastermindCritic(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.RMSNorm(384, eps=1e-6),
            nn.Linear(384, 384),
            nn.SiLU(),
            nn.Linear(384, 192),
            nn.SiLU(),
            nn.Linear(192, 1),
        )
        nn.init.normal_(self[-1].weight, std=0.01)
        nn.init.zeros_(self[-1].bias)

    def forward(self, d):
        with torch.autocast(d.device.type, enabled=False):
            return super().forward(d.float()).squeeze(-1)


def fingerprint(model):
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def export_actor_checkpoint(actor, path):
    c = actor.config
    save(
        path,
        {
            "format": "mastermind-actor-v1",
            "architecture": c.architecture,
            "feature_revision": c.feature_revision,
            "config": c.to_dict(),
            "state_dict": actor.state_dict(),
        },
    )
