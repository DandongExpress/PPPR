"""python tests/test_pppr.py   (CPU, about a minute; also works with pytest). Needs no dataset."""

import json
import math
import os
import sys
import tempfile

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from datasets import Frames, shift_range, simulated_spectrum, spectrum
from models import INPUTS, build
from pppr import MHP, MHPConfig, PPPR, Radar, SkeletonPrior
from pppr.losses import electromagnetic_loss, kinematic_loss, strongest
from pppr.metrics import evaluate, majpe, pa_majpe
from pppr.perturbation import channel_errors, move_away
from pppr.radar import heatmap, reflections, remove_static
from pppr.radar_simulation import simulate
from pppr.reconstruction import point_cloud, to_point_cloud
from pppr.representation import covariance, quaternion, rotation_matrix
from pppr.skeleton import BONES
from train import learning_rate, train

CFG = yaml.safe_load(open(f"{ROOT}/configs/mmradpose.yaml"))
RADAR = Radar(**CFG["radar"])
PRIOR = SkeletonPrior.load(f"{ROOT}/{CFG['prior']}")


def target(position, velocity, amplitude=1.0):
    """Range-Doppler cube of one point reflector [1, 12, 48, 48], after an ideal range and Doppler FFT."""
    p = torch.tensor(position)
    r = p.norm()
    sight = p / r
    phase = math.pi * (sight[1] * RADAR.columns("cpu") + sight[2] * RADAR.rows("cpu"))
    along = torch.sinc(torch.arange(48) - r / RADAR.range_resolution)
    doppler = torch.sinc(torch.arange(48) - 24 - velocity / RADAR.doppler_resolution)
    return (amplitude * torch.exp(1j * phase)[:, None, None] * along[:, None] * doppler)[None].to(torch.complex64)


def person(n=2, seed=0):
    """Cubes of the mean pose with random velocities, plus noise."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        centre = torch.tensor([3.5 + 0.4 * torch.rand((), generator=g), 0.3 * torch.randn((), generator=g), PRIOR.height])
        z = sum(target((centre + q).tolist(), float(1.2 * torch.randn((), generator=g))) for q in PRIOR.pose)
        out.append(z + 0.02 * torch.randn(z.shape, dtype=torch.complex64, generator=g))
    return torch.cat(out)


def test_reflection_is_found_where_the_target_is():
    position, velocity = (3.4, 0.6, -0.4), 0.78
    power, x, v, _ = reflections(remove_static(target(position, velocity)), RADAR)
    best = power[0].argmax()
    assert (x[0, best] - torch.tensor(position)).norm() < 0.15  # one range bin
    assert abs(v[best] - velocity) < 0.08  # one Doppler bin


def test_simulated_and_measured_heatmap_have_the_same_peak():
    position, velocity = (3.4, 0.6, -0.4), 0.78
    measured = heatmap(remove_static(target(position, velocity)), RADAR)
    one = torch.tensor(position).view(1, 1, 3)
    q = torch.tensor([1.0, 0, 0, 0]).view(1, 1, 4)
    v = velocity * one / one.norm()
    omega = torch.full((1, 1, 16), -20.0)
    omega[..., 13] = 0.0  # band of 7 to 10 bins, 0.55 to 0.78 m/s
    theta = PPPR(one, torch.full((1, 1, 3), 0.05), q, v, torch.zeros(1, 1), omega)
    a, b = (np.unravel_index(int(h[0].argmax()), h[0].shape) for h in (measured, simulate(theta, RADAR)))
    assert a == b


def test_quaternions():
    q = torch.nn.functional.normalize(torch.randn(500, 4, dtype=torch.float64), dim=-1)
    q = q * torch.where(q[:, :1] < 0, -1.0, 1.0)
    R = rotation_matrix(q)
    assert torch.allclose(R @ R.transpose(1, 2), torch.eye(3, dtype=R.dtype).expand(500, 3, 3), atol=1e-6)
    assert torch.allclose(quaternion(R), q, atol=1e-5)


def test_pack_and_covariance():
    theta = MHP(RADAR, PRIOR, MHPConfig(steps=0))(person())
    x = theta.pack()
    assert x.shape == (2, 26, 30) and torch.isfinite(x).all()
    assert torch.equal(PPPR.unpack(x).pack(), x)
    values = torch.linalg.eigvalsh(covariance(theta))
    assert torch.allclose(values, (theta.s**2).sort(-1).values, atol=1e-5)
    assert torch.allclose(theta.omega.exp().sum(-1), theta.beta.exp(), rtol=1e-3)  # the Doppler bands add up to the power


def test_heatmap_drives_the_optimisation():
    z = person()
    mhp = MHP(RADAR, PRIOR)
    measured = heatmap(remove_static(z), RADAR)
    assert torch.allclose(heatmap(remove_static(z), RADAR, (12, 36)), measured[:, :, 12:36])
    mask, _ = strongest(measured, 0.1)
    p = mhp(z).p.clone().requires_grad_()
    theta = MHP(RADAR, PRIOR, MHPConfig(steps=0))(z)
    theta.p = p
    electromagnetic_loss(simulate(theta, RADAR) + 1e-9, measured, mask).sum().backward()
    assert p.grad.abs().max() > 0  # L_EM has a gradient
    assert (mhp(z).p - mhp(person(seed=1)).p).abs().max() > 0.01  # other radar data, other result


def test_optimisation_improves_both_constraints_and_frames_are_independent():
    z = person(3)
    theta, info = MHP(RADAR, PRIOR)(z, report=True)
    assert (info["iou_after"] > info["iou_before"]).all() and (info["kine_after"] < info["kine_before"]).all()
    alone = MHP(RADAR, PRIOR)(z[1:2])
    assert (alone.p - theta.p[1:2]).abs().max() < 1e-3


def test_perturbation():
    z, mhp = person(4), MHP(RADAR, PRIOR, MHPConfig(steps=0))
    plain, none, some = (mhp(z, perturbation=a).pack() for a in (0.0, 1e-9, 1.0))
    assert torch.allclose(plain, none, atol=1e-2) and 0.005 < (plain - some)[..., :3].abs().mean() < 0.3
    a = channel_errors(torch.cat([z, z]), 1.0, repeat=2)
    assert torch.allclose(a[:4], a[4:]) and not torch.allclose(a[:4], z)  # frames t and t-1 share the errors


def test_bone_loss_does_not_reward_a_collapsed_body():
    still = torch.zeros(1, 26, 3)
    mean = kinematic_loss(PRIOR.pose[None], still, PRIOR.bones)
    collapsed = kinematic_loss(PRIOR.pose[None] * 0.01, still, PRIOR.bones)
    stretched = kinematic_loss(PRIOR.pose[None] * 2, still, PRIOR.bones)
    assert mean < 1 and collapsed > 2 * mean and stretched > 2 * mean
    assert len(PRIOR.bones) == len(BONES)


def test_point_cloud():
    position = (3.4, 0.6, -0.4)
    points = point_cloud(heatmap(remove_static(target(position, 0.78)), RADAR), RADAR)[0]
    assert (points[0, :3] - torch.tensor(position)).norm() < 0.2 and abs(points[0, 3] - 0.66) < 0.15  # centre of the Doppler band
    theta = MHP(RADAR, PRIOR, MHPConfig(steps=0))(person())
    clouds = to_point_cloud(theta, RADAR)
    assert len(clouds) == 2 and all(c.shape[1] == 5 and 0 < len(c) <= 64 for c in clouds)
    assert abs(clouds[0][:, :3].norm(dim=1).median() - theta.p[0].norm(dim=1).median()) < 0.5


def test_metrics():
    g = np.random.default_rng(0).normal(size=(4, 26, 3)) * 300
    c, s = math.cos(0.5), math.sin(0.5)
    turned = g @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) + 100
    assert majpe(turned, g).min() > 50 and pa_majpe(turned, g).max() < 1e-6
    assert pa_majpe(g * [1, 1, -1], g).min() > 10  # a mirror image is not a rigid motion
    m = evaluate(g, g, np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]))
    assert m["MAJPE"] == 0 and m["AKV"] == m["GT-AKV"]


def test_networks():
    h, x = torch.randn(2, 1, 16, 64, 8, 8), torch.randn(2, 26, 30)
    for name in INPUTS:
        model = build(name).eval()
        if hasattr(model, "proj"):
            torch.nn.init.normal_(model.proj.weight)  # starts at zero
        with torch.no_grad():
            out, other_h, other_x = model(h, x), model(h.flip(3), x), model(h, x.flip(1))
        assert out.shape == (2, 26, 3)
        assert torch.equal(out, other_h) == (name == "pppr")  # an input that is not declared must not matter
        assert torch.equal(out, other_x) == (name in ("heatmap", "pppr-heatmap"))  # pppr-heatmap: PPPR arrives as h


def fake_data(root, people=(1, 2, 3, 4, 5, 12), frames=6):
    names = [f"p{k}_an0_ac0_r{r}" for k in people for r in range(2)]
    n = len(names) * frames
    rng = np.random.default_rng(0)
    np.save(f"{root}/spec.npy", rng.normal(size=(n, 12, 48, 48, 2)).astype(np.float16))
    np.save(f"{root}/pose.npy", rng.normal(size=(n, 26, 3)).astype(np.float32) * 100)
    np.save(f"{root}/pppr.npy", rng.normal(size=(n, 26, 30)).astype(np.float32))
    training = sum(k not in (1, 2, 3, 12) for k in people) * 2 * frames
    np.save(f"{root}/pppr_perturbed.npy", rng.normal(size=(2, training, 26, 30)).astype(np.float32))
    np.save(f"{root}/rec.npy", np.repeat(np.arange(len(names)), frames).astype(np.int32))
    np.save(f"{root}/frame.npy", np.tile(np.arange(frames), len(names)).astype(np.int32))
    json.dump({"recordings": names}, open(f"{root}/info.json", "w"))


def test_split_and_pairs():
    folder = tempfile.TemporaryDirectory()
    tmp_path = folder.name
    fake_data(tmp_path)
    parts = {s: Frames(tmp_path, s, pppr=f"{tmp_path}/pppr.npy", device="cpu") for s in ("train", "val", "test")}
    assert [set(parts[s].person) for s in parts] == [{4, 5}, {3}, {1, 2, 12}]  # no person in two splits
    f = parts["train"]
    assert (f.recording[f.previous] == f.recording).all() and (f.frame - f.frame[f.previous] == (f.frame > 0)).all()
    cubes, x, pose = next(iter(f.batches(4, True, (0, 1), pairs=True)))
    assert len(cubes) == len(x) == len(pose) == 8
    row = int(np.flatnonzero((np.load(f"{tmp_path}/pose.npy") == pose[0].numpy()).all((1, 2)))[0])
    assert np.array_equal(np.load(f"{tmp_path}/spec.npy")[row], cubes[0].numpy())  # radar, PPPR and label belong together
    assert np.array_equal(np.load(f"{tmp_path}/pppr.npy")[row], x[0].numpy())
    versions = torch.from_numpy(np.load(f"{tmp_path}/pppr_perturbed.npy"))
    _, x, pose = next(iter(f.batches(8, False, (0, 1), pairs=True, versions=versions, clean=0.5)))
    for a, b in zip(x, pose):  # every sample is the clean PPPR or a perturbed version of its own frame
        k = int((f.pose == b).all((1, 2)).nonzero()[0])
        assert any(torch.equal(a, c) for c in (f.pppr[k], *versions[:, k]))


class Stop(Exception):
    pass


def stop(row):
    raise Stop


def test_training_and_resuming():
    for name in ("pppr", "pppr-heatmap", "heatmap+pppr"):
        with tempfile.TemporaryDirectory() as root:
            fake_data(root)
            cfg = json.loads(json.dumps(CFG))
            cfg["data"].update(root=root, pppr=f"{root}/pppr.npy")
            cfg["train"].update(epochs=2, batch_size=8, compile=False)
            whole = torch.load(train(cfg, name, 0, f"{root}/a", "cpu"), weights_only=True)
            try:
                train(cfg, name, 0, f"{root}/b", "cpu", on_epoch=stop)  # interrupted after the first epoch
            except Stop:
                pass
            resumed = torch.load(train(cfg, name, 0, f"{root}/b", "cpu"), weights_only=True)
            assert [h["epoch"] for h in resumed["history"]] == [1, 2]
            assert all(torch.allclose(a.float(), resumed["model"][k].float(), atol=1e-4) for k, a in whole["model"].items())


def test_spectrum_and_shift():
    x = spectrum(person(), RADAR)
    assert x.shape == (2, 1, 16, 64, 8, 8) and abs(float(x[0].mean())) < 1e-4 and abs(float(x[0].std()) - 1) < 1e-2
    moved = shift_range(x, torch.tensor([3, 0]))
    assert torch.equal(moved[0, :, :, 3:], x[0, :, :, :-3]) and torch.equal(moved[1], x[1])


def test_heatmap_and_pppr_are_moved_by_the_same_distance():
    cell = RADAR.range_bins * RADAR.range_resolution / 64
    x = torch.zeros(1, 26, 30)
    x[..., :3] = torch.tensor([3.4, 0.3, -0.2])
    moved = move_away(x, torch.tensor([4 * cell]))
    far = moved[0, 0, :3]
    assert abs(far.norm() - x[0, 0, :3].norm() - 4 * cell) < 1e-5 and torch.equal(moved[..., 3:], x[..., 3:])
    near, there = (spectrum(target(p.tolist(), 0.5), RADAR) for p in (x[0, 0, :3], far))
    shifted = shift_range(near, torch.tensor([4]))
    place = lambda h: h[0, 0].exp().sum((0, 2, 3)).argmax().item()
    assert abs(place(shifted) - place(there)) <= 1 and place(shifted) == place(near) + 4


def test_simulated_spectrum_has_the_format_of_the_measured_one():
    x = torch.zeros(1, 26, 30)
    x[..., :3], x[..., 3:6], x[..., 6] = torch.tensor([3.4, 0.8, -0.4]), 0.03, 1.0
    x[..., 10:13], x[..., 14:] = 0.5 * x[..., :3] / x[..., :3].norm(dim=-1, keepdim=True), -20.0
    band = next(i for i, (low, high) in enumerate(RADAR.doppler_bands) if low <= round(0.5 / RADAR.doppler_resolution) <= high)
    x[..., 14 + band] = 0.0
    a, b = spectrum(target((3.4, 0.8, -0.4), 0.5), RADAR), simulated_spectrum(x, RADAR)
    assert a.shape == b.shape
    peak = lambda h: torch.tensor(np.unravel_index(int(h.argmax()), h.shape))
    assert (peak(a) - peak(b)).abs().max() <= 1  # same band, range cell, azimuth and elevation, up to one cell


def test_learning_rate():
    lr = [learning_rate(i, 1e-3, 1000) for i in range(1000)]
    assert abs(max(lr) - 1e-3) < 1e-9 and lr[0] < 5e-5 and lr[-1] < 1e-8


if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("passed", name[5:].replace("_", " "), flush=True)
