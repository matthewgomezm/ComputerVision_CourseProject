import torch

from project.residuals import compute_residuals, fixed_vis_ranges, image_to_u8, to_u8_vis


def _rand(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(2, 3, 8, 8, generator=g) * 2 - 1


def test_residual_definitions():
    x, x1, x2 = _rand(0), _rand(1), _rand(2)
    dire, dire2, diff = compute_residuals(x, x1, x2)
    assert torch.equal(dire, (x - x1).abs())
    assert torch.equal(dire2, (x1 - x2).abs())
    assert torch.equal(diff, (x - x1).abs() - (x1 - x2).abs())
    assert dire.min() >= 0 and diff.min() < 0  # diff keeps sign by default


def test_abs_flags():
    x, x1, x2 = _rand(0), _rand(1), _rand(2)
    dire, dire2, diff = compute_residuals(x, x1, x2, abs_d1=False, abs_d2=False, abs_final=True)
    assert torch.equal(dire, x - x1)
    assert torch.equal(diff, ((x - x1) - (x1 - x2)).abs())


def test_fixed_ranges_match_original_table():
    assert fixed_vis_ranges() == {"dire": (0.0, 2.0), "dire2": (0.0, 2.0), "diffrecon": (-2.0, 2.0)}
    r = fixed_vis_ranges(abs_d1=False, abs_d2=True, abs_final=True)
    assert r == {"dire": (-2.0, 2.0), "dire2": (0.0, 2.0), "diffrecon": (0.0, 4.0)}


def test_fixed_vis_mapping():
    t = torch.tensor([0.0, 1.0, 2.0, 3.0, -1.0]).view(1, 1, 1, 5)
    out = to_u8_vis(t, 0.0, 2.0)
    assert out.shape == (1, 1, 5, 1) and out.dtype == torch.uint8
    assert out.flatten().tolist() == [0, 128, 255, 255, 0]
    zero = to_u8_vis(torch.zeros(1, 3, 2, 2), -2.0, 2.0)
    assert (zero == 128).all()  # diffrecon == 0 maps to mid-gray


def test_adaptive_vis():
    t = torch.tensor([0.0, 0.5, 1.0]).view(1, 1, 1, 3)
    assert to_u8_vis(t).flatten().tolist() == [0, 128, 255]
    t = torch.tensor([-1.0, 0.0, 1.0]).view(1, 1, 1, 3)
    assert to_u8_vis(t).flatten().tolist() == [0, 128, 255]


def test_image_to_u8():
    t = torch.tensor([-1.0, 0.0, 1.0]).view(1, 1, 1, 3)
    assert image_to_u8(t).flatten().tolist() == [0, 127, 255]
