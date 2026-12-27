"""Regression tests for the desktop A/B fixture. No rlogs required."""
import numpy as np
import pytest

from openpilot.starpilot.lateral.tests.mazda3_feedforward_ab import BETA, compare


def window():
  t = np.arange(120) * .01
  zeros = np.zeros_like(t)
  features = np.zeros((len(t), len(BETA)))
  features[:, 0] = 1.
  return {"t": t, "ff": zeros, "target": zeros, "error": zeros, "speed": zeros+25., "request": zeros, "integral": zeros,
          "marker": np.asarray(90), "limited": np.zeros(len(t), dtype=bool), "weight": zeros+1.,
          "inputs": features, "expected": zeros+BETA[0]}


def test_defaults_to_original_and_separates_pid_instances():
  a = window()
  before = compare(a)
  assert before["tune"] == "original" and "centered" not in before
  result = compare(a, "both")
  assert result["original"] == pytest.approx(0., abs=1.e-10)
  assert result["centered"] > .15
  assert result["max_integral_change"] == 0.
  assert compare(a, "centered")["centered"] == result["centered"]
  assert compare(a) == before


def test_zero_weight_gives_identical_request():
  a = window()
  a["weight"][:] = 0.
  a["expected"][:] = 0.
  result = compare(a, "both")
  assert result["centered"] == result["original"]


@pytest.mark.parametrize("key,bad", (("request", .20), ("expected", .33), ("t", .01), ("weight", 1.01),
                                      ("integral", .01), ("speed", 2.), ("error", np.nan)))
def test_refuse_mismatched_fixture(key, bad):
  a = window()
  a[key] = a[key].copy()
  a[key][50] = bad
  with pytest.raises(ValueError):
    compare(a, "both")
