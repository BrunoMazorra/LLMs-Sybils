import pytest

from analysis.power_hint_design import exact_mcnemar_power


def test_exact_power_increases_for_material_effect_and_sample_size():
    small = exact_mcnemar_power(
        40, discordance=0.5, risk_difference=0.2
    )
    large = exact_mcnemar_power(
        160, discordance=0.5, risk_difference=0.2
    )
    assert 0 < small < large < 1
    assert large > 0.9


def test_zero_effect_does_not_exceed_nominal_size():
    power = exact_mcnemar_power(
        160, discordance=0.5, risk_difference=0.0, alpha=0.05
    )
    assert 0 <= power <= 0.05


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_blocks": 0, "discordance": 0.5, "risk_difference": 0.1},
        {"n_blocks": 40, "discordance": 0.0, "risk_difference": 0.0},
        {"n_blocks": 40, "discordance": 0.2, "risk_difference": 0.3},
    ],
)
def test_exact_power_rejects_impossible_inputs(kwargs):
    with pytest.raises(ValueError):
        exact_mcnemar_power(**kwargs)
