import numpy as np
import pytest
from hri_benchmark.pose_contract import lowered_points


def test_raised_preset_cannot_be_called_lowered():
    result = lowered_points({'tool': [0, 0, 1.01]}, {'tool': [0, 0, .926]},
                            maximum_heights={'tool': .885}, minimum_drop=.045)
    assert not result['passed']
    assert {v['reason'] for v in result['violations']} == {
        'above_height_bound', 'insufficient_lowering'}


def test_arbitrary_effectors_and_rotated_frame():
    # Three effectors, Y-up, a shifted origin; no humanoid or dining assumptions.
    initial = {name: [3, 2.5, 4] for name in ('a', 'b', 'c')}
    current = {name: [3, 2.1, 4] for name in initial}
    result = lowered_points(current, initial,
        maximum_heights=dict.fromkeys(initial, .2), minimum_drop=dict.fromkeys(initial, .3),
        upward_axis=[0, 2, 0], height_origin=[3, 2, 4])
    assert result['passed']
    assert result['points']['a']['height_m'] == pytest.approx(.1)
    assert result['points']['a']['drop_m'] == pytest.approx(.4)
    assert initial['a'] == [3, 2.5, 4]


@pytest.mark.parametrize('axis', [[0, 0, 0], [0, np.nan, 1]])
def test_invalid_axis_rejected(axis):
    with pytest.raises(ValueError):
        lowered_points({'a': [0, 0, 0]}, {'a': [0, 0, 1]},
                       maximum_heights={'a': .5}, minimum_drop=.1, upward_axis=axis)
