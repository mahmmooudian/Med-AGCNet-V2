
import pytest

from training.early_stopping import EarlyStopping


def test_initial_state():

    stopper = EarlyStopping()

    assert stopper.best_score is None
    assert stopper.best_epoch is None
    assert stopper.counter == 0
    assert stopper.should_stop is False


def test_improvement():

    stopper = EarlyStopping(patience=3)

    stopper.step(0.80, epoch=1)
    stopper.step(0.85, epoch=2)

    assert stopper.best_score == 0.85
    assert stopper.best_epoch == 2
    assert stopper.counter == 0


def test_patience():

    stopper = EarlyStopping(patience=3)

    assert stopper.step(0.90, 1) is False
    assert stopper.step(0.89, 2) is False
    assert stopper.step(0.88, 3) is False
    assert stopper.step(0.87, 4) is True

    assert stopper.should_stop is True
    assert stopper.best_epoch == 1


def test_counter_reset():

    stopper = EarlyStopping(patience=3)

    stopper.step(0.80, 1)
    stopper.step(0.79, 2)
    stopper.step(0.78, 3)

    assert stopper.counter == 2

    stopper.step(0.85, 4)

    assert stopper.counter == 0
    assert stopper.best_epoch == 4


def test_min_delta():

    stopper = EarlyStopping(
        patience=3,
        min_delta=0.01,
    )

    stopper.step(0.80, 1)
    stopper.step(0.805, 2)

    assert stopper.counter == 1
    assert stopper.best_score == 0.80


def test_min_mode():

    stopper = EarlyStopping(
        patience=3,
        mode="min",
    )

    stopper.step(0.60, 1)
    stopper.step(0.50, 2)

    assert stopper.best_score == 0.50
    assert stopper.best_epoch == 2


def test_state_restoration():

    original = EarlyStopping(patience=3)

    original.step(0.85, 1)
    original.step(0.84, 2)

    restored = EarlyStopping(patience=3)

    restored.load_state_dict(
        original.state_dict()
    )

    assert (
        restored.state_dict()
        == original.state_dict()
    )


def test_reset():

    stopper = EarlyStopping(patience=1)

    stopper.step(0.90, 1)
    stopper.step(0.80, 2)

    stopper.reset()

    assert stopper.best_score is None
    assert stopper.counter == 0
    assert stopper.should_stop is False


def test_invalid_patience():

    with pytest.raises(ValueError):

        EarlyStopping(patience=0)


def test_invalid_score():

    stopper = EarlyStopping()

    with pytest.raises(ValueError):

        stopper.step(float("nan"), 1)


def test_invalid_mode():

    with pytest.raises(ValueError):

        EarlyStopping(mode="unknown")
