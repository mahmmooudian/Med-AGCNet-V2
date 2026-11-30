
import pytest

from configs.training_config import TrainingConfig


def test_default_configuration():

    config = TrainingConfig()

    assert config.image_size == 64
    assert config.batch_size == 32
    assert config.epochs == 50
    assert config.learning_rate == 1e-4
    assert config.seed == 42
    assert config.monitor_metric == "roc_auc"


def test_to_dict():

    config = TrainingConfig()
    result = config.to_dict()

    assert isinstance(result, dict)
    assert result["model_name"] == "med_agcnet_v2"


def test_save_and_load(tmp_path):

    config = TrainingConfig()

    path = tmp_path / "config.json"

    config.save(path)

    loaded = TrainingConfig.load(path)

    assert config.to_dict() == loaded.to_dict()


@pytest.mark.parametrize(
    "image_size",
    [32, 100, 256],
)
def test_invalid_image_size(image_size):

    with pytest.raises(ValueError):
        TrainingConfig(image_size=image_size)


def test_invalid_learning_rate():

    with pytest.raises(ValueError):
        TrainingConfig(learning_rate=-0.001)


def test_invalid_batch_size():

    with pytest.raises(ValueError):
        TrainingConfig(batch_size=0)


def test_invalid_epochs():

    with pytest.raises(ValueError):
        TrainingConfig(epochs=0)


def test_invalid_dropout():

    with pytest.raises(ValueError):
        TrainingConfig(dropout=1.5)


def test_invalid_patience():

    with pytest.raises(ValueError):
        TrainingConfig(patience=0)
