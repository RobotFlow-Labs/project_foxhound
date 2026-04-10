from anima_foxhound.config import DEFAULT_CONFIG_PATH, load_settings


def test_default_config_loads() -> None:
    settings = load_settings(DEFAULT_CONFIG_PATH)
    assert settings.project.codename == "FOXHOUND"
    assert settings.tracking.backbone == "deit_tiny"


def test_yolo26_is_the_detector_family() -> None:
    settings = load_settings(DEFAULT_CONFIG_PATH)
    assert settings.yolo26.enabled is True
    assert settings.yolo26.model.startswith("yolo26")
    assert "UAVDT" in settings.benchmarks.paper
