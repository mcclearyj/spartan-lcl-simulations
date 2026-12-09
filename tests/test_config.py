from pathlib import Path

import pytest
import yaml
from astropy.cosmology import FlatLambdaCDM, Flatw0waCDM

from spartan_lcl_sims.config import build_cosmology, load_config, resolve_path

CONFIG_DIR = Path(__file__).parents[1] / "configs"


@pytest.mark.parametrize("name", ["dr1_w0wa.yaml", "dr1_lcdm.yaml"])
def test_shipped_configs_load(name):
    config = load_config(CONFIG_DIR / name)
    assert Path(config["output"]["dir"]).is_absolute()
    assert Path(config["opsim"]["file"]).is_absolute()
    assert config["output"]["save_lightcurves"] is False
    build_cosmology(config["cosmology"])


def test_build_cosmology():
    cosmology = build_cosmology(
        {"class": "Flatw0waCDM", "params": {"H0": 70.0, "Om0": 0.3, "w0": -0.9, "wa": 0.3}}
    )
    assert isinstance(cosmology, Flatw0waCDM)
    assert cosmology.w0 == -0.9 and cosmology.wa == 0.3

    cosmology = build_cosmology({"class": "FlatLambdaCDM", "params": {"H0": 70.0, "Om0": 0.3}})
    assert isinstance(cosmology, FlatLambdaCDM)


@pytest.mark.parametrize("name", ["NotACosmology", "z_at_value", "units"])
def test_build_cosmology_rejects_non_cosmology(name):
    with pytest.raises(ValueError, match="not an astropy.cosmology class"):
        build_cosmology({"class": name, "params": {}})


def test_resolve_path_expands_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("SPARTAN_TEST_DIR", str(tmp_path))
    assert resolve_path("$SPARTAN_TEST_DIR/run") == tmp_path.resolve() / "run"

    monkeypatch.delenv("SPARTAN_TEST_DIR")
    with pytest.raises(ValueError, match="not set"):
        resolve_path("$SPARTAN_TEST_DIR/run")


def test_load_config_requires_sections(tmp_path):
    config = yaml.safe_load((CONFIG_DIR / "dr1_w0wa.yaml").read_text())
    del config["fitting"]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="fitting"):
        load_config(path)
